"""Load saved models and score prepared ASTGNN prediction days."""

import argparse
from dataclasses import replace
import json
from os import link
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import pyarrow as pa
from pyarrow import parquet
import torch
from tqdm import tqdm

from dataset.preprocessing import FeaturePreprocessor
from models.astgnn import ASTGNN
from training import performance as perf
from training.daily_samples import DailySamples, PreparedSampleYear, file_digest
from training.lgbols import require_lightgbm
from training.run_config import TrainingConfig, checkpoint_identity
from utils.logger import run_log


def model_path(directory, year, seed):
    return directory / str(year) / f"seed_{seed}.pt"


def bundle_identity(config, inputs):
    identity = checkpoint_identity(config, inputs)
    identity["model"].pop("device")
    if config.lambda_gp:
        identity["model"]["industry_prior_dir"] = str(Path(config.industry_prior_dir).resolve())
    return identity


def save_annual_model(path, config, inputs, year, best, booster, iteration, metric, metric_value,
                      active_stocks, preprocessor):
    statistics = None if preprocessor is None else tuple(
        value.detach().cpu() for value in preprocessor._statistics
    )
    state = {
        "version": 1,
        "year": year,
        "identity": bundle_identity(config, inputs),
        "active_stocks": active_stocks,
        "statistics": statistics,
        "astgnn": best["model_state"],
        "best_epoch": int(best["epoch"]),
        "validation_loss": float(best["loss"]),
    }
    if config.lgbols_enabled:
        state.update(
            lightgbm=booster.model_to_string(num_iteration=iteration),
            best_iteration=int(iteration),
            lightgbm_metric=str(metric),
            lightgbm_metric_value=float(metric_value),
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            torch.save(state, stream)
        link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_model_bundle(path, config, inputs, year):
    with path.open("rb") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if state.get("version") != 1 or state.get("year") != year or state.get("identity") != bundle_identity(config, inputs):
        raise ValueError(f"Model configuration, year or inputs differ from the saved run: {path}")
    return state


def prediction_batches(panel, prepared, days, model, booster, iteration, config, device, year, *,
                       include_factors=False):
    for day in tqdm(days, desc=f"{year} predicting", unit="day", leave=False, disable=None,
                    dynamic_ncols=True, mininterval=1.0):
        with perf.span("prediction_compute_day"), torch.no_grad():
            ids = prepared.pool_rows(day)
            if not ids.numel():
                continue
            x = prepared.window(day, ids).to(device)
            output = model(x, prepared.id_map[ids].to(device))
            factors = output["Z"].cpu() if config.lgbols_enabled or include_factors else None
            if config.lgbols_enabled:
                with perf.span("lightgbm_predict_day"):
                    scores = torch.from_numpy(booster.predict(
                        factors.numpy(), num_iteration=iteration, num_threads=config.lgbols_num_threads,
                    ))
            else:
                scores = output["C"].cpu()
            if not torch.isfinite(scores).all():
                raise RuntimeError(f"Non-finite predictions on {panel.dates[day]}")
        yield panel.dates[day].isoformat(), [panel.stocks[index] for index in ids.tolist()], factors, scores


def score_year(panel, year, config, inputs, path, device, logger):
    from training.train import PREDICTION_KEYS

    state = validate_model_bundle(path, config, inputs, year)
    active_stocks = state["active_stocks"]
    id_map = torch.full((len(panel.stocks),), len(active_stocks), dtype=torch.long)
    for index, stock in enumerate(active_stocks):
        id_map[panel.stock_index[stock]] = index
    preprocessor = None
    if state["statistics"] is not None:
        preprocessor = FeaturePreprocessor(config.winsorize_mad_multiplier)
        preprocessor._statistics = state["statistics"]
    days = [panel.day_index[day] for day in panel.years[year]["prediction_dates"]]
    prepared = PreparedSampleYear(panel, preprocessor, id_map, config, days)
    model = ASTGNN(len(active_stocks) + 1, config).to(device)
    model.load_state_dict(state["astgnn"])
    model.eval()
    booster = require_lightgbm().Booster(model_str=state["lightgbm"]) if config.lgbols_enabled else None
    iteration = state.get("best_iteration")
    rows = (
        (day, stock, year - 1, year, score)
        for day, stocks, _, scores in prediction_batches(
            panel, prepared, days, model, booster, iteration, config, device, year,
        )
        for stock, score in zip(stocks, scores.tolist())
    )
    frame = pd.DataFrame.from_records(rows, columns=(*PREDICTION_KEYS, "C"))
    if frame.empty:
        raise ValueError(f"Year {year}, seed {config.random_seed} produced no scores.")
    frame["date"] = pd.to_datetime(frame["date"])
    logger.info("Year=%d seed=%d best_epoch=%d scorer=%s best_iteration=%s scores=%d",
                year, config.random_seed, state["best_epoch"],
                "LightGBM" if config.lgbols_enabled else "ASTGNN", iteration, len(frame))
    return frame


def verify_inputs(panel, inputs, years):
    if inputs != {"daily_manifest": file_digest(panel.manifest_path), "rolling_splits": file_digest(panel.plan_path)}:
        raise ValueError("The dataset manifest or rolling split differs from the training run.")
    for year in years:
        for day in panel.years[year]["prediction_dates"]:
            path = panel.directory / "samples" / f"{day}.parquet"
            if file_digest(path) != panel.files[str(day)]["sha256"]:
                raise ValueError(f"Prediction sample changed: {path}")


def predict_run(directory, replay=False, device_override=None):
    from training.ensemble import mean_predictions
    from training.train import PREDICTION_KEYS, resolve_device, write_parquet_scores

    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if run.get("version") != 1:
        raise ValueError("Unsupported run manifest.")
    snapshot = json.loads((directory / "resolved_config.json").read_text(encoding="utf-8"))
    args = snapshot["arguments"]
    config = TrainingConfig(**snapshot["model"])
    inputs = snapshot["inputs_sha256"]
    panel = DailySamples(args["data"], args["split_plan"], config)
    years = panel.select_years(*run["prediction_years"])
    verify_inputs(panel, inputs, years)
    output = directory / "predict.parquet"
    if replay:
        reference_years = parquet.read_table(output, columns=["prediction_year"])["prediction_year"].unique().to_pylist()
        if set(reference_years) != set(years):
            raise ValueError("Saved prediction years differ from the training run.")
    elif output.exists():
        raise FileExistsError(f"Prediction file already exists: {output}. Use replay to compare scores.")

    threads = snapshot["runtime"].get("cpu_threads_per_worker") or args.get("cpu_threads_per_worker")
    if threads is not None:
        torch.set_num_threads(threads)
    description = f"{'replay' if replay else 'predict'} output={output}"
    with run_log(Path(run["log_dir"]) / "main.log", "prediction", description) as logger:
        devices = [resolve_device(device_override or device, logger) for device in run["devices"]]

        def scores():
            for year in years:
                predictions = [
                    score_year(panel, year, replace(config, random_seed=seed), inputs,
                               model_path(directory / "models", year, seed), device, logger)
                    for seed, device in zip(run["seeds"], devices, strict=True)
                ]
                yield year, mean_predictions(predictions)

        if replay:
            for year, frame in scores():
                expected = pd.read_parquet(output, filters=[("prediction_year", "=", year)])
                pd.testing.assert_frame_equal(
                    frame.set_index(list(PREDICTION_KEYS), verify_integrity=True).sort_index(),
                    expected.set_index(list(PREDICTION_KEYS), verify_integrity=True).sort_index(),
                    rtol=1e-6, atol=1e-8,
                )
            print(f"Prediction replay passed: {output}")
            return

        with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            rows = (
                (day.date().isoformat(), stock, validation_year, prediction_year, score)
                for _, frame in scores()
                for day, stock, validation_year, prediction_year, score in frame.itertuples(index=False, name=None)
            )
            write_parquet_scores(temporary, rows, pa, parquet)
            link(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Predictions saved: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    predict_run(args.output, args.replay, args.device)


if __name__ == "__main__":
    main()
