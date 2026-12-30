"""从 Code 目录使用 python -m dataset.d2.build 构建独立 D2 日样本。"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from dataset.build_day_dataset import export_daily_samples, write_json
from dataset.day import FEATURES
from training.daily_samples import file_digest, read_sample, sample_schema
from .config import DATASET_ROOT, DEFAULT_OUTPUT, DEFAULT_PANEL, DatasetConfig
from .feature_engine import DayFeatureEngine
from .splits import attach_active_stocks, make_splits


def write_sample(path, stocks, features, targets):
    width = features.shape[1] * features.shape[2]
    table = pa.Table.from_arrays([
        pa.array(stocks, type=pa.string()),
        pa.FixedSizeListArray.from_arrays(pa.array(features.ravel(), type=pa.float32()), width),
        pa.array(targets, mask=~np.isfinite(targets), type=pa.float32()),
    ], schema=sample_schema(features.shape[1]))
    pq.write_table(table, path, compression="zstd")


def _prepare_samples(stage, config):
    # 仅在新建的临时目录内替换原始窗口，发布目录只含已处理的 X。
    manifest_path = stage / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["features"] != list(FEATURES):
        raise ValueError("行情字段顺序与 D2 输入定义不匹配。")
    plan = make_splits(manifest["calendar"], config)
    engine = DayFeatureEngine(config)
    stock_names = {stock: stock for stock in manifest["stocks"]}
    stocks_by_date = {}
    for day in tqdm(manifest["calendar"], desc="Building D2 features"):
        path = stage / "samples" / f"{day}.parquet"
        stocks, raw, targets = read_sample(path, config.seq_len, include_target=True)
        selected, features, labels = engine.compute_day(stocks, raw, targets)
        write_sample(path, selected, features, labels)
        stocks_by_date[day] = [stock_names[stock] for stock in selected]
        manifest["samples"][str(day)] = {
            "rows": len(selected),
            "dropped": len(stocks) - len(selected),
            "valid_labels": int(np.isfinite(labels).sum()),
            "sha256": file_digest(path),
        }

    attach_active_stocks(plan, stocks_by_date)
    preprocessing = {
        "window_normalization": "relative_to_end",
        "price_reference": "close_T",
        "volume_reference": "volume_T",
        "missing": "forward_complete_bar",
        "winsorize": "mad",
        "standardization": "cross_section",
        "label": "raw_target_return",
        "config": asdict(config),
    }
    write_json(stage / "preprocessing.json", preprocessing)
    manifest.update(
        version=2, dataset_prefix="astgnn/D2", period=stage.name,
        sample_x="fully_preprocessed",
        preprocessing_sha256=file_digest(stage / "preprocessing.json"),
    )
    # write_json 只创建新文件，先移除本次临时导出的原始清单。
    manifest_path.unlink()
    write_json(manifest_path, manifest)
    plan["manifest_sha256"] = file_digest(manifest_path)
    splits = stage / "splits"
    splits.mkdir()
    name = f"rolling_{config.first_prediction_year}_{config.last_prediction_year}.json"
    write_json(splits / name, plan)


def build_dataset(panel_path: Path, output: Path, config: DatasetConfig):
    panel_path = panel_path.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to((DATASET_ROOT / "astgnn/D1").resolve()):
        raise ValueError("D2 输出路径不能位于 D1 数据目录内。")
    if output.exists():
        raise FileExistsError(f"输出目录已存在，请指定新的 D2 目录：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(
        seq_len=config.seq_len,
        target_start_offset=config.target_start_offset,
        target_end_offset=config.target_end_offset,
        sample_start_date=None,
        sample_end_date=None,
    )
    with TemporaryDirectory(prefix=".d2-", dir=output.parent) as temporary:
        stage = Path(temporary) / output.name
        stage.mkdir()
        export_daily_samples(panel_path, stage, args)
        _prepare_samples(stage, config)
        stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description="构建已完成窗口归一化和截面标准化的 ASTGNN D2 样本")
    parser.add_argument("--input-panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--first-prediction-year", type=int, default=DatasetConfig.first_prediction_year)
    parser.add_argument("--last-prediction-year", type=int, default=DatasetConfig.last_prediction_year)
    args = parser.parse_args()
    config = DatasetConfig(
        first_prediction_year=args.first_prediction_year,
        last_prediction_year=args.last_prediction_year,
    )
    print(build_dataset(args.input_panel, args.dataset_dir, config))


if __name__ == "__main__":
    main()
