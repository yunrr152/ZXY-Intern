"""Opt-in timing and resource collection for the existing training entry points."""
import csv
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict
from datetime import datetime, timezone
from functools import wraps
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
from statistics import mean
import subprocess
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

import torch


DAY_REGIONS = {
    "sample_labels", "eligibility", "sample_window", "host_to_device", "zero_grad",
    "industry_prior_prepare", "labels_to_device", "clean_forward", "clean_loss",
    "IFGSM", "adversarial_forward_loss", "finite_check", "backward", "optimizer",
    "loss_item", "progress_metrics", "checkpoint_save_in_loop",
}

_current = ContextVar("performance", default=None)


class BenchmarkComplete(Exception):
    """Stop an explicitly bounded benchmark before validation or prediction."""


def add_arguments(parser):
    parser.add_argument("--perf-dir", type=Path, help="Directory for performance sessions.")
    parser.add_argument("--perf-day-breakdown", action="store_true",
                        help="Record exclusive top-level host timing for every training day.")
    parser.add_argument("--perf-sample-every", type=int, default=20)
    parser.add_argument("--perf-trace-offset", type=int, help="Zero-based training-day offset in the selected epoch.")
    parser.add_argument("--perf-trace-steps", type=int, default=3)
    parser.add_argument("--perf-trace-epoch", type=int, default=1)
    parser.add_argument("--perf-max-days", type=int, help="Stop after this many days in the selected epoch.")
    parser.add_argument("--perf-max-epoch", type=int, default=1)


def validate(parser, args):
    if min(args.perf_sample_every, args.perf_trace_steps, args.perf_trace_epoch, args.perf_max_epoch) < 1:
        parser.error("Performance sample interval and trace length must be positive.")
    offset = args.perf_trace_offset
    if offset is not None and (offset < 0 or args.perf_dir is None or args.resume or args.perf_trace_epoch > args.epochs):
        parser.error("Tracing requires a performance directory, a nonnegative offset and a fresh run.")
    if args.perf_max_days is not None and (
        args.perf_max_days < 1 or args.resume or args.perf_max_epoch > args.epochs
        or (offset is not None and (
            args.perf_trace_epoch > args.perf_max_epoch
            or (args.perf_trace_epoch == args.perf_max_epoch
                and args.perf_max_days < offset + args.perf_trace_steps)
        ))
    ):
        parser.error("A bounded benchmark requires a fresh run covering the requested epoch and trace range.")
    if args.perf_day_breakdown and args.perf_dir is None:
        parser.error("--perf-day-breakdown requires --perf-dir.")
    if args.perf_dir:
        try:
            import psutil
        except ImportError:
            parser.error("Performance resource collection requires psutil in the training environment.")


def span(name, category="stage", *, gpu=False):
    run = _current.get()
    if run is None:
        return nullcontext()
    if category in {"module", "sample"} and not run.sample:
        if run.day is not None and name in DAY_REGIONS:
            return run.measure(name, None, False)
        return nullcontext()
    return run.measure(name, category, gpu)


def timed(name, category="stage", *, gpu=False):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with span(name, category, gpu=gpu):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def step(offset, device, stocks=0, *, trading_date=None):
    run = _current.get()
    return run.step(offset, device, stocks, trading_date) if run else nullcontext()


def epoch(year, number, offset):
    run = _current.get()
    if run:
        run.year, run.epoch, run.offset = year, number, offset
        run.previous_day_end = None


def stock_count(count):
    run = _current.get()
    if run:
        run.stocks = count


def effective_config(config):
    run = _current.get()
    if run:
        run.settings["model"] = asdict(config)
        run.write_config()


def mark_update():
    run = _current.get()
    if run:
        run.updates += 1


def trace_range(name):
    run = _current.get()
    return torch.profiler.record_function(name) if run and run.tracing else nullcontext()


def trace_forward(name, module, *args, **kwargs):
    with trace_range(name):
        with span(name, "module", gpu=True):
            return module(*args, **kwargs)


def new_session(args):
    if args.perf_dir:
        args.perf_dir = args.perf_dir.resolve() / (
            datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
        )
        args.perf_dir.mkdir(parents=True)
        print(f"Performance session: {args.perf_dir}", flush=True)


@contextmanager
def session(args, label, config=None, *, monitor=False):
    if args.perf_dir is None:
        try:
            yield
        except BenchmarkComplete:
            print("Bounded benchmark completed.", flush=True)
        return
    run = PerformanceRun(args, label, config, monitor)
    token = _current.set(run)
    status = "completed"
    try:
        with run.measure("run_wall", "stage", False):
            yield
    except BenchmarkComplete:
        status = "bounded"
        print("Bounded performance benchmark completed.", flush=True)
    except BaseException:
        status = "interrupted_or_failed"
        raise
    finally:
        try:
            run.close(status)
        finally:
            _current.reset(token)


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


class PerformanceRun:
    def __init__(self, args, label, config, monitor):
        self.directory = args.perf_dir / label
        self.directory.mkdir()
        self.args = args
        self.year = self.epoch = self.offset = self.stocks = self.updates = 0
        self.device = None
        self.sample = self.tracing = self.trace_written = False
        self.rows = defaultdict(list)
        self.day = None
        self.previous_day_end = None
        self.day_breakdown = getattr(args, "perf_day_breakdown", False)
        self.events = []
        self.started = perf_counter()
        self.clock_utc = datetime.now(timezone.utc).isoformat()
        self.stop = Event()
        self.monitor = None
        hardware = None
        if monitor:
            hardware = nvidia_query("--query-gpu=index,name,memory.total,driver_version")
        self.settings = {
            "arguments": vars(args), "model": asdict(config) if config else None,
            "timing_clock_utc": self.clock_utc, "timing_clock_counter_s": self.started,
            "pid": os.getpid(), "platform": platform.platform(), "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "python": platform.python_version(), "cuda_build": torch.version.cuda,
            "gpus": hardware,
            "versions": {name: package_version(name) for name in
                         ("torch", "lightgbm", "numpy", "pandas", "pyarrow", "psutil")},
        }
        self.write_config()
        if monitor:
            self.monitor = Thread(target=monitor_resources,
                                  args=(self.directory, self.stop), daemon=True)
            self.monitor.start()

    def write_config(self):
        (self.directory / "run_config.json").write_text(
            json.dumps(self.settings, indent=2, default=str), encoding="utf-8"
        )

    @contextmanager
    def measure(self, name, category, gpu):
        events = None
        if gpu and self.sample and self.device is not None and self.device.type == "cuda":
            events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            events[0].record(torch.cuda.current_stream(self.device))
        year, number, offset = self.year, self.epoch, self.offset
        updates = self.updates
        started = perf_counter()
        try:
            yield
        finally:
            wall_ms = (perf_counter() - started) * 1000
            if self.day is not None and name in DAY_REGIONS:
                self.day[name] += wall_ms
            row = dict(name=name, year=year, epoch=number, offset=offset,
                       stocks=self.stocks, wall_ms=wall_ms,
                       cuda_ms=None, updates=self.updates - updates)
            if category is not None:
                self.rows[category].append(row)
            if events:
                events[1].record(torch.cuda.current_stream(self.device))
                self.events.append((events, row))

    @contextmanager
    def step(self, offset, device, stocks, trading_date):
        started = perf_counter()
        previous = self.previous_day_end
        updates = self.updates
        self.day = dict.fromkeys(sorted(DAY_REGIONS), 0.0) if self.day_breakdown else None
        self.offset, self.device, self.stocks = offset, device, stocks
        first = self.args.perf_trace_offset
        trace = (first is not None and not self.trace_written and self.epoch == self.args.perf_trace_epoch
                 and first <= offset < first + self.args.perf_trace_steps)
        self.sample = offset % self.args.perf_sample_every == 0 and not trace
        self.tracing = trace
        try:
            if trace:
                self.start_trace(device)
            with trace_range("astgnn.training_day"):
                yield
        finally:
            body_end = perf_counter()
            try:
                try:
                    if trace:
                        self.finish_trace_step(offset)
                finally:
                    self.sample = self.tracing = False
                if offset % self.args.perf_sample_every == 0:
                    self.progress()
            finally:
                finished = perf_counter()
                if self.day is not None:
                    body_ms = (body_end - started) * 1000
                    tail_ms = (finished - body_end) * 1000
                    gap_ms = (started - previous) * 1000 if previous is not None else 0.0
                    self.rows["days"].append(dict(
                        year=self.year, epoch=self.epoch, offset=offset, trading_date=trading_date,
                        stocks=self.stocks, updated=self.updates - updates, traced=int(trace),
                        start_counter_s=started,
                        body_wall_ms=body_ms, between_days_ms=gap_ms,
                        monitor_tail_ms=tail_ms, day_wall_ms=body_ms + tail_ms + gap_ms,
                        other_body_ms=body_ms - sum(self.day.values()), **self.day,
                    ))
                    self.previous_day_end = finished
                    self.day = None

    def progress(self):
        path = self.directory / "progress.json"
        path.write_text(json.dumps(dict(year=self.year, epoch=self.epoch,
                                        day_offset=self.offset, updates=self.updates)),
                        encoding="utf-8")
        if self.device.type == "cuda":
            self.rows["memory"].append(dict(
                year=self.year, epoch=self.epoch, offset=self.offset,
                allocated=torch.cuda.memory_allocated(self.device),
                reserved=torch.cuda.memory_reserved(self.device),
                peak_allocated=torch.cuda.max_memory_allocated(self.device),
                peak_reserved=torch.cuda.max_memory_reserved(self.device),
            ))

    def start_trace(self, device):
        if getattr(self, "profiler", None) is None:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if device.type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            self.profiler = torch.profiler.profile(
                activities=activities, record_shapes=True, profile_memory=True, with_stack=True
            )
            self.profiler.__enter__()

    def finish_trace_step(self, offset):
        if offset + 1 == self.args.perf_trace_offset + self.args.perf_trace_steps:
            self.export_trace()

    def export_trace(self):
        profiler = getattr(self, "profiler", None)
        if profiler is None:
            return
        self.profiler = None
        profiler.__exit__(None, None, None)
        profiler.export_chrome_trace(str(self.directory / "profiler_trace.json"))
        stats = profiler.key_averages()
        (self.directory / "profiler_operators.txt").write_text(
            stats.table(sort_by="self_cpu_time_total", row_limit=-1), encoding="utf-8"
        )
        self.trace_written = True

    def close(self, status):
        self.stop.set()
        if self.monitor:
            self.monitor.join(timeout=6)
        if self.device is not None:
            self.progress()
        self.export_trace()
        unresolved = 0
        for (start, end), row in self.events:
            if end.query():
                row["cuda_ms"] = start.elapsed_time(end)
            else:
                unresolved += 1
        summary = [
            f"# Performance session: {self.directory.name}", "",
            f"- Status: {status}", f"- Incomplete CUDA event pairs: {unresolved}",
            f"- Trace captured: {self.trace_written}", "",
            "Host wall time includes CPU dispatch and any existing blocking. CUDA events measure",
            "stream intervals. Nested regions and overlapping measurements must not be summed.", "",
        ]
        run_wall = next(row["wall_ms"] for row in self.rows["stage"] if row["name"] == "run_wall")
        peaks_path = self.directory / "resource_peaks.json"
        if peaks_path.is_file():
            peaks = json.loads(peaks_path.read_text(encoding="utf-8"))
            summary.extend(f"- Peak {key}: {value:g}" for key, value in peaks.items())
        updates = self.updates
        if self.directory.name == "ensemble":
            for path in self.directory.parent.glob("seed-*/epoch_timing.csv"):
                with path.open(newline="", encoding="utf-8") as source:
                    updates += sum(int(row["updates"]) for row in csv.DictReader(source))
        summary.append(f"Training updates: {updates}")
        summary.append(f"Training updates per end-to-end second: {updates * 1000 / run_wall:.3f}")
        epoch_rows = self.rows["epoch"]
        days = self.rows["days"]
        if days:
            write_csv(self.directory / "training_day_timing.csv", list(days[0]), days)
            reconciliation = []
            distributions = []
            for epoch_row in epoch_rows:
                year, number = epoch_row["year"], epoch_row["epoch"]
                group = [row for row in days if row["year"] == year and row["epoch"] == number]
                if not group:
                    continue
                for updated in (0, 1):
                    times = sorted(day["day_wall_ms"] for day in group if day["updated"] == updated)
                    if times:
                        distributions.append(dict(
                            year=year, epoch=number, updated=updated, count=len(times),
                            total_ms=sum(times), mean_ms=mean(times),
                            p50_ms=times[math.ceil(.50 * len(times)) - 1],
                            p95_ms=times[math.ceil(.95 * len(times)) - 1],
                            max_ms=times[-1],
                        ))
                loop_ms = epoch_row["wall_ms"]
                day_ms = sum(row["day_wall_ms"] for row in group)
                other = sum(row["other_body_ms"] for row in group)
                boundary = loop_ms - day_ms
                row = dict(year=year, epoch=number, days=len(group),
                           updated_days=sum(day["updated"] for day in group),
                           loop_wall_ms=loop_ms, day_wall_ms=day_ms, epoch_boundary_ms=boundary,
                           other_body_ms=other,
                           unexplained_pct=100 * (other + boundary) / loop_ms)
                for key in ("between_days_ms", "monitor_tail_ms", *sorted(DAY_REGIONS)):
                    row[key] = sum(day[key] for day in group)
                reconciliation.append(row)
                summary.append(f"- {year} epoch {number}: unclassified host wall "
                               f"{row['unexplained_pct']:.2f}%")
            if distributions:
                write_csv(self.directory / "training_day_distribution.csv",
                          list(distributions[0]), distributions)
            if reconciliation:
                write_csv(self.directory / "epoch_reconciliation.csv",
                          list(reconciliation[0]), reconciliation)

        throughput = []
        for row in epoch_rows:
            checkpoints = [
                stage["wall_ms"] for stage in self.rows["stage"]
                if stage["name"] == "checkpoint_save_in_loop"
                and (stage["year"], stage["epoch"]) == (row["year"], row["epoch"])
            ]
            wall_ms = row["wall_ms"]
            checkpoint_ms = sum(checkpoints)
            compute_ms = wall_ms - checkpoint_ms
            inclusive = row["updates"] * 1000 / wall_ms
            exclusive = row["updates"] * 1000 / compute_ms if compute_ms > 0 else None
            throughput.append(dict(
                year=row["year"], epoch=row["epoch"], updates=row["updates"],
                loop_wall_ms=wall_ms, checkpoint_count=len(checkpoints),
                checkpoint_wall_ms=checkpoint_ms, loop_without_checkpoint_ms=compute_ms,
                updates_per_second=inclusive, updates_per_second_without_checkpoint=exclusive,
            ))
        if throughput:
            write_csv(self.directory / "epoch_throughput.csv", list(throughput[0]), throughput)
        for year in sorted({row["year"] for row in epoch_rows}):
            rows = [row for row in epoch_rows if row["year"] == year]
            cold = [row["wall_ms"] for row in rows if row["epoch"] == 1]
            warm = [row["wall_ms"] for row in rows if row["epoch"] > 1]
            if cold and warm:
                summary.append(f"- {year} epoch 1: {cold[0]:.1f} ms; later mean: {mean(warm):.1f} ms")
        memory = self.rows["memory"]
        if memory:
            write_csv(self.directory / "cuda_memory.csv", list(memory[0]), memory)
            summary.append(f"- PyTorch peak allocated bytes: {max(row['peak_allocated'] for row in memory)}")
        fields = ["name", "year", "epoch", "offset", "stocks", "wall_ms", "cuda_ms", "updates"]
        for category in ("stage", "epoch", "module", "sample"):
            rows = self.rows[category]
            write_csv(self.directory / f"{category}_timing.csv", fields, rows)
            groups = defaultdict(list)
            for row in rows:
                groups[row["name"], row["year"], row["epoch"]].append(row)
            summary.extend(("", f"## {category}", "",
                            "| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |",
                            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"))
            for (name, year, number), group in sorted(groups.items()):
                values = sorted(row["wall_ms"] for row in group)
                cuda = sorted(row["cuda_ms"] for row in group if row["cuda_ms"] is not None)
                total = sum(values)
                share = f"{100 * total / run_wall:.2f}" if category in ("stage", "epoch") else "—"
                def percentile(series, fraction):
                    return series[math.ceil(len(series) * fraction) - 1]
                cuda_stats = (f"{sum(cuda):.3f} | {mean(cuda):.3f} | "
                              f"{percentile(cuda, .5):.3f} | {percentile(cuda, .95):.3f}"
                              if cuda else "— | — | — | —")
                summary.append(
                    f"| {name} | {year} | {number} | {len(values)} | {total:.3f} | "
                    f"{mean(values):.3f} | {percentile(values, .5):.3f} | "
                    f"{percentile(values, .95):.3f} | {share} | {len(cuda)} | {cuda_stats} |"
                )
        (self.directory / "performance_summary.md").write_text("\n".join(summary) + "\n",
                                                               encoding="utf-8")


def nvidia_query(query):
    try:
        result = subprocess.run(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    except (OSError, subprocess.SubprocessError):
        return []


def monitor_resources(directory, stop):
    import psutil

    root = psutil.Process()
    processes = {}
    psutil.cpu_percent()
    previous_io = psutil.disk_io_counters()
    previous = perf_counter()
    fields = ("timestamp_utc", "kind", "pid_or_gpu", "cpu_pct", "rss_bytes", "private_or_uss_bytes",
              "peak_rss_bytes", "system_memory_used_bytes", "gpu_pct", "gpu_memory_mib", "gpu_watts",
              "disk_read_bytes_s", "disk_write_bytes_s")
    peaks = defaultdict(float)
    with (directory / "resource_usage.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        while not stop.is_set():
            now = perf_counter()
            stamp = datetime.now(timezone.utc).isoformat()
            io = psutil.disk_io_counters()
            system = dict(cpu_pct=psutil.cpu_percent(),
                          system_memory_used_bytes=psutil.virtual_memory().used)
            if io and previous_io and now > previous:
                system.update(disk_read_bytes_s=(io.read_bytes - previous_io.read_bytes) / (now - previous),
                              disk_write_bytes_s=(io.write_bytes - previous_io.write_bytes) / (now - previous))
            writer.writerow(dict(timestamp_utc=stamp, kind="system", **system))
            previous_io, previous = io, now
            current = {}
            for child in [root, *root.children(recursive=True)]:
                process = processes.get(child.pid, child)
                try:
                    usage = process.memory_info()
                    private = getattr(usage, "private", None)
                    if private is None:
                        try:
                            private = process.memory_full_info().uss
                        except (psutil.Error, AttributeError):
                            pass
                    cpu = process.cpu_percent()
                    writer.writerow(dict(timestamp_utc=stamp, kind="process", pid_or_gpu=process.pid,
                                         cpu_pct=cpu if process.pid in processes else None,
                                         rss_bytes=usage.rss, private_or_uss_bytes=private,
                                         peak_rss_bytes=getattr(usage, "peak_wset", None)))
                    peaks[f"pid {process.pid} RSS bytes"] = max(
                        peaks[f"pid {process.pid} RSS bytes"],
                        getattr(usage, "peak_wset", usage.rss),
                    )
                    current[child.pid] = process
                except psutil.Error:
                    continue
            processes = current
            for index, utilization, memory, power in nvidia_query(
                "--query-gpu=index,utilization.gpu,memory.used,power.draw"
            ):
                writer.writerow(dict(timestamp_utc=stamp, kind="gpu", pid_or_gpu=index,
                                     gpu_pct=utilization, gpu_memory_mib=memory, gpu_watts=power))
                try:
                    value = float(memory)
                except ValueError:
                    continue
                peaks[f"GPU {index} sampled memory MiB"] = max(peaks[f"GPU {index} sampled memory MiB"], value)
            output.flush()
            stop.wait(2)
    (directory / "resource_peaks.json").write_text(json.dumps(peaks, indent=2), encoding="utf-8")
