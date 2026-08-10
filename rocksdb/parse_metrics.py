import re
from collections import defaultdict
from datetime import datetime
import time

from utils.constants import NUM_THREADS
from utils.metrics_man import BenchmarkMetrics, LSMMetrics, SystemMetrics, TimeSeries
from utils.utils import log_update


def bucket_time_series(points):
    """Aggregate (value, timestamp) pairs into per-second buckets."""

    buckets = defaultdict(float)
    for value, timestamp in points:
        # Separate value and timestamp
        val = float(value)
        ts = int(timestamp)
        # Aggregate into integer second buckets
        buckets[ts] += val

    # Get min and max timestamps (ts are the keys)
    min_bucket = min(buckets.keys())
    max_bucket = max(buckets.keys())

    # Add 0 for any missing timestamps
    times = list(range(min_bucket, max_bucket + 1))
    values = [buckets.get(t, 0.0) for t in times]

    return TimeSeries(times, values)


def extract_number_before_word(text, word):
    """Extract number before a word (e.g. '123.45 ops/sec' -> 123.45)."""
    parts = text.split()
    for i, part in enumerate(parts):
        if word in part and i > 0:
            try:
                return float(parts[i-1]) if '.' in parts[i-1] else int(parts[i-1])
            except ValueError:
                continue
    return None


def parse_benchmark_line(state):
    """Find and parse main benchmark result line."""

    # We currently only support parsing these benchmarks
    # Others may work, but no guarantees
    benchmark_types = [
        "readrandomwriterandom",
        "jsonconfigured",
        "fillrandom",
        "readrandom",
        "mixgraph",
        "readwhilewriting",
    ]

    for btype in benchmark_types:
        if btype in state.raw_output:
            for line in state.raw_output.split("\n"):
                if btype in line and "micros/op" in line and "ops/sec" in line:
                    content = line.split(":", 1)[1].strip() if ":" in line else line

                    state.micros_per_op = extract_number_before_word(content, "micros/op")
                    state.ops_per_sec = extract_number_before_word(content, "ops/sec")
                    state.total_seconds = extract_number_before_word(content, "seconds")
                    state.total_operations = extract_number_before_word(content, "operations;")

                    parts = content.split()
                    for i, part in enumerate(parts):
                        if part.endswith("/s") and i > 0:
                            try:
                                state.data_speed = float(parts[i - 1])
                                state.data_speed_unit = part
                                break
                            except ValueError:
                                continue

                    if state.data_speed is None:
                        state.data_speed = state.ops_per_sec
                        state.data_speed_unit = "ops/sec"

                    log_update(f"[PDB] Parsed {btype}: {state.ops_per_sec} ops/sec")
                    return True

    return False


def extract_error_message(raw_output: str):
    """Identify the first meaningful error line emitted by db_bench."""

    lines = [line.strip() for line in raw_output.splitlines() if line.strip()]

    # Ordered patterns from most specific to more general
    patterns = [
        r"Unable to load options file.*",
        r"open error.*",
        r"put error:.*",
        r"Not implemented:.*",
        r"unknown benchmark arguments.*"
    ]

    for pattern in patterns:
        for line in lines:
            if re.search(pattern, line, re.IGNORECASE):
                return line

    return None


def parse_thread_status_fallback(state):
    """Fallback: parse from thread status line (works for completion or early exit)."""

    for line in reversed(state.raw_output.split("\n")):
        if "... thread" in line and ") ops and (" in line and "ops/second in (" in line:
            try:
                match = re.search(
                    r"thread (\d+): \(.*,(\d+)\) ops and \(.*,([\d.]+)\) ops/second in \(.*,([\d.]+)\)",
                    line,
                )
                if match:
                    thread_id = int(match.group(1))
                    total_ops = int(match.group(2)) * NUM_THREADS
                    ops_per_sec = float(match.group(3)) * NUM_THREADS
                    total_seconds = float(match.group(4))

                    log_update(f"[PDB] Using thread fallback: {total_ops} ops, {ops_per_sec} ops/sec")
                    state.micros_per_op = 1000000.0 / ops_per_sec if ops_per_sec > 0 else None
                    state.ops_per_sec = int(ops_per_sec)
                    state.total_seconds = total_seconds
                    state.total_operations = total_ops
                    state.data_speed = ops_per_sec
                    state.data_speed_unit = "ops/sec"
                    return True
            except (ValueError, AttributeError):
                continue
    return False


def extract_entries(state):
    entries_match = re.search(r"Entries:\s+(\d+)", state.raw_output)
    if entries_match:
        state.entries = int(entries_match.group(1))


def extract_ops_time_series(state):
    ops_per_sec_points = re.findall(r"and \((.*?),(.*?)\) ops/second in \((.*?),(.*?)\)", state.raw_output)
    paired_points = []
    for point in ops_per_sec_points:
        try:
            paired_points.append((float(point[0]), float(point[3])))
        except ValueError:
            continue

    state.ops_per_second = bucket_time_series(paired_points)


def parse_system_metrics(raw_output: str, raw_monitor: dict, ops_per_second_len: int, cpu_quota, mem_quota) -> SystemMetrics:
    """Parse system metrics aligned to benchmark time series."""

    system_state = SystemMetrics(raw_monitor=raw_monitor)
    if not raw_monitor:
        return system_state
    
    # Set CPU and memory quota first
    system_state.cpu_quota = cpu_quota[0] / cpu_quota[1]
    system_state.memory_quota = mem_quota

    # Aligning time series for other metrics
    raw_benchmark_output = raw_output
    benchmark_abs_start_time = (raw_benchmark_output.split("..."))[0].splitlines()[-1].strip()
    benchmark_abs_start_time = datetime.strptime(benchmark_abs_start_time, "%Y/%m/%d-%H:%M:%S")
    benchmark_start_epoch = time.mktime(benchmark_abs_start_time.timetuple())

    monitor_start_time = raw_monitor.get("start_time")
    if monitor_start_time is None:
        return system_state

    offset_time = benchmark_start_epoch - int(monitor_start_time)
    offset_time = max(int(offset_time), 0)
    end_time = ops_per_second_len + offset_time

    cpu_usage_points = raw_monitor.get("cpu_usage_percentage_list", [])[offset_time:end_time]
    cpu_usage_points = [round(cpu_val, 2) for cpu_val in cpu_usage_points]
    cpu_usage_ts_points = [(cpu_val, ts + 1) for ts, cpu_val in enumerate(cpu_usage_points)]
    if cpu_usage_ts_points:
        system_state.cpu_usage = bucket_time_series(cpu_usage_ts_points)
    if cpu_usage_points:
        system_state.average_cpu_usage = round(sum(cpu_usage_points) / len(cpu_usage_points), 2)

    memory_usage_points_bytes = raw_monitor.get("memory_usage_bytes_list", [])[offset_time:end_time]
    memory_usage_points = [round(100 * mem_val / mem_quota, 2) for mem_val in memory_usage_points_bytes]
    memory_usage_ts_points = [(mem_val, ts + 1) for ts, mem_val in enumerate(memory_usage_points)]
    if memory_usage_ts_points:
        system_state.memory_usage = bucket_time_series(memory_usage_ts_points)
    if memory_usage_points:
        system_state.average_memory_usage = round(sum(memory_usage_points) / len(memory_usage_points), 2)

    return system_state


def parse_lsm_metrics(raw_output: str, raw_monitor: dict, ops_per_second_len: int) -> LSMMetrics:
    """Convert LSM mmap samples into aligned time series. Always returns an LSMMetrics container."""

    lsm_status = raw_monitor.get("lsm_status") if raw_monitor else None
    if not lsm_status:
        return LSMMetrics()

    samples = lsm_status.get("samples", [])
    if not samples or "start_time" not in lsm_status:
        return LSMMetrics()

    raw_benchmark_output = raw_output
    benchmark_abs_start_time = (raw_benchmark_output.split("..."))[0].splitlines()[-1].strip()
    benchmark_abs_start_time = datetime.strptime(benchmark_abs_start_time, "%Y/%m/%d-%H:%M:%S")
    benchmark_start_epoch = time.mktime(benchmark_abs_start_time.timetuple())

    lsm_start = lsm_status.get("start_time", 0)
    poll_interval = lsm_status.get("poll_interval", 1.0)

    offset_time = max(int(benchmark_start_epoch - int(lsm_start)), 0)
    end_time = ops_per_second_len + offset_time

    # Keep only samples that overlap the benchmark window
    filtered = []
    for sample in samples:
        rel_ts = int(sample.get("timestamp", lsm_start) - lsm_start)
        if offset_time <= rel_ts <= end_time:
            filtered.append((rel_ts, sample))

    if not filtered:
        return LSMMetrics()

    filtered.sort(key=lambda x: x[0])

    def _build_series(key):
        points = []
        values = []
        for rel_ts, sample in filtered:
            value = sample.get(key)
            if value is None:
                continue
            # Align to benchmark-relative timestamps starting at 1
            points.append((value, rel_ts - offset_time + 1))
            values.append(float(value))
        ts = bucket_time_series(points) if points else TimeSeries()
        avg = round(sum(values) / len(values), 2) if values else None
        return ts, avg

    l0_ts, l0_avg = _build_series("l0_file_count")
    running_ts, running_avg = _build_series("running_compactions")
    pending_ts, pending_avg = _build_series("pending_compactions")

    lsm_metrics = LSMMetrics(
        l0_file_count=l0_ts,
        running_compactions=running_ts,
        pending_compactions=pending_ts,
        average_l0_file_count=l0_avg,
        average_running_compactions=running_avg,
        average_pending_compactions=pending_avg,
    )

    log_update(f"[PDB] Parsed LSM metrics: Avg L0 files={l0_avg}, Avg Running Compactions={running_avg}, Avg Pending Compactions={pending_avg}")
    return lsm_metrics


def parse_benchmark_metrics(raw_output: str) -> BenchmarkMetrics:
    """Parse db_bench output into a BenchmarkMetrics object."""

    state = BenchmarkMetrics(raw_output=raw_output)

    error_line = extract_error_message(state.raw_output)
    if error_line:
        state.error = error_line
        return state
    
    extract_entries(state)
    extract_ops_time_series(state)

    if parse_benchmark_line(state):
        log_update(f"[PDB] Found benchmark data: {state.ops_per_sec} ops/sec")
        return state
    elif parse_thread_status_fallback(state):
        log_update(f"[PDB] Found benchmark data via thread status: {state.ops_per_sec} ops/sec")
        return state
    else:
        log_update("[PDB] No parseable data found")
        state.ops_per_sec = None
        state.error = "No recognizable benchmark data found"

        return state
