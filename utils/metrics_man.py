from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple


@dataclass
class TimeSeries:
    """Time series container with helper to match plotting signature."""

    timestamps: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)

    def as_tuple(self):
        return self.timestamps, self.values


@dataclass
class SystemMetrics:
    """System-level metrics captured alongside benchmark output."""

    raw_monitor: Optional[dict] = None

    cpu_usage: TimeSeries = field(default_factory=TimeSeries)
    memory_usage: TimeSeries = field(default_factory=TimeSeries)
    average_cpu_usage: Optional[float] = None
    average_memory_usage: Optional[float] = None
    cpu_quota: Optional[float] = None
    memory_quota: Optional[float] = None
    
    def to_dict(self):
        return {
            "cpu_usage_graph": list(self.cpu_usage.as_tuple()),
            "memory_usage_graph": list(self.memory_usage.as_tuple()),
            "average_cpu_usage": self.average_cpu_usage,
            "average_memory_usage": self.average_memory_usage,
            "cpu_quota": self.cpu_quota,
            "memory_quota": self.memory_quota,
        }


@dataclass
class LSMMetrics:
    """LSM-specific metrics collected from the RocksDB status mmap file."""

    l0_file_count: TimeSeries = field(default_factory=TimeSeries)
    running_compactions: TimeSeries = field(default_factory=TimeSeries)
    pending_compactions: TimeSeries = field(default_factory=TimeSeries)
    average_l0_file_count: Optional[float] = None
    average_running_compactions: Optional[float] = None
    average_pending_compactions: Optional[float] = None

    def to_dict(self):
        return {
            "l0_file_count_graph": list(self.l0_file_count.as_tuple()),
            "running_compactions_graph": list(self.running_compactions.as_tuple()),
            "pending_compactions_graph": list(self.pending_compactions.as_tuple()),
            "average_l0_file_count": self.average_l0_file_count,
            "average_running_compactions": self.average_running_compactions,
            "average_pending_compactions": self.average_pending_compactions,
        }


@dataclass
class BenchmarkMetrics:
    """Structured representation of db_bench output metrics."""

    raw_output: str
    error: Optional[str] = None

    entries: Optional[int] = None
    micros_per_op: Optional[float] = None
    ops_per_sec: Optional[float] = None
    total_seconds: Optional[float] = None
    total_operations: Optional[int] = None
    data_speed: Optional[float] = None
    data_speed_unit: str = "ops/sec"
    ops_per_second: TimeSeries = field(default_factory=TimeSeries)

    def to_dict(self):
        data = {
            "error": self.error,
            "entries": self.entries,
            "micros_per_op": self.micros_per_op,
            "ops_per_sec": self.ops_per_sec,
            "total_seconds": self.total_seconds,
            "total_operations": self.total_operations,
            "data_speed": self.data_speed,
            "data_speed_unit": self.data_speed_unit,
            "ops_per_second_graph": list(self.ops_per_second.as_tuple()),
        }
        return data


# Iteration-tracking helpers
@dataclass(frozen=True)
class IterationIndex:
    """Identifier for a run: major is the suggestions iteration, minor is for retries/fine-tuning/dynamic steps."""

    major: int
    minor: int = 0


@dataclass
class IterationData:
    """All artifacts for a single run of db_bench/finetune/etc."""

    options_text: str
    benchmark_metrics: BenchmarkMetrics
    system_metrics: SystemMetrics
    lsm_metrics: LSMMetrics
    reasoning: str = ""
    changed_values: Optional[Dict] = None
    parsed_options: Optional[Dict] = None
    db_bench_args: Optional[List] = None
    tag: str = "iteration"  # e.g., initial, retry, dynamic, finetune


@dataclass
class CompleteDataStore:
    """Container for all iterations' metrics, keeping ordering and helpers for legacy consumers."""

    iterations: List[Tuple[IterationIndex, IterationData]] = field(default_factory=list)

    def add_record(self, idx: IterationIndex, output: IterationData):
        self.iterations.append((idx, output))

    def add_record_from_parts(self, idx: IterationIndex, options_text: str, benchmark_metrics: BenchmarkMetrics,
                              system_metrics: SystemMetrics, lsm_metrics: LSMMetrics,
                              reasoning: str = "", changed_values: Optional[Dict] = None,
                              parsed_options: Optional[Dict] = None, db_bench_args: Optional[List] = None, tag: str = "iteration"): 
        iter_data = IterationData(
            options_text=options_text,
            benchmark_metrics=benchmark_metrics,
            system_metrics=system_metrics,
            lsm_metrics=lsm_metrics,
            reasoning=reasoning,
            changed_values=changed_values,
            parsed_options=parsed_options,
            db_bench_args=db_bench_args,
            tag=tag
        )
        self.iterations.append((idx, iter_data))

    def latest_options_text(self) -> str:
        return self.iterations[-1][1].options_text

    def ops_per_sec_series(self) -> List[float]:
        return [p.benchmark_metrics.ops_per_sec for p in self.ordered_outputs() if p.benchmark_metrics.ops_per_sec is not None]

    def ops_time_series_list(self) -> List[Tuple[str, List[float], List[float]]]:
        """Return list of (label, timestamps, values) for plotting per run."""
        series = []
        for idx, output in self.sorted_iterations():
            ts, vals = output.benchmark_metrics.ops_per_second.as_tuple()
            series.append((f"Iter-{idx.major}.{idx.minor}", ts, vals))
        return series

    def diffable_options(self) -> List[Dict]:
        return [p.parsed_options for p in self.ordered_outputs() if p.parsed_options is not None]

    def sorted_iterations(self) -> List[Tuple[IterationIndex, IterationData]]:
        return sorted(self.iterations, key=lambda pair: (pair[0].major, pair[0].minor))

    def ordered_outputs(self) -> List[IterationData]:
        """Return iteration outputs sorted by (major, minor)."""
        return [output for _, output in self.sorted_iterations()]
