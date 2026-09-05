"""Deployment-readiness benchmarking."""

from parcelvla.bench.harness import (
    BenchmarkPoint,
    BenchmarkSuite,
    LatencyStats,
    ModuleMemory,
    RunStatus,
    SoakResult,
    frame_sweep,
    gpu_memory_gb,
    horizon_sweep,
    measure_first_action,
    measure_latency,
    memory_matrix,
    soak,
)

__all__ = [
    "BenchmarkPoint", "BenchmarkSuite", "LatencyStats", "ModuleMemory", "RunStatus",
    "SoakResult", "frame_sweep", "gpu_memory_gb", "horizon_sweep",
    "measure_first_action", "measure_latency", "memory_matrix", "soak",
]
