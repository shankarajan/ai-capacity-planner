from __future__ import annotations

import math
from dataclasses import dataclass

GB = 1_000_000_000


class WorkloadError(ValueError):
    """The workload cannot be estimated as described."""


@dataclass(frozen=True)
class GpuPlan:
    weights_gb: float
    kv_cache_gb: float
    usable_gb_per_gpu: float
    gpus: int

    @property
    def total_gb(self) -> float:
        return self.weights_gb + self.kv_cache_gb

    @property
    def headroom_gb(self) -> float:
        return self.gpus * self.usable_gb_per_gpu - self.total_gb


def _positive(section: dict, *names: str) -> None:
    for name in names:
        if section[name] <= 0:
            raise WorkloadError(f"{name} must be greater than zero")


def plan_gpu(workload: dict) -> GpuPlan:
    """Estimate the fewest GPUs whose memory holds the weights and KV cache."""
    model, traffic, gpu = workload["model"], workload["traffic"], workload["gpu"]
    _positive(model, "parameters_billion", "weight_bytes", "layers", "kv_heads",
              "head_dimension", "kv_bytes")
    _positive(traffic, "concurrent_requests", "input_tokens", "output_tokens")
    _positive(gpu, "memory_gb", "usable_fraction")
    if gpu["usable_fraction"] > 1:
        raise WorkloadError("usable_fraction cannot be more than 1")

    weights_gb = model["parameters_billion"] * model["weight_bytes"]
    # Two tensors, key and value, for every layer and every token held.
    bytes_per_token = (
        2 * model["layers"] * model["kv_heads"]
        * model["head_dimension"] * model["kv_bytes"]
    )
    tokens = traffic["concurrent_requests"] * (
        traffic["input_tokens"] + traffic["output_tokens"]
    )
    kv_cache_gb = bytes_per_token * tokens / GB
    usable = gpu["memory_gb"] * gpu["usable_fraction"]
    gpus = math.ceil((weights_gb + kv_cache_gb) / usable)
    if gpu.get("isolated_slice") and gpus > 1:
        raise WorkloadError("the model does not fit in one isolated GPU slice")
    return GpuPlan(weights_gb, kv_cache_gb, usable, gpus)


def monthly_cost(api: dict) -> dict[str, float]:
    """Price input, cache writes, cache reads and output separately."""
    read, write = api["cache_read_share"], api["cache_write_share"]
    if min(read, write) < 0 or read + write > 1:
        raise WorkloadError("cache shares must be between 0 and 1 in total")
    price = api["price_per_million"]
    millions_in = api["requests_per_month"] * api["input_tokens"] / 1_000_000
    millions_out = api["requests_per_month"] * api["output_tokens"] / 1_000_000
    cost = {
        "input": millions_in * (1 - read - write) * price["input"],
        "cache_write": millions_in * write * price["cache_write"],
        "cache_read": millions_in * read * price["cache_read"],
        "output": millions_out * price["output"],
    }
    cost["total"] = sum(cost.values())
    cost["without_cache"] = millions_in * price["input"] + cost["output"]
    return cost
