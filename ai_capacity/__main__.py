"""Usage: python -m ai_capacity workload.json"""

import json
import sys
from pathlib import Path

from .estimate import WorkloadError, monthly_cost, plan_gpu


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        workload = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
        plan = plan_gpu(workload)
        cost = monthly_cost(workload["api"]) if "api" in workload else None
    except KeyError as error:
        print(f"error: missing field {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print("GPU memory")
    print(f"  Weights      {plan.weights_gb:8.1f} GB")
    print(f"  KV cache     {plan.kv_cache_gb:8.1f} GB")
    print(f"  Total        {plan.total_gb:8.1f} GB")
    print(f"  Minimum GPUs {plan.gpus:8d}")
    print(f"  Headroom     {plan.headroom_gb:8.1f} GB")
    if cost:
        print("API cost per month")
        for name in ("input", "cache_write", "cache_read", "output", "total"):
            print(f"  {name.replace('_', ' ').capitalize():<12} {cost[name]:8.2f}")
        print(f"  {'No caching':<12} {cost['without_cache']:8.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
