import copy
import json
from pathlib import Path

import pytest

from ai_capacity import WorkloadError, monthly_cost, plan_gpu
from ai_capacity.__main__ import main

EXAMPLE = "examples/workload.json"


@pytest.fixture
def workload():
    return copy.deepcopy(json.loads(Path(EXAMPLE).read_text()))


def test_memory_matches_hand_calculation(workload):
    plan = plan_gpu(workload)
    assert plan.weights_gb == 16
    # 2 x 32 layers x 8 heads x 128 x 2 bytes = 131,072 bytes per token
    assert plan.kv_cache_gb == pytest.approx(131_072 * 32 * 4500 / 1e9)
    assert plan.gpus == 2


def test_more_memory_needs_fewer_gpus(workload):
    workload["gpu"]["memory_gb"] = 48
    assert plan_gpu(workload).gpus == 1


def test_kv_cache_grows_with_concurrency(workload):
    before = plan_gpu(workload).kv_cache_gb
    workload["traffic"]["concurrent_requests"] *= 2
    assert plan_gpu(workload).kv_cache_gb == pytest.approx(2 * before)


def test_model_cannot_span_isolated_slices(workload):
    workload["gpu"]["isolated_slice"] = True
    with pytest.raises(WorkloadError):
        plan_gpu(workload)


@pytest.mark.parametrize(
    "section,field,value",
    [("model", "layers", 0), ("traffic", "input_tokens", -1), ("gpu", "usable_fraction", 1.1)],
)
def test_bad_values_are_rejected(workload, section, field, value):
    workload[section][field] = value
    with pytest.raises(WorkloadError):
        plan_gpu(workload)


def test_cost_matches_hand_calculation(workload):
    cost = monthly_cost(workload["api"])
    # 400 million input tokens and 50 million output tokens
    assert cost["input"] == pytest.approx(200)
    assert cost["cache_write"] == pytest.approx(50)
    assert cost["cache_read"] == pytest.approx(56)
    assert cost["output"] == pytest.approx(500)
    assert cost["total"] == pytest.approx(806)
    assert cost["without_cache"] == pytest.approx(1300)


def test_cache_shares_cannot_exceed_one(workload):
    workload["api"]["cache_read_share"] = 0.99
    with pytest.raises(WorkloadError):
        monthly_cost(workload["api"])


def test_exit_codes(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("{}")
    assert main([EXAMPLE]) == 0
    assert main([str(broken)]) == 2
    assert main([]) == 2
