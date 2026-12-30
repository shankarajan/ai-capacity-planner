# ai-capacity-planner

[![tests](https://github.com/shankarajan/ai-capacity-planner/actions/workflows/tests.yml/badge.svg)](https://github.com/shankarajan/ai-capacity-planner/actions/workflows/tests.yml)

Answer two questions before you buy GPUs or sign an API contract: how much GPU memory does this AI workload need, and what will the tokens cost? Describe the model and traffic in one file and get both.

**Jump to:** [Start](#start) · [Architecture](#architecture) · [GPU, NPU or API](#gpu-npu-or-managed-api) · [How it calculates](#how-it-calculates) · [GPU sharing](#sharing-a-gpu) · [Token practices](#spending-fewer-tokens) · [Reference](#workload-file-reference) · [File tree](#file-tree) · [Vendor documentation](#vendor-documentation)

## Start

Requires Python 3.11 or later and has no dependencies.

```bash
git clone https://github.com/shankarajan/ai-capacity-planner.git
cd ai-capacity-planner
python -m ai_capacity examples/workload.json
```

The example is an 8-billion-parameter model serving 32 requests at once on 24 GB GPUs:

```text
GPU memory
  Weights          16.0 GB
  KV cache         18.9 GB
  Total            34.9 GB
  Minimum GPUs        2
  Headroom          8.3 GB
API cost per month
  Input          200.00
  Cache write     50.00
  Cache read      56.00
  Output         500.00
  Total          806.00
  No caching    1300.00
```

The model fits on one 24 GB GPU, but the model plus its working memory does not. That gap is the usual surprise. The prices in the example are made up, so replace them with your provider's current ones.

## Architecture

![Workflow from an application request, through capacity planning, to a GPU, an NPU or a managed API](docs/architecture.svg)

Open and edit in draw.io: [architecture](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fshankarajan%2Fai-capacity-planner%2Fmain%2Fdocs%2Farchitecture.drawio) · [workflow](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fshankarajan%2Fai-capacity-planner%2Fmain%2Fdocs%2Fworkflow.drawio)

## GPU, NPU or managed API

| Choose | When | Watch out for |
|---|---|---|
| **GPU you run** | Steady high volume, data that must stay on your systems, custom models | Idle hardware, KV cache limits, driver and firmware upkeep |
| **NPU on the device** | Small models, offline or private use, long battery life | Model must be converted and often quantized; support differs by chip |
| **Managed API** | Changing demand, the most capable models, a quick start | Rate limits, data residency, output-heavy workloads |

Microsoft sets the bar for Copilot+ PCs at an NPU of more than 40 trillion operations per second (TOPS). TOPS is a peak figure. It does not predict tokens per second, so measure your own model on the target device.

## How it calculates

```text
weights   = parameters x bytes per parameter
KV cache  = 2 x layers x KV heads x head dimension x bytes
            x (input + output tokens) x concurrent requests
GPUs      = (weights + KV cache) / usable memory per GPU, rounded up
```

![What the estimate uses, as a flowchart](docs/workflow.svg)

**What it leaves out:** speed. Memory tells you whether a workload fits, not whether it is fast enough. Always follow up with a load test that measures time to first token and inter-token latency.

The KV cache figure is the worst case, where every request holds its full length at once. Serving engines that page, share or quantize the cache need less. Some models share KV heads differently or use sliding windows, and the formula does not cover those. Many engines also split a model only across 2, 4 or 8 GPUs, so round up to a count yours supports.

## Sharing a GPU

| Method | Memory isolation | Fault isolation | Good for |
|---|---|---|---|
| Multi-Instance GPU (MIG) | Yes, in hardware | Yes | Several teams or production services |
| Time-slicing | No | No | Development, light or bursty jobs |
| Whole GPU | Not shared | Not shared | Large models, strict latency |

To plan for a MIG slice, set `memory_gb` to the size of the slice and `isolated_slice` to `true`. The planner then reports an error if the model does not fit in one.

## Spending fewer tokens

1. **Measure first.** Count tokens with your provider's tool. Different models count the same text differently.
2. **Put stable text first.** Prompt caching reuses a matching beginning, so keep instructions and reference material ahead of the part that changes.
3. **Price writes and reads separately.** Cache writes can cost more than normal input. Caching pays off only when the text is reused before it expires.
4. **Limit output.** Output tokens usually cost several times more than input.
5. **Retrieve less.** Send the passages that matter, not whole documents.
6. **Match the model to the task.** Use a smaller model for routing and extraction, and check quality on your own examples.
7. **Load skills on demand.** Keep a skill file under 500 lines, and move detail into files that are read only when needed.

## Workload file reference

| Field | Meaning | Where to find it |
|---|---|---|
| `model.parameters_billion` | Model size | Model card |
| `model.weight_bytes` | 2 for FP16 or BF16, 1 for 8-bit, 0.5 for 4-bit | Model format |
| `model.layers` | Number of layers | Model configuration file |
| `model.kv_heads` | Key and value heads | Model configuration file |
| `model.head_dimension` | Usually hidden size divided by attention heads | Model configuration file |
| `model.kv_bytes` | Bytes per cache value | Serving engine settings |
| `traffic.*` | Peak requests at once, and tokens per request | Your logs |
| `gpu.memory_gb` | Memory of one GPU or slice | Vendor data sheet |
| `gpu.usable_fraction` | Share left after runtime overhead, such as 0.9 | A load test |
| `gpu.isolated_slice` | Optional, `true` for a MIG slice | Your GPU setup |
| `api.*` | Optional, volumes, cache shares and prices | Provider price list |

**Exit codes:** `0` success, `2` the file could not be used.

### Use it from Python

```python
from ai_capacity import plan_gpu, monthly_cost

plan = plan_gpu(workload)
print(plan.gpus, plan.headroom_gb)
```

## File tree

```text
ai-capacity-planner/
├── .github/workflows/tests.yml  runs the tests on every change
├── ai_capacity/
│   ├── estimate.py              the calculations
│   └── __main__.py              the command line
├── docs/               diagrams, as images and editable draw.io files
├── examples/workload.json       start from this file
├── tests/test_estimate.py       checked against hand calculations
└── LICENSE
```

## Vendor documentation

| Topic | Source |
|---|---|
| Sizing GPUs for inference | [NVIDIA: How to size GPUs for AI inference](https://developer.nvidia.com/blog/how-to-size-gpus-for-ai-inference-and-tco-without-overspending/) |
| Latency metrics | [NVIDIA NIM: LLM metrics](https://docs.nvidia.com/nim/benchmarking/llm/metrics) |
| MIG | [NVIDIA: MIG user guide](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/introduction.html) |
| Time-slicing | [NVIDIA GPU Operator: GPU sharing](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html) |
| NPUs in Windows | [Microsoft: Copilot+ PCs developer guide](https://learn.microsoft.com/en-us/windows/ai/npu-devices/) |
| Execution providers | [Microsoft: Accelerate models with Windows ML](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/accelerate-ai-models) |
| Reserved API capacity | [Microsoft Foundry: Provisioned throughput sizing](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/provisioned-throughput-sizing) |
| Prompt caching | [Claude: Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) |
| Token counting | [Claude: Token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting) |
| Skill size | [Agent Skills: Best practices](https://agentskills.io/skill-creation/best-practices) |
| Architecture on AWS | [AWS Well-Architected: Generative AI Lens](https://docs.aws.amazon.com/wellarchitected/latest/generative-ai-lens/generative-ai-lens.html) |
| Architecture on Google Cloud | [Google Cloud Well-Architected Framework](https://docs.cloud.google.com/architecture/framework) |

## Questions and contributions

Issues and pull requests are welcome, especially measured results that disagree with an estimate. If this helped you, a star helps others find it.

## License and trademarks

[MIT](LICENSE). This is an independent project, not affiliated with or endorsed by any vendor named here. Diagrams were made with draw.io. Product names and icons belong to their owners.
