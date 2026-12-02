# Inference Servers: Triton, TorchServe, TF-Serving, ONNX Runtime, torch.export + AOTInductor

## Motivation

Chapter 02 covered the embedding tables that hold the sparse side of a ranker. Chapter 03 covered the ANN tier that generates candidates. This chapter covers the third expensive serving surface: **the dense model forward pass** — the MLP, the feature interaction, the multi-task heads, the reranker — and the inference server that packages it.

The 15 ms ranker line from the chapter-01 budget is the forward pass's share. Within it, the inference server decides:

- **How requests are batched.** A per-request-batch-of-one burns GPU tensor-cores; a batch-size-128 window of 50 ms blows the latency line.
- **Which framework + runtime executes the graph.** PyTorch eager, TorchScript, `torch.export` + AOTInductor, ONNX Runtime, TensorRT, TF-Serving — each has different ahead-of-time compilation and different GPU-utilisation profiles.
- **How many models share the hardware.** One big ranker + one reranker + one bandit policy + one shadow-model-for-eval often live on the same GPU; the server's ensemble / instance-group discipline decides whether they share nicely.
- **What portion of the hardware is CPU vs GPU.** Small embedding lookups, calibration, and lightweight rerankers run on CPU; the ranker's MLP is GPU — the server must route accordingly.

This chapter walks the server landscape (Triton, TorchServe, TF-Serving, ONNX Runtime, `torch.export` + AOTInductor), the batching discipline, and the GPU + CPU co-serving patterns.

## What an inference server actually does

Given a trained model binary and a request stream, an inference server's job is to:

1. **Accept requests** over gRPC / HTTP / a shared-memory channel.
2. **Pre-process** — turn request payloads into model-shaped tensors (collation, padding, type conversion).
3. **Batch** — collect requests across a window to form larger forward-pass batches.
4. **Execute** — run the model on CPU / GPU, possibly on multiple model instances per device.
5. **Post-process** — un-batch, calibrate, apply per-task scaling.
6. **Return** responses, log metrics, update the batching window.

Every server does these steps; they differ in which runtimes they accelerate, how dynamic batching works, how multi-model is supported, and how deployments are versioned.

## NVIDIA Triton Inference Server

Triton is the cross-framework, cross-hardware default. It runs TensorRT, ONNX Runtime, PyTorch (via LibTorch), TensorFlow SavedModel, Python-backed, and OpenVINO models — on GPU, CPU, or both — behind one HTTP / gRPC API.

Core Triton primitives the recsys engineer needs to know:

- **Model repository.** A directory layout (`<model>/<version>/model.plan` etc.) that Triton polls; a new version drops in without restart. Each model has a `config.pbtxt` that names input / output tensors, max batch size, dynamic-batching policy, and instance group.
- **Dynamic batching.** Triton collects pending requests up to a time window (`max_queue_delay_microseconds`) or a size (`max_batch_size`) and dispatches one batch. The config tunes the window to the surface's latency budget: for a 15 ms ranker line, the batch window is typically 2–8 ms.
- **Instance groups.** `count > 1` runs multiple parallel instances of the model (on the same GPU or across GPUs). Multi-instance raises throughput at the cost of per-GPU memory.
- **Ensembles.** A DAG of models that Triton executes in-process: preprocessing → embedding lookup → ranker → calibration → post. The DAG avoids the round-trip overhead of calling N separate services.
- **Business Logic Scripting (BLS).** A Python backend that lets you orchestrate per-request control flow (branching, retries, early-exit) without leaving the server process.

### Why Triton is the default for ranker serving

- **TensorRT.** The TensorRT backend converts an ONNX graph into a kernel-level-optimised engine. For a ranker whose shapes are mostly known (fixed embedding dim, dynamic batch), TensorRT produces 2–5× latency improvements over PyTorch eager on the same hardware.
- **Mixed-framework reality.** A production ranker is often a PyTorch model; the reranker might be a LightGBM / XGBoost CPU model; a bandit policy might be a TensorFlow model inherited from an earlier team. Triton serves all three from one process.
- **Dynamic batching semantics.** The window and size are first-class; the config tunes the latency / throughput trade without rebuilding the model.
- **Model version routing.** `latest`, specific version pinning, A/B routing via client headers — all configured without code changes.
- **Metrics.** Prometheus-compatible histograms for per-model queue time, compute time, inference time; essential for the chapter-01 instrumentation contract.

### A Triton model config sketch

```
# <repository>/ranker/config.pbtxt
name: "ranker"
platform: "tensorrt_plan"
max_batch_size: 256

input [
  { name: "dense_features",  data_type: TYPE_FP32, dims: [ 512 ] },
  { name: "sparse_embeddings", data_type: TYPE_FP32, dims: [ 48, 64 ] }
]
output [
  { name: "logits", data_type: TYPE_FP32, dims: [ 4 ] }  # 4-task head
]

instance_group [ { kind: KIND_GPU, count: 2, gpus: [ 0 ] } ]

dynamic_batching {
  preferred_batch_size: [ 32, 64, 128 ]
  max_queue_delay_microseconds: 5000  # 5 ms batching window
}
```

The 5 ms batching window plus a GPU forward of ~8 ms on an H100 for a modest ranker leaves ~2 ms for queue + response assembly — fits the chapter-01 15 ms line.

## TorchServe

TorchServe is the PyTorch-native server, maintained by Meta + AWS. It serves TorchScript / `torch.export`-produced binaries (and `.pt` eager models via the Python handler) over HTTP / gRPC.

When to pick TorchServe over Triton:

- **PyTorch-only shop.** The team writes only PyTorch, the models never leave PyTorch, and the benefits of Triton's multi-framework capability are unused. Avoid the Triton learning curve.
- **Python-heavy pre/post-processing.** TorchServe's Python handlers are a single flat file per model; Triton's Python backend is more structured but also more ceremony.
- **AWS SageMaker integration.** TorchServe is the default container for SageMaker PyTorch endpoints.

What TorchServe gives up vs Triton:

- No TensorRT backend natively (you can convert to TensorRT and serve the engine, but TorchServe is not the natural home).
- Dynamic batching exists but is less first-class than Triton's.
- Multi-framework serving requires one TorchServe per framework.

For recsys serving at scale, Triton is more common; TorchServe is common at smaller shops and SageMaker customers.

## TF-Serving

TF-Serving is the TensorFlow-native server. For teams whose rankers are TensorFlow (Google-shop lineage, TFX pipelines, TFRS retrievers), TF-Serving is the direct path: `tf.saved_model` → TF-Serving binary.

- **Strong SavedModel versioning.** The polling model-repository shape predates Triton's and is well-battle-tested.
- **Dynamic batching.** First-class.
- **Sparse table integration.** When the model holds its embedding tables inside the SavedModel (small-to-medium catalogs), TF-Serving handles the serving-side lookup cleanly. For large-table recsys the HPS pattern from chapter 02 displaces this.

TF-Serving does one framework well; in a mixed-framework shop Triton subsumes it.

## ONNX Runtime

ONNX Runtime (ORT) is a standalone inference runtime from Microsoft. It consumes ONNX graphs, applies graph-level optimisations (constant folding, operator fusion, memory re-use), and executes via an **Execution Provider** (CPU, CUDA, TensorRT, OpenVINO, ROCm, DirectML, CoreML, DNN, Web, mobile NN).

Three shapes of use:

- **Inside a server.** Triton's `onnxruntime_onnx` backend runs ORT internally. This is the common path.
- **Embedded in-process.** A Python / C++ / C# app can embed ORT directly without a server. Common for low-QPS recsys (small customer tenant; on-device recsys; hybrid-cloud edges).
- **Browser / mobile recsys.** ORT Web and ORT Mobile run the same ONNX graph on JavaScript / TFLite-adjacent hardware. Edge-recsys that scores candidates on-device uses this.

Why ONNX matters: it is a *neutral* graph format. A PyTorch ranker exported to ONNX can be served by Triton, by ORT standalone, converted to TensorRT, or even converted to Apple's Core ML — without re-training. Many teams freeze a ranker in ONNX as their *serving artefact*, letting the underlying serving stack evolve without touching training.

### The ONNX export caveat

Not every operator is supported in every ORT version. A PyTorch model that uses a bleeding-edge operator may need a custom op, an opset upgrade, or a graph rewrite. Validate the ONNX export's numerical parity against PyTorch eager on a sample — a silent operator fallback to FP32 on an FP16-trained model produces subtle quality regressions that look like data drift.

## torch.export + AOTInductor

`torch.export` is PyTorch 2.x's capture mechanism for the model graph (a successor to TorchScript; more faithful to eager semantics). **AOTInductor** is the ahead-of-time compiler that lowers the exported graph to a compiled shared library (`.so`) — PyTorch's native alternative to TorchScript's LibTorch loader.

- **Output is a `.so`** (CUDA or CPU) plus a small config file. The serving process loads the `.so` with `AOTInductorModel::load()` and runs forward passes without the Python interpreter.
- **Graph fidelity.** `torch.export` captures dynamic shapes, control flow (to a bounded extent), and operator semantics more faithfully than TorchScript did.
- **Compilation benefits.** AOTInductor applies kernel fusion, autotuning, and memory-planning at compile time; serving sees the optimised artefact.

When to pick `torch.export` + AOTInductor:

- You are on PyTorch 2.x and want to stay inside the PyTorch ecosystem (avoid the ONNX round-trip).
- You want ahead-of-time compilation benefits without Triton's TensorRT backend complexity.
- You want a single compiled artefact to drop into a TorchServe deployment or into a custom C++ serving binary.

When to pick ONNX + Triton (TensorRT backend):

- The hardware is NVIDIA and TensorRT's vendor-specific optimisations outperform AOTInductor.
- The serving tier is already Triton (ensembles, model-repository polling, mixed frameworks).

Both paths converge on the same shape: *compile the ranker ahead of time, serve the compiled artefact, do not run the Python training stack at serving*.

## Batching: the single most important serving tuning knob

The ranker's latency budget is spent partly in queueing, partly in the forward pass. The dynamic-batching window decides the split.

### Why batching helps at all

A GPU forward pass of a ranker is typically **compute-bound** for small inputs (batch-of-1 does not fill the tensor cores) and **throughput-optimal** at a batch size where the arithmetic intensity saturates the GPU's memory bandwidth. For an MLP-heavy ranker on an H100, that "sweet spot" is often batch-of-32 to batch-of-128.

- **Batch-of-1 latency.** Fast wall-clock, but GPU-hours per request are poor.
- **Batch-of-N latency** is roughly constant up to the "saturation" N, then grows linearly. So per-request latency *decreases* up to saturation (parallelism wins), then is flat, then grows.

The dynamic-batching window exposes two knobs:

- `max_queue_delay_microseconds` — the time the server will wait to accumulate requests.
- `preferred_batch_size` / `max_batch_size` — the sizes the server prefers / caps.

### Tuning for the chapter-01 line

Given a 15 ms ranker budget and a forward-pass P99 of 8 ms at batch 64 and 10 ms at batch 128 and 6 ms at batch 1:

- Set `max_queue_delay_microseconds = 5000` (5 ms). Saves 2–3 ms of queueing headroom for the tail.
- Set `preferred_batch_size = [32, 64, 128]`. The server prefers to dispatch when one of these sizes is reached; otherwise dispatches at the window expiry.
- Measure P99 queueing + P99 compute + P99 post separately. The sum should be inside the budget line; deviations show up as queueing-dominated incidents (window too long) or compute-dominated incidents (window too short, dispatching tiny batches).

### Batch-aware shapes

The ranker's forward pass should be **shape-stable** across the batch sizes the server will see. Models with dynamic shapes that vary within a request (e.g., a per-user sequence length) need to be bucketed — Triton's `ragged_batching` or an explicit padding strategy keeps the GPU kernels at canonical shapes.

## GPU + CPU co-serving

A recsys surface routinely runs on both:

- **GPU** for the dense ranker (the MLP + feature interactions). H100 / A100 / L4 class — chosen for budget and surface's QPS.
- **CPU** for the reranker (MMR / DPP diversity re-rank, a rule-based bandit, a GBDT calibrator).
- **CPU** for the ANN retrieval (chapter 03), unless batch-serving on GPU.
- **CPU** for the feature fetch tier.

The co-serving discipline:

- **Triton instance groups** explicitly route models to `KIND_GPU` or `KIND_CPU`. Within the same `config.pbtxt` you can define separate instance groups for GPU and CPU instances of the same model (useful for a shadow CPU-only model that serves overflow traffic when GPUs are saturated).
- **Model placement by latency class.** A fast GBDT calibrator on CPU at 1 ms is faster than the same model on GPU through a kernel-launch overhead. Not everything benefits from GPU.
- **Per-replica GPU-sharing policy.** Multiple instances of one model per GPU (via instance groups) share HBM; multiple *different* models per GPU require careful HBM accounting — MIG on A100/H100 is one option, multi-stream kernel scheduling another.
- **Autoscaling independence.** The GPU-intensive ranker and the CPU-intensive reranker scale at different ratios; serve them from different Kubernetes deployments so autoscaling is independent.

## Warm-up, cold-start, and the first request

A newly-booted inference server pays cold-start costs on the first requests:

- CUDA context initialisation: tens of ms.
- Model weights page-fault in from mmap: tens to hundreds of ms per GB.
- Kernel autotuning for TensorRT / Triton: seconds.
- Triton's `warmup` config section lets you pre-fire a small batch of representative requests during model load; the P99 spike on cold load disappears.

Chapter 06's canary / rollback pipeline relies on this: a canary pod that pages P99 on cold-start every deploy is a canary that cannot be used as an SLO signal. Warm-up is a release-pipeline requirement, not a nice-to-have.

## Serving metrics the inference server must emit

- **Queue time histogram per model.** The time a request spent waiting in the dynamic-batching queue.
- **Compute time histogram per model.** The forward-pass wall-clock.
- **Total inference time histogram per model.** Queue + compute + post.
- **Batch-size histogram.** The distribution of actual batch sizes the server dispatched. If the preferred size is 64 but the actual is almost always 2, the window is too short for the traffic.
- **GPU utilisation / memory.** Per-model-instance.
- **Request failure rate** by error class (deadline exceeded, OOM, model-missing, etc.).
- **Model version in use.** Essential for the chapter-06 canary signal.

Triton exposes all of the above as Prometheus histograms; TorchServe and TF-Serving expose comparable metrics with slightly different names.

## What to NOT do

- **Do not serve the training Python stack.** PyTorch eager through a Flask or FastAPI wrapper is a serving anti-pattern — Python GIL, no graph compilation, no batching. Compile the model (ONNX, `torch.export`, SavedModel) and serve the artefact.
- **Do not skip the warm-up config.** Cold pods will page your on-call every deploy.
- **Do not set `max_queue_delay` to zero.** Every batch becomes batch-of-1; throughput collapses; GPU-hours per request skyrocket.
- **Do not set `max_queue_delay` to the whole budget line.** The batching window steals the entire budget; forward-pass latency is minimal but queueing P99 exceeds the SLO.
- **Do not forget to version the model.** A single `latest` pointer with no version-pinning means rollback requires a redeploy; versioned paths roll back instantly.
- **Do not co-locate a shadow model with the production model on the same instance group.** Shadow models that spike a GPU during a bad-input event degrade production; isolate their instance group.

## Summary

- **Triton** is the cross-framework default for recsys serving — TensorRT + ONNX Runtime + LibTorch + TensorFlow, dynamic batching, ensembles, instance groups, Prometheus metrics.
- **TorchServe** is the PyTorch-native server; **TF-Serving** is the TensorFlow-native server. Pick them when your stack is one framework and the multi-framework capability of Triton is unused.
- **ONNX Runtime** is a neutral runtime + graph format; ONNX is the common serving artefact a PyTorch or TF model gets frozen into.
- **`torch.export` + AOTInductor** is PyTorch 2.x's native ahead-of-time compile path; it produces a `.so` serving artefact.
- **Dynamic batching** is the single most important serving knob — the window size and preferred batch sizes set the queueing / compute split inside the latency budget.
- **GPU + CPU co-serving** is first-class: ranker on GPU, reranker / calibrator / retrieval on CPU; Triton routes with instance groups.
- **Warm-up** is release-pipeline required; cold pods page the on-call otherwise.
- **Metrics** from the inference server — per-model queue / compute / total / batch-size histograms — feed the chapter-01 instrumentation contract and the chapter-06 canary.

Chapter 05 picks up the training side: how a ranker gets continuously retrained, what the backfill-safe deploy contract is, and how ByteDance Monolith's online-learning shape informs the discipline.
