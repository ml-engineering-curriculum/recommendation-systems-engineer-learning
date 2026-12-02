# exercise-04: Triton Serving with Batch-Aware Latency + ONNX Export

**Estimated effort:** 4 hours

## Objective

Take a trained DLRM-family ranker, export it through the chapter-04 **ONNX** path, deploy it behind **NVIDIA Triton Inference Server**, and operate the **dynamic-batching** knob against a chapter-01-style latency budget. Produce a latency / throughput frontier at multiple batch-window settings, with a measured cold-start penalty and a measured warm-up effect.

The exercise delivers a reproducible serving stack and a measurement write-up that could go into a stack standard.

## Prerequisites

- Chapter 04 of this module.
- Chapter 01 (budget framing).
- PyTorch ≥ 2.1, ONNX ≥ 1.14, ONNX Runtime ≥ 1.16, `onnxsim` for simplification.
- Docker + an NVIDIA GPU (A10, L4, A100, H100, or similar). CPU-only Triton is possible as a fallback.
- The Triton Inference Server image (`nvcr.io/nvidia/tritonserver:<version>-py3`).
- Optional: `perf_analyzer` (ships with Triton SDK) for load generation.

## Problem statement

You have a ranker whose target latency line is **P99 ≤ 10 ms** at the inference server (a subset of the chapter-01 15 ms ranker line, carving out queueing and post-processing). Export, serve, and tune.

## Requirements

### Part A — the model

Use either:

- The warm-started ranker from **exercise-02**, extracted to a dense-only module with the embedding lookup pre-baked (i.e., inputs are already-embedded dense vectors; the embedding table itself is served separately or is provided as a pre-computed input tensor).
- A fresh small DLRM: `(dense_features: 512) + (sparse_embeddings: 48 × 64 pooled)` → MLP (3 layers 1024 → 512 → 256) → 4-task sigmoid heads.

Train for just long enough to produce a stable set of weights (loss decreasing). Correctness of the model's recommendation quality is not the point; latency measurement is.

### Part B — ONNX export

1. Use `torch.onnx.export` with dynamic axes on the batch dimension. Set `opset_version` to at least 17.
2. Simplify with `onnxsim` (or `onnxruntime.transformers.optimizer` if applicable).
3. Verify numerical parity against PyTorch eager on a sample of 1 000 random inputs; mean absolute error should be < 1e-4 (fp32) or < 1e-2 (fp16).
4. Record the ONNX graph's op counts (via `onnx.helper` or `netron`'s CLI).

### Part C — Triton deployment

1. Author a `config.pbtxt` for the model with:
   - `platform: "onnxruntime_onnx"`.
   - `max_batch_size` set generously (e.g., 256).
   - A `dynamic_batching` block with `preferred_batch_size: [8, 32, 128]` and a `max_queue_delay_microseconds` you will sweep.
   - An `instance_group` of `count: 1, kind: KIND_GPU` (or `KIND_CPU` if GPU-less).
   - A `model_warmup` block that fires a representative batch at load time.
2. Lay out the Triton model repository: `<repo>/ranker/1/model.onnx`, `<repo>/ranker/config.pbtxt`.
3. Launch Triton via Docker; verify it accepts requests via `curl` or `tritonclient`.

### Part D — the latency sweep

For each `max_queue_delay_microseconds` ∈ {0, 500, 1000, 2000, 5000, 10000} μs:

1. Launch Triton with that config.
2. Use `perf_analyzer -m ranker --concurrency-range 1:64:8 --measurement-interval 10000` (or an equivalent custom client).
3. Record p50 / p95 / p99 latency, QPS, average batch size dispatched, GPU utilisation.

Produce:

- A single plot: **p99 latency on y-axis vs QPS on x-axis**, one series per queue-delay setting.
- A table identifying the setting that hits the ≤ 10 ms P99 at the maximum QPS.

### Part E — cold-start and warm-up

1. Stop Triton. Start Triton. Immediately fire a single request; measure latency.
2. Repeat with a `model_warmup` configured; measure the first request after warm-up completes.
3. Report the cold-start penalty (ms added to P99 of the first ~100 requests) with and without warm-up.
4. Explain the mechanism (CUDA context init, ORT session tuning, kernel autotuning) based on the Triton server log.

### Part F — co-serving with CPU

1. Add a second model to the repository — a small post-processing model (e.g., a 2-layer MLP calibrator). Configure it with `instance_group: KIND_CPU`.
2. Define a Triton **ensemble** that runs `ranker → calibrator`.
3. Hit the ensemble endpoint; measure end-to-end latency; compare to the ranker alone.

### Part G — the write-up `TRITON_SERVING.md`

In 2–4 pages:

- Describe the ONNX export flow, the simplification result, and the numerical-parity check.
- Report the Part D sweep plot and the chosen operating point. Explain the trade (higher queue delay means better throughput at higher batch sizes but worse P99 under low load).
- Report the Part E cold-start penalty and the warm-up effect.
- Report the Part F ensemble measurement and discuss when co-serving CPU + GPU is worth the wiring.
- Name what you would change if the budget were P99 ≤ 5 ms (e.g., TensorRT backend, FP16, smaller model, pre-process compression).

## Starter guidance

- The NVIDIA Triton `server/docs` repo has model-repository templates; start from there rather than from scratch.
- `perf_analyzer` is preferable to a custom load generator for comparable numbers — it emits Prometheus-compatible histograms and handles warm-up itself.
- Dynamic axes in `torch.onnx.export` are set via `dynamic_axes={"input_0": {0: "batch"}, "output_0": {0: "batch"}}` — missing this is the #1 export mistake.
- The default `max_queue_delay_microseconds=0` effectively disables dynamic batching; include it as a baseline.
- If you don't have a GPU, use the ONNX Runtime CPU execution provider. The numbers will be larger but the shape of the curves is the same.
- A second numerical-parity check *after* Triton deployment is worth doing — Triton's I/O serialisation can introduce dtype or layout differences.

## Acceptance criteria

- ONNX export completes, is simplified, and passes parity vs PyTorch eager.
- Triton serves the model and responds to `tritonclient` requests.
- Part D's sweep plot is generated with at least six operating points.
- A single setting is called out as the operating point meeting the P99 ≤ 10 ms budget.
- Part E's cold-start penalty is measured and the warm-up effect is shown.
- Part F's ensemble runs end-to-end.
- The write-up is defensible — a reviewer could rebuild the serving tier from it.

## Stretch goals

- **TensorRT backend.** Convert the ONNX to a TensorRT plan (`trtexec`); re-run the sweep with `platform: "tensorrt_plan"`; report the speed-up vs ONNX Runtime.
- **FP16 vs FP8.** Repeat the sweep in FP16 (and FP8 where hardware allows); report the latency and numerical-parity trade.
- **Multi-instance.** Set `instance_group.count = 2`; re-run the sweep; show the throughput gain and the HBM cost.
- **Shadow routing.** Add a second model version in the repo; route a fraction of requests to it via a client-side flag; compute agreement between the two versions. This is the chapter-06 shadow stage in miniature.
- **AOTInductor.** Re-export via `torch.export` + `torch._inductor.aot_compile`; serve the `.so` via a TorchServe handler (or a custom C++ Triton backend); compare against the ONNX Runtime baseline.
- **Autoscaling.** Run the sweep against three replicas; measure throughput scaling; demonstrate the KPIs an autoscaler would act on (queue time, concurrent request count).
