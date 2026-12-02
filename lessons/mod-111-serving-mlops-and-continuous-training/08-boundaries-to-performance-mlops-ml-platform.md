# Boundaries — to `ai-infra-performance-learning`, `ai-infra-mlops-learning`, `ai-infra-ml-platform-learning`

## Motivation

Chapters 01–07 named the serving, continuous-training, and release work a level-40 Recommendation Systems Engineer owns. Much of that work *looks like* it should belong to adjacent tracks: fused kernels could belong to a performance engineer, release pipelines could belong to an MLOps engineer, self-service serving infra could belong to an ML platform engineer.

Those tracks exist as peers. mod-101 chapter 04 of this track names the general handoff shape across the role landscape; this chapter specialises it to the three serving-adjacent peers and writes down the specific contracts a recsys engineer signs with each.

The point is not "we don't do that" or "they don't do this." It is: at level 40, you know who owns what, you know what you ask for, you know what you produce in return, and you know what breaks if the contract is skipped.

## The peer landscape

Three serving-adjacent peer tracks:

| Peer track | Level | What they own that this track consumes |
|---|---|---|
| `ai-infra-performance-learning` | 30 | Fused kernel implementations, memory-planning, compiler-level graph optimisations, hardware-vendor-specific primitives |
| `ai-infra-mlops-learning` | 25 | The release-pipeline tooling (CI/CD for models, deployment orchestrators, generic feature-store surfaces, registry infrastructure) |
| `ai-infra-ml-platform-learning` | 30 | The self-service serving platform that multiple ML teams share — the Triton + K8s + registry + monitoring stack as a product |

The level numbers signal scope — level-30 peers own deep technical craft within their lane; this track's level-40 scope is the end-to-end domain integration. A level-40 engineer can disagree with a peer; the disagreement is part of the handoff, not an escalation.

## Boundary 1 — to `ai-infra-performance-learning`

### What they own

- Deep kernel-level performance of the dense MLP, the feature-interaction layer, and the embedding gather/pool kernels.
- Operator fusion across the ranker's forward pass (e.g., fused linear-bias-activation, fused embedding-bag-interaction).
- Precision and quantisation primitives (FP16, BF16, FP8 via TransformerEngine, INT8 for CPU inference).
- CUDA / HIP / SYCL kernel implementations behind primitives like `batched_embedding_bag`, `jagged_tensor_ops`, `all_to_all`.
- Vendor hardware-specific optimisations: TensorRT plan compilation, cuDNN tuning, oneDNN tuning, XLA lowering, MLIR lowering.
- The MLPerf-leading kernel work (chapter 07) — the implementation side of MLPerf results.

### What this track owns

- The *choice* of model architecture and the ranker's floor-performance target.
- The *choice* of inference server (chapter 04) and the serving topology (chapters 02–03).
- The latency budget (chapter 01) and the per-stage SLO contracts the kernels must satisfy.
- End-to-end measurements — "the cascade spends 15 ms in the ranker line" — that frame where kernel work is worth the investment.

### The handoff contract

A level-40 recsys engineer:

- **Produces** a ranker reference implementation (PyTorch / TF) plus a canonical export (ONNX / `torch.export` / SavedModel) plus a batch of representative inputs. This is the artefact the performance team optimises against.
- **Produces** a latency / throughput target: "this model must serve at P99 ≤ 10 ms and batch 128 on hardware X, else the chapter-01 budget line breaks."
- **Produces** correctness oracles — expected outputs on the representative inputs within a numerical tolerance.
- **Consumes** an optimised artefact — a TensorRT plan, an AOTInductor `.so`, an INT8-quantised ONNX graph — plus a measured performance report plus correctness-verification results.
- **Is responsible for** validating the correctness on the production-like evaluation set (small numerical differences accepted; large ones block promotion).

Kernel-level work is **high-leverage** but **slow** — a 2× ranker-forward speedup from a fused kernel takes weeks to months of engineer time. The handoff contract makes the investment explicit; "we need a 20 % speedup here" becomes a project with its own release plan.

### What breaks without this contract

- "Our kernels are custom" without a reference implementation is a maintenance liability — no one else can validate or rebuild the kernel if the owner leaves.
- A ranker change invalidates a kernel optimisation that was tuned to the specific graph shape. Without the contract, the performance team discovers it by an incident.
- Performance work done on an unrepresentative input batch wins micro-benchmarks and loses production P99.

### Chapter cross-references

- Chapter 02's TorchRec embedding-gather is the shape of a kernel the performance peer owns.
- Chapter 04's TensorRT / AOTInductor is the compilation output layer; the peer owns the compiler-side optimisations.
- Chapter 07's MLPerf references are the public artefact of the peer's work.

## Boundary 2 — to `ai-infra-mlops-learning`

### What they own

- The generic CI/CD surface for ML artefacts — the pipeline that takes a Git commit through tests, builds, image push, and deploy.
- The generic model-registry tooling — MLflow / W&B operational ownership, authn, authz, storage lifecycle.
- The generic feature-store serving layer's platform side — the tier below the recsys-specific semantics (mod-103 chapter 05).
- The generic experimentation infra — Kubeflow, Argo Workflows, Airflow, Dagster, Prefect as platform offerings.
- Monitoring and observability stack — Prometheus / Grafana / Datadog / OpenTelemetry at the organisation level.
- The generic deployment orchestrator — Kubernetes operators, Helm charts, Argo CD, Flux.

### What this track owns

- The *recsys-specific* release pipeline semantics — shadow + canary + ramp + backfill-aware gates (chapter 06).
- The *recsys-specific* feature-store shape — mod-103 chapter 05 online store, feature versioning for backfill-safe deploys (chapter 05).
- The *recsys-specific* monitoring metrics — recall, candidate-distribution drift, embedding-rotation health, HPS cache hit rate.
- The *recsys-specific* release gates — the chapter-06 gate conditions, the backfill checks, the quality signal set.

### The handoff contract

A level-40 recsys engineer:

- **Consumes** the platform pipeline (CI/CD, registry, orchestrator, observability) as a dependency. Does not re-implement them.
- **Produces** the recsys-specific semantics layered on top: the release-stage definitions (candidate / shadow / canary / ramp / live), the gate conditions, the backfill-pin manifest schema.
- **Negotiates** platform-level features the recsys workload needs: artefact-sizes large enough for 1 TB embedding tables, deploy orchestrator support for the HPS tier, canary routing primitives that support user-stickiness.
- **Returns** generalisable patterns to the platform team when the recsys-specific tooling is reusable by other domains (fraud, search ranking, LLM post-training).

### What breaks without this contract

- Re-implementing a model registry inside the recsys team duplicates work and splits the org's ML-governance surface.
- Platform choices that assume "models are a few hundred MB" break when the recsys ranker is a 1 TB sparse table; without the contract the platform does not plan for the scale.
- Recsys-specific gate semantics (backfill-pinning) that are not in the platform layer leak into every recsys team's bespoke scripts, making them unmaintainable.

### Chapter cross-references

- Chapter 06's registry choice (MLflow / W&B) is the platform surface the peer provides.
- Chapter 05's feature-store-version pin lives in the platform's artefact metadata.
- Chapter 06's rollback drill is a joint operation with the peer — platform provides the orchestrator; recsys provides the test case.

## Boundary 3 — to `ai-infra-ml-platform-learning`

### What they own

- The *self-service* serving platform — multiple teams deploy models via a common Triton / TorchServe / TF-Serving fleet and a common registry and a common autoscaler.
- The multi-tenant resource governance — GPU quotas, scheduler policies, tenant isolation.
- The platform-level cost accounting — per-team GPU-hours, per-model inference cost.
- The platform's own SLO — "the platform must be up 99.95 %, queueing for a model deploy must be < 5 minutes, etc."
- The platform's upgrade cadence — rolling new Triton versions, new CUDA versions, new OS images without breaking tenants.

### What this track owns

- The recsys team's use of the platform — model configs, instance groups, batching windows, placement hints.
- The recsys-specific multi-model ensembles — the ranker + reranker + bandit co-deployment as a unit.
- The recsys-specific capacity plan — "we need N GPU-hours for the ranker at peak, M for shadow, K for continuous-training."
- The recsys team's compliance with platform policy — correct image labels, correct resource requests, correct observability-tag propagation.

### The handoff contract

A level-40 recsys engineer:

- **Consumes** the platform as a shared service — one Triton fleet, one Kubernetes cluster (or node pool), one registry, one autoscaler.
- **Produces** the recsys deployment specification — model configs, placement, scaling policies.
- **Negotiates** capacity, SLO, and feature requests — "we need multi-model ensembles with instance-group isolation across models" is a platform feature request, not a recsys-team project.
- **Returns** operational patterns to the platform — "our dynamic batching window at 5 ms works; we recommend it as a platform default for sub-50-ms surfaces."

### What breaks without this contract

- A bespoke recsys serving stack that is not on the platform means two codebases diverge; the platform's generic improvements (new Triton version, new autoscaler) are not inherited.
- Platform-level capacity planning without recsys input over-provisions or under-provisions; the GPU fleet sizing is an organisational decision, not a per-team one.
- Multi-tenant GPU scheduling that does not know about the recsys ranker's dynamic batching will not give the ranker the latency budget it was promised.

### Chapter cross-references

- Chapter 04's Triton is the platform surface; the recsys engineer writes the model configs that live inside it.
- Chapter 02's HPS runs on platform-owned infrastructure; the peer owns the fleet health, recsys owns the per-table placement.
- Chapter 06's registry is a platform offering; recsys owns the per-model promotion policy.

## The three contracts side-by-side

| Contract dimension | `ai-infra-performance` | `ai-infra-mlops` | `ai-infra-ml-platform` |
|---|---|---|---|
| Their scope | Kernels, compilation, hardware primitives | Generic CI/CD, registry, orchestrator, observability | Self-service serving platform, multi-tenant resource governance |
| This track's scope | Model choice, latency budget, correctness | Recsys release semantics, backfill-pinning, gate definitions | Recsys deployment specs, capacity plans, multi-model ensembles |
| What recsys produces | Reference impl, target SLO, correctness oracles | Recsys-specific release-stage definitions | Model configs, placement hints, capacity requests |
| What recsys consumes | Optimised artefact + perf report + correctness report | Platform pipeline + registry + orchestrator | Serving platform + registry + autoscaler |
| Failure if skipped | Custom kernels no one can maintain | Duplicate registry / pipeline infra | Bespoke serving divergent from org's generic improvements |

## Where the staff-level program (mod-113) lands

The staff-level work (mod-113) composes these contracts across teams:

- Negotiating multi-team compute budgets with the platform peer.
- Prioritising multi-team kernel work with the performance peer.
- Designing the organisation's model-governance policy with the MLOps peer.

mod-113 is this module's upstream at the program level. This module is where you *author* each contract for your surface; mod-113 is where you compose the contracts across a program.

## What to NOT do

- **Do not re-implement a peer's surface because it is "almost right."** The marginal cost of doing so is the ongoing cost of two codebases; negotiate the gap with the peer instead.
- **Do not hand off without the artefacts the contract specifies.** A performance peer with a model but no correctness oracle produces fast but wrong kernels; an MLOps peer with no release-stage definitions produces a generic pipeline that fails recsys-specific gates silently.
- **Do not let a peer-boundary disagreement escalate without a written statement of the disagreement.** Most peer-boundary conflicts are resolved by making the trade explicit: "we optimise for latency because of our 15-ms budget; we understand that costs throughput; here is how we trade."
- **Do not treat peers as vendors.** Peers are collaborators with their own SLOs, roadmaps, and authority. The contract runs both directions.

## Summary

- **`ai-infra-performance-learning`** (peer, level 30) owns kernels, compilation, hardware primitives. This track produces the model + target SLO + correctness oracle; consumes the optimised artefact.
- **`ai-infra-mlops-learning`** (peer, level 25) owns CI/CD, registry, orchestrator, observability. This track produces the recsys-specific release semantics and backfill-pinning; consumes the platform pipeline.
- **`ai-infra-ml-platform-learning`** (peer, level 30) owns the self-service serving platform and multi-tenant resource governance. This track produces the recsys deployment specs and capacity plans; consumes the serving platform.
- Each contract is specific enough that a level-40 engineer can write it on a page; each contract has a defined failure mode when skipped.
- mod-113 (staff-scope program leadership) composes these contracts across teams.

With this chapter, mod-111 closes. The exercises operationalise the chapters' decisions — authoring a budget, sharding embedding tables, running an ANN serving tier, exporting to Triton, and designing the backfill-safe deploy recipe.
