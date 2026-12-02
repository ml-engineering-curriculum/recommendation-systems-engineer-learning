# exercise-03: ILOVETOCONBANDITS and the Decision Service Architecture

**Estimated effort:** 3 hours

## Objective

Build the five-component **Multiworld Testing Decision Service** architecture from chapter 05 — explore-and-serve, join log, online learner, counterfactual OPE, policy store + deployment — with VW's `--cover N` flag (the ILOVETOCONBANDITS approximation) as the exploration policy. The output is a working mini Decision Service that can simultaneously serve one production policy and offline-evaluate several candidate policies against the same join log.

The exercise's load-bearing deliverable is the architecture itself. The VW algorithmic layer is reused from exercise 02; what is new is the **shape** of the system — five decoupled components with well-defined contracts between them — and the operational knobs (policy versioning, canary rollout, propensity-vector fidelity) that make it work.

## Prerequisites

- Chapters 04 and 05 of this module.
- Exercise 02 (the VW CB primitives + the IPS / SNIPS replay machinery; you will reuse most of it).
- Python 3.10+, `vowpalwabbit >= 9.9.0`, `pandas`, `numpy`, basic async / threading comfort (`asyncio` or `concurrent.futures`).

## Problem statement

Implement a mini Decision Service skeleton that serves a simulated recsys workload, logs propensity-structured observations, periodically retrains the serving policy from the log via VW `--cover`, exposes an OPE-API endpoint that offline-evaluates arbitrary candidate policies against the log, and supports a canary-deployment flow. Then run a scenario where three candidate policies are evaluated in parallel on the same log and promote the winning one through the canary flow.

## Requirements

### Part A — the five components

Build five Python modules, each exposing a small, well-defined interface. All five share a session directory that holds the log, the policy artefacts, and the OPE reports.

1. **`explore_serve.py`** — serves an action distribution given a context. Interface:
   ```
   serve(request) -> (chosen_action, propensity_vector, policy_version)
   ```
   Must consult the current policy from the policy store, sample an action per the policy's distribution, and write a decision row to the join log inline (propensity recorded at decision time).

2. **`join_log.py`** — the decision + reward join. Interface:
   ```
   write_decision(decision_row)
   write_reward(request_id, reward)
   read_window(start, end) -> DataFrame
   ```
   Decisions are rows `(request_id, ts, context, action_set, chosen_action, propensity_vec, policy_version)`; rewards are joined by `request_id` within a configurable window (default: next 60 simulated seconds). After the window closes, rows are frozen (`r = 0` if no reward).

3. **`online_learner.py`** — retrains the serving policy from the join log. Interface:
   ```
   train(window) -> policy_artefact
   ```
   Uses VW `--cb_explore_adf --cover 5 --cb_type mtr -q sa` as the default; `--cover 5` is the ILOVETOCONBANDITS approximation per chapter 05.

4. **`ope.py`** — counterfactual evaluation of a candidate policy. Interface:
   ```
   evaluate(candidate, window) -> OPEReport
   ```
   Reuses `replay.py` from exercise 02. The `OPEReport` dataclass includes `V̂_IPS`, `V̂_SNIPS`, `V̂_DR` (if a reward model is available), 95 % CI, ESS/N, and a pass/fail against surface-configurable thresholds (mod-107 ch. 10 launch gate style).

5. **`policy_store.py`** — versioned policy artefacts. Interface:
   ```
   register(artefact) -> version_id
   get(version_id) -> artefact
   current() -> artefact
   promote(version_id, mode=canary|full)
   ```
   Canary mode routes a configurable traffic slice (default 5 %) to the new policy; full mode promotes 100 %.

### Part B — the serving loop

Build `service.py` that wires the five components. The loop:

1. Takes a request (user context + candidate action set).
2. Calls `explore_serve.serve(request)`.
3. Returns the chosen action to the simulator.
4. Simulator produces a reward asynchronously; `join_log.write_reward` is called.
5. On a cadence (every 5 000 rounds), a background task:
   - Reads the last 10 000 joined rows.
   - Trains a new policy via `online_learner.train`.
   - Registers it in the policy store.
   - Automatically evaluates it via `ope.evaluate` against the production baseline.
   - Promotes to canary if OPE passes; otherwise logs the rejection and keeps production.

The loop should run comfortably at > 100 simulated requests / sec on a single machine; this is not a benchmarking exercise but you should not deadlock.

### Part C — the scenario

Simulate a 100 000-round workload with the `NewsSim` from exercise 02 (`|I| = 1000, K = 20, T = 100 000`). Three candidate policies submitted sequentially for evaluation:

1. **`π_good`** — a candidate trained on half the log with features deliberately engineered to be slightly better than production.
2. **`π_bad`** — a candidate trained only on data from rounds `< 10 000` (stale); should fail the OPE pass.
3. **`π_adversarial`** — a candidate that picks items arbitrarily (deterministic argmax of a random linear model); ESS / N will be below 0.1 and the OPE pipeline should refuse to produce a trustworthy estimate.

For each candidate: submit it via your service's OPE endpoint; observe the OPE report; in the case of `π_good`, run the canary promotion flow and observe the policy version switch in subsequent log rows.

### Part D — multiworld testing

Demonstrate the architecture's "multiworld testing" value: during a single 20 000-round window, simultaneously OPE-evaluate all three candidates from Part C. Your service should produce three OPE reports from the same log data; no additional traffic is needed. This is the operational property the paper's naming calls out.

### Part E — deliverables

Place all files under `lessons/mod-108-bandits-rl-and-exploration/exercises/exercise-03/your-work/`:

1. `explore_serve.py`, `join_log.py`, `online_learner.py`, `ope.py`, `policy_store.py` — the five components.
2. `service.py` — the wiring + background learning loop.
3. `simulator_driver.py` — drives the `NewsSim` against the service, collecting metrics.
4. `scenario.py` — runs the Part C scenario end-to-end.
5. `architecture.md` — one page describing your implementation of the five components, the contracts between them, and the design decisions you made (threading model, log format, cadence).
6. `results.md` — the three OPE reports, the canary-promotion trace for `π_good`, 4 – 8 sentences on what you observed.

## Starter guidance

- **Keep the threading simple.** `asyncio` is overkill for this scale; a single serve thread + a single learning thread + a shared log file with Pandas reads is enough. Thread-safety on the log is at the level of "take a lock while writing a row".
- **Policy artefacts are opaque.** The policy store doesn't need to understand VW's model format; it stores `(version_id, bytes, metadata)` tuples and `online_learner` + `explore_serve` are the only things that deserialise.
- **Version everything.** Every log row stamps `policy_version`; every OPE report stamps `(candidate_version, log_window_start, log_window_end)`; every promotion is a row in the policy store. Without versioning you cannot reproduce anything.
- **Canary routing can be a hash-mod of `request_id`.** Deterministic, simple, replayable; no need for a proper feature flag service.
- **The `π_adversarial` ESS test is the point.** If your OPE pipeline returns a cheerful "V̂_IPS = +5 %" for a candidate with ESS/N = 0.03, your gate is broken — the chapter-09 guard should kick in and refuse the report. Code the guard explicitly.

## Acceptance criteria

- All six deliverable files present.
- The service runs for 100 000 simulated rounds without crashing, with average serving latency under 10 ms per request (easy on this scale; the point is to measure it).
- The Part D multiworld-testing scenario produces three OPE reports from a single log window with no re-ingestion of traffic.
- `π_good` passes the OPE gate and is promoted to canary; `π_bad` fails because its stale training data produces a lower V̂_SNIPS than production; `π_adversarial` is refused with an ESS / N threshold violation (not a point-estimate violation).
- After `π_good`'s canary promotion, a sanity check on subsequent log rows shows `policy_version` divided between production and canary at approximately the configured split rate.
- `architecture.md` names the five components, the contracts, and the design decision made at each component (threading, persistence, failure handling).

## Stretch goals

- Add a **shadow-mode** promotion pathway — a new policy's predictions are logged alongside the production policy's but never returned to the simulator. Useful for latency / compute profiling before any user impact.
- Implement a **feature store integration**: context features computed from a separate "feature server" with a deliberately different schema than the simulator's raw features. This is where mod-103 chapter 07's training-serving skew surfaces; measure the drift and fix it.
- Add a **Guard-4 (adversarial exploitation) check** from chapter 09: flag items whose ratio of exploration-driven impressions to argmax impressions is anomalously high, and whose downstream reward is anomalously well-correlated with low propensities. Run a synthetic attack where a single item is seeded under the exploration slot and verify the guard fires.
- Build a **policy-rollback** path: a running policy exhibits a sudden regression in observed CTR; the service automatically rolls back to the previous version. Test this by introducing a deliberate bug in a trained policy and verifying rollback happens before 10 000 affected impressions.
- Implement the `--cover` variant with hand-written inner-loop over `N = 5` policies — see how close to VW's performance you can get in Python without the VW primitives.
