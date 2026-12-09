# Project history moved out of CLAUDE.md

Moved verbatim from the root CLAUDE.md on 2026-12-08 to keep that file short. Historical;
the root file's RESUME HERE block wins where they disagree.

## Research plan status (paper track)

`PROJECT_NEXT_STEPS.md` is the source of truth for the phased research plan (Phase 0 infra
stabilization → Phase 1 cheap validation → Phase 2 full-scale validation → Phase 3 baselines →
Phase 4 clustering/related-work). `fidings/` holds dated investigation write-ups (what was
tested, what broke, what's still open) — read the latest one there before trusting any past run's
numbers at face value. As of 2026-08-02, audited against the actual code (not just the plan doc,
which had gone stale):

- **Phase 0 infra items are already implemented**, contrary to the plan doc's "in progress"
  status: target network + Double DQN (`agents/dqn.py::DQNAgent.optimize`), persistent
  optimizer/replay-buffer/agent across rounds (one `DQNAgent` per worker process, created once
  before the round loop — `federated/parallel_server.py`), no remaining per-city LR override
  (`--lr` controls every city uniformly, confirmed no `environments/*/config.yaml` sets `lr:`),
  reward clipping (`reward_clip=10.0`) + Huber loss for outlier robustness, gradient-norm
  clipping, process-based (not thread-based) `--parallel` parallelism, incremental
  checkpointing every round. Update the plan doc's Phase 0 status if you re-run this audit and
  it still holds.
- **Phase 0's decision gate is NOT cleanly passed**, despite the code being done: two full
  20-round runs with identical code/config/`--seed 42` produced completely different outcomes
  (one learned cleanly, one stayed flat the whole run) — see `fidings/divergence_investigation.md`
  §3. This run-to-run non-determinism (suspect: SUMO/TraCI or multiprocessing-worker scheduling
  not fully pinned by the Python-level seed) is the actual current blocker on the plan's critical
  path, not any of the originally-diagnosed infra bugs.
- **Phase 4's clustering strategy is already implemented and wired up correctly**
  (`ClusteredFedAvgStrategy` in `federated/aggregation_strategies.py`), including the per-cluster
  broadcast-routing the plan doc calls out as easy to get wrong — confirmed both
  `federated/server.py` and `federated/parallel_server.py` route each client its own cluster's
  aggregated state, not a naive single global broadcast. Only the *trustworthy comparison run*
  (multi-seed, full roster) is still outstanding, same as the plan doc says.
- **`federated/strategies.py::fed_prox` (a dead stub that delegated straight to plain `fed_avg`,
  never wired into the strategy registry) was deleted 2026-08-13** during a code-quality pass —
  confirmed zero references anywhere outside itself first. Don't confuse this with the *actually
  implemented and tested* FedProx proximal term, `DQNAgent.mu` — see next bullet — which is real
  and unaffected by this deletion.

### What was established 2026-09-09 → 09-16 (PRE-FIX numbers, historical — see §115 block above)

| § | finding | rigor |
|---|---|---|
| 100 | phase-relational CONFIRMED on the fully RESCO-exact roster | 6 seeds, \|diff\|/SE 23.6/30.9/53.8, 6/6 |
| 100b | in-distribution it does NOT beat `max_pressure`: ties Cologne, loses Ingolstadt. Raw Cologne mean was a **survivorship artifact** | 6 seeds |
| 101 | **prior-art review: the architecture family, zero-shot claim, federated setting and curriculum are ALL already published.** What survives is the *automatic configuration* property | no compute |
| 101b | **4th RESCO mismatch: our `ingolstadt7` is missing a green phase** RESCO's net has, at 1 of 7 intersections | measured |
| 102 | **PCFT does not help on the fixed readout — it hurts.** Plain FedAvg beats both PCFT arms 6/6. Curriculum itself a null | 6 seeds, 3.27/3.34 |
| 103 | **budget objection DEAD** (indexed still 4 orders behind at 20 rounds, 5.57/13.32, 6/6). **FRAP works** (independent confirmation of §98). **Phase beats FRAP on best-round** (4.06, 6/6) *while FRAP held the oracle config* | 6 seeds |
| 103b | RESCO validation in literature metrics, three readouts, done correctly | 6 seeds |
| 104 | training-topology diversity: **no measurable effect, but the test is SATURATED** — do not cite as a clean null | 3 seeds |
| 105 | **fine-tuning REVERSES on the phase-relational head** — 0/6 runs beat their own zero-shot (5.40/8.89). The corpus's LARGEST prior effect (72.78 on indexed) | 3 seeds, screen |
| 106 | ensemble **SPLITS**: majority vote ties its best member and beats the member mean (2.20 SE); SWA weight-average **collapses** to -3.87 | 1 group of 6, screen |
| 107 | **pre-submission audit: a FABRICATED citation, rule 1 broken in the abstract, and the concurrent work above.** Numbers themselves verified sound | re-derived from raw |
| 105b | **fine-tune reversal CONFIRMED at 6 seeds**: 1 round -0.123→-0.250 (4.44, 0/6); 2 rounds →-0.205 (3.75, 1/6, +0.02). The one improver is the WORST zero-shot seed; r(zero-shot, change) = -0.91 in the 2-round arm — deficit recovery visible inside one experiment | **6 seeds** |
| 109 | **beats `max_pressure` on WAITING at 3 s benchmark timing, 6/6 seeds (§109b: TIED on delay, 41.4 vs 40.2 s)** (98.9% vs 99.2%; wait 0.26 s vs 2.83 s). References on the 3 s holdout: mp -0.380, ft -2.730. Previously UNMEASURED at this timing. Indexed completes only 16-20% (gridlock) | **6 seeds** |
| 112b | **unseen RESCO networks, zero-shot**: phase-relational ~98% completion on cologne1/cologne8 vs indexed ~62%; ties `max_pressure` delay on cologne8 (waiting lower 6/6); ingolstadt21 (21 signals) is the limit, 77.6% vs mp 89.0% | **6 seeds** |
| 113c | **one-episode fine-tune on those networks: nothing significant**; helps ingolstadt21 (delay 5/6), neutral cologne8, hurts cologne1 (one collapsed seed) — same deficit-recovery ordering as §105b | 6 seeds, screen |
| 113e | **fine-tune dose on ingolstadt21 (1/3/10 episodes): no dose-response** — gain saturates after 1 episode (~+5 pts completion); doses indistinguishable (≤1.05 SE); all stay below mp/fixed time on completion | 6 seeds |
| 108 | **training-topology diversity does NOT help — CONFIRMED (§108b).** §104's saturation fixed on the congestion holdout; 0.58/0.20/1.60, div nominally *worse* on all three, ≤2/6 seeds favour it; detectable effect 0.049 vs a 1.082 range. "Hurts" is NOT claimable (crosses 2 only if base's worst seed is dropped) | **6 seeds** |


## Strategic context (2026-08-27/29) — preserved because `fidings/` does NOT cover it

The historical RESUME HERE blocks through 2026-09-07 were removed from this file on
2026-09-26; their §-numbered experimental detail lives in
`fidings/divergence_investigation.md` (§1–§108), which is the source of truth. The one
thing that was *not* mirrored there is reproduced verbatim below — it is the
publishability / don't-start-over discussion, and a check against `fidings/` confirmed
the "start over" verdict and its reasoning appear nowhere else.

**STRATEGIC CONTEXT from the 2026-08-27/29 session (paper-worthiness discussion + the
clustered-federation decision rule) — read this first, it's not captured anywhere else and won't
survive if only the experimental sections below are read.**

The user asked directly whether this project is worth publishing and whether it's worth continuing
vs. starting over in a fresh repo. Answers given, for continuity if this thread is lost:
- **Publishability verdict:** not yet paper-ready as of §57 (no resolved mechanism, no
  reconciliation with RESCO's own numbers), but §58-§61's separation of training-budget vs.
  cross-topology-generalization effects meaningfully improved the story. The realistic framing for
  a paper is **not** "federated DQN traffic control fails" (disproven by §59) — it's "in-distribution
  this approach is competitive with published numbers once budget/protocol confounds are controlled
  for; cross-topology generalization has a real, characterized, partially budget-resistant gap;
  here is a rigorous mechanism investigation (confident lock-in, §32-34/§51-57) of the instability
  underneath it." That is judged a legitimate, citable contribution (methodology bug-finding +
  mechanism + budget/generalization separation) even if the reward number never goes positive — same
  category as RESCO's own paper, whose headline finding is also "published methods underperform
  simple baselines in realistic scenarios."
- **"Is it worth continuing, or is everything garbage, start over in a new repo?" — explicit verdict:
  not garbage, do not start over.** Reasoning on record: the infrastructure is audited-correct
  (Phase 0), §59 proves the pipeline works in-distribution (matches RESCO's own published numbers),
  and every hard-won bug fix (holdout fallback, `fixed_time`, Adam/weight-decay on masked heads,
  `run_dir` collision, `--resume` LR-reset) would need to be rediscovered from scratch elsewhere,
  while the actual unresolved problem (cross-topology generalization) is a research problem that
  would follow to any new repo doing similar RL, not a defect specific to this code.
- **Agreed plan: one more bounded, targeted experiment (clustered federation) with an explicit
  stopping rule, not open-ended fishing.** `ClusteredFedAvgStrategy` already exists in this
  codebase and directly targets the actual named problem (extreme topology heterogeneity forced
  into one shared policy) — cheapest remaining lever. **Turned out NOT to be "no new code needed"
  after all — see §65: a real bug (`ClusteredFedAvgStrategy` never actually clustered by genuine
  per-city differences, silently degenerated to an arbitrary alphabetical split) was found and
  fixed before launching, or this whole experiment would have tested the wrong thing.** **Decision
  rule, agreed with the user: if this does not show a real improvement (this project's own
  |diff|/SE ≥ 2 bar, once done at proper multi-seed rigor) over plain FedAvg on the true holdout,
  that is the signal to stop chasing reward-improving interventions and pivot fully to writing up
  the characterized-gap paper described above — not a reason to try yet another lever
  indefinitely.**
- **Why `environments_c1_4` (2-city) can't test this and `environments_c1_4_6` (3-city) is used
  instead:** `ClusteredFedAvgStrategy` clusters cities by `action_dim` via `federated/clustering.py
  ::cluster_cities` (deterministic sorted bucketing). Verified directly: with exactly 2 cities and
  `n_clusters=2`, clustering always degenerates to one city per cluster — identical to
  `--no_federation`, already tested (§49/§50/§64) with a null result. With 3 cities
  (`environments_c1_4_6` = arterial4x4/`city_1`, cologne3/`city_4`, ingolstadt7/`city_6`,
  action_dims 5/4/3 respectively), `n_clusters=2` produces a genuine, non-trivial split
  (`city_4`+`city_6` cluster together, `city_1` alone — verified by calling `cluster_cities`
  directly) — this is the roster being used for the pilot below.
- **Prior data point, not yet at proper rigor:** `clustered_fedavg` was tested once before, on the
  7-city roster at the original 20-round budget (5 seeds): mean -6494.5, the *best* mean of every
  aggregation strategy tested there, but |diff|/SE=0.85 vs. plain `fedavg` — not significant. A
  lead, never followed up on with more budget or a different roster until now.
- **Host-sleep note (already established elsewhere in this file, repeated here since the user
  raised it directly this session):** if the machine sleeps mid-run, the training job freezes but
  does not die — it resumes cleanly once the machine wakes (confirmed multiple times: §30, §42,
  and implicitly by this session's own multi-hour unattended batches). This document (this file +
  `fidings/divergence_investigation.md`) is the durable record if the session itself doesn't
  survive; the training compute itself is not at risk from sleep either way.

---

*Removed 2026-09-26: three `SUPERSEDED (kept for detail)` blocks, 57,569 chars. Recover
them from git history (`git show HEAD:CLAUDE.md`) or read `fidings/divergence_investigation.md`.*
