# Federated Training Divergence — Investigation Findings

Log of what we tested, what broke, what we fixed, and what's still open. Numbers below are
pulled directly from `results/**/federated_history.json` and `training.log` for the runs named —
re-derivable from those files if anything here looks off.

## TL;DR

- A real divergence bug existed (unnormalized occupancy feature, plain Adam decaying masked-out
  Q-head rows, a masked-aggregation fallback that used the wrong reference weights). Fixed in
  `dfadab5` ("Fix training divergence sources...").
- Post-fix, **one** 20-round run improved substantially (waiting time 1632s → 609s). **Another**
  20-round run with the *exact same code, config, and seed* stayed flat/bad the whole time. Root
  cause found and fixed 2026-08-04 — see [§5](#5-root-cause-of-the-run-to-run-non-determinism-parallel-workers-were-never-seeded).
- **`--disable_head_fix` has never worked under `--parallel`** (the path every real training run
  uses) until fixed 2026-08-05 — see
  [§10](#10-9s-own-follow-up-found-a-real-bug---disable_head_fix-never-worked-under---parallel).
  Every past "fix off" ablation (§1, §8) actually ran with masked-head aggregation still on;
  their conclusions about the fix aren't evidence about the fix. Rerun correctly in §11 (3 seeds,
  looked like a clean win) then §12 (5 seeds, 2 more break that story) — **net result: ambiguous,
  not a clean win.** Masked-head aggregation is confirmed (via direct weight-delta measurement) to
  let untouched-by-some-clients rows move ~2.2-2.3x faster than naive averaging, which raises
  variance in both directions — usually a much better achievable peak, but seed4 is an outright
  failure that naive averaging never produces. Mean reward: not statistically distinguishable
  between conditions (5 seeds).
- **Seed4's failure minimally reproduced — see [§13](#13-minimal-reproduction-of-seed4s-failure-2-cities-is-already-enough).**
  `city_1` alone (same seed): stable, near-optimal. `city_1`+`city_4` (2 cities, the minimum
  possible federation): severe instability immediately, worse than the original 3-city case.
  Confirms the failure is federation/client-drift itself, not `city_1`'s own training or a
  specific 3-city combination — direct experimental support for the FedProx diagnosis already on
  the `new_ideeas` list, now the top-priority item there.
- **Phase 1 masked-head ablation redone on the validated `dueling+n_step` config, three roster
  sizes, 2026-08-11/12 — see
  [§20](#20-phase-1-masked-head-ablation-redone-on-duelingn_step-three-roster-sizes-the-fixs-benefit-shrinks-as-the-roster-grows).**
  First-ever clean, statistically unambiguous mean-reward win for the fix, on 2-city (5 seeds,
  |diff|/SE=3.42). 3-city reproduces the older "peak wins, mean ambiguous" pattern. 7-city (only
  2 seeds so far) looks unclear-to-negative — needs more seeds before trusting. The fix's benefit
  appears to shrink as roster size grows; a real, reportable pattern either way it resolves.
- **FedProx tested, 2026-08-06 — negative result, see [§14](#14-fedprox-swept-across-mu-and-a-3rd-city-no-stabilizing-effect).**
  Swept `mu` in {0, 0.01, 0.03, 0.1} on the `city_1`+`city_4` repro, plus `mu=0.01` on the 3-city
  roster, all seed 4. No mu tested reduces the oscillation; `mu=0.1` is measurably worse on every
  metric (mean/best/worst); `mu=0.01` on 3 cities reproduces the undamped failure almost exactly.
  FedProx is not the fix for this instability. Dueling network head (next item on `new_ideeas`) is
  now the priority follow-up.
- Across every post-fix run, `city_1` (the single-intersection city) has the worst, most
  persistent local loss growth of any city in the roster. Swapped it to a bigger, structurally
  distinct topology (`RESCO/arterial4x4`) this session. Validated with a real 10-round training
  run 2026-08-04 (`no_federation_vs_federated_comparison.md`) — city_1's new map is not a
  training-time outlier.

## Timeline

| date | commit / event | what happened |
|---|---|---|
| 2026-06-17 → 07-26 | `589275f` … `9ab1329` | Initial working pipeline, Phase 0 sweep completed |
| 2026-07-30 | `3a269ce` "strange divergence, trying with local episodes=4" | Divergence first noticed and named |
| 2026-07-30/31 | Phase 1 ablation (`fedavg_with_fix_seed1` / `fedavg_without_fix_seed1`) | Masked-head-aggregation ablation, seed 1 only |
| 2026-08-01 14:12 | `dfadab5` "Fix training divergence sources, add perf wins, remove dead code" | Root-cause fixes (see below) |
| 2026-08-01 18:37 | `ed2ae4d` merge PR #2 | Fix merged into `next_phases` |
| 2026-08-01 18:43 | `run_2026_08_01-18_43_01` | Post-fix 20-round run — **did not improve** |
| 2026-08-02 02:38 | `run_2026_08_02-02_38_41` | Post-fix 20-round run, same config/seed — **improved substantially** |
| 2026-08-02 (this session) | city_1 topology swap | Config change only, not yet trained |

## 1. Masked-head aggregation ablation (Phase 1, seed 1)

`masked_head_weighted_average` only averages the Q-head rows a city actually touched that round,
instead of blending in untouched rows from other cities' locally-drifted copies.
`fedavg_without_fix_seed1` ran with `--disable_head_fix` (plain full-head averaging) as the
ablation control. 7-city roster, 10 rounds, `local_episodes=2`, `lr=3e-4`.

| run | reward (round 1 → 10, best) | waiting_time (round 1 → 10, best) |
|---|---|---|
| `fedavg_with_fix_seed1` (masked-head ON) | -10247 → -9782 (best -3457) | 1967s → 1660s (best 947s) |
| `fedavg_without_fix_seed1` (masked-head OFF) | -9759 → **-7371** (best -6992) | 1913s → **1517s** (best 1475s) |

**Honest caveat:** on this single seed, masked-head aggregation did *not* come out ahead — the
ablation (`without_fix`) actually finished with better reward and waiting time. The ablation
script (`analyse/run_phase1_ablation.sh`) is written for 5 seeds per variant; only seed 1
completed for both. One seed is not enough to conclude masked-head aggregation hurts — it's
equally likely this seed is noise — but it means **the masked-head aggregation win is not yet
demonstrated**, only implemented and reasoned about from first principles. Seeds 2-5 need to run
before trusting either direction.

Rule-based reference points from the same holdout city:
- `baseline_fixed_time` (always phase 0): reward -9996, waiting_time 1900s
- `baseline_max_pressure`: reward -0.34, waiting_time 2.9s — **implausible relative to every
  other number in this doc**, almost certainly an artifact of the baseline-controller eval path
  (e.g. degenerate/near-empty scenario or a units mismatch), not a real max-pressure result.
  Flagging rather than trusting it; needs its own investigation before citing.

## 2. Divergence fix (`dfadab5`, 2026-08-01)

Three real bugs found tracing the pipeline end to end:

1. **Unnormalized occupancy feature.** `LaneEncoder.FEATURES` fed raw `traci` occupancy (0-100)
   into the network unscaled, next to every other feature normalized to ~0-1 — a ~100x scale
   outlier on one input dimension, silently regressed relative to `environments/cologne.py`
   which already divided by 100.
2. **Plain Adam + weight_decay on masked-out Q-head rows.** Adam folds `weight_decay` into the
   gradient *before* the moment estimates. A Q-head row for an action a low-action-count city
   never takes gets ~zero true gradient every step, so Adam's running estimates lock onto the
   `weight_decay*param` term as a near-constant signal — the effective update collapses to
   `-lr*sign(param)`, decaying that weight at a rate set by the *learning rate*, not the tiny
   `weight_decay` coefficient. Hundreds of optimizer steps per local round erased untouched
   action rows. Fixed by switching to `AdamW` (decoupled decay).
3. **Wrong fallback reference in masked-head aggregation.** When no client touched a given
   action row, the fallback used `state_dicts[0]` (an arbitrary client's locally-drifted copy)
   instead of the actual previous global weights the docstring claimed. Threaded
   `previous_global_state` through `aggregate_round` / `masked_head_weighted_average` and both
   callers (`federated/server.py`, `federated/parallel_server.py`) so untouched rows genuinely
   stay frozen instead of drifting toward whichever client happened to be first in the list.

Plus perf wins (per-tick lane-extraction cache, conditional reset sleep only on the socket/traci
path) and dead-code removal (`environments/cologne.py`, `environments/federated_preprocessing.py`
— both unimportable/unreferenced).

## 3. Post-fix verification: two runs, same everything, different outcomes

Both runs: `next_phases` @ `ed2ae4d` (post-merge), `base_dir=environments`, `aggregation_strategy=fedavg`,
`disable_head_fix=False`, `lr=3e-4`, `lr_decay=0.97`, `min_lr=1e-5`, `local_episodes=2`,
`parallel=True`, `eval_episodes=3`, `rounds=20`, **`seed=42`** — confirmed identical from each
run's logged argparse `Namespace`.

| | `run_2026_08_01-18_43_01` | `run_2026_08_02-02_38_41` |
|---|---|---|
| reward round 1 | -9082 | -9277 |
| reward round 20 | -8106 | **-2776** |
| reward trend | flat/noisy the whole run (-8100 to -10600) | net improvement, ends near best |
| waiting_time round 1 | 1781s | 1632s |
| waiting_time round 20 | 1618s | **609s (best of the run)** |
| waiting_time trend | stays 1500-1900s throughout, never breaks out | drops steadily, best value at the very end |

**The 18:43 run never learns; the 02:38 run learns cleanly** — with nothing different in code,
config, or seed between them. See [Open questions](#open-questions--next-steps).

### Per-city loss shape (from the improved run, `run_2026_08_02-02_38_41`)

Every city's local loss rises through the early/mid rounds, peaks around round 9-11, then
declines or plateaus — the signature of epsilon/LR decay settling out noisy early training,
*not* runaway divergence:

| city | round 1 | peak (round) | round 20 |
|---|---|---|---|
| city_1 (single-intersection) | 0.95 | 3.75 (13) | 3.79 — plateaus high, never really comes down |
| city_2 (3x3grid) | 0.99 | 2.24 (11) | 1.77 |
| city_3 (4x4-Lucas) | 0.006 | 0.026 (13/20) | 0.018 — negligible throughout |
| city_4 (RESCO cologne3) | 0.78 | 1.14 (11) | 0.57 |
| city_6 (RESCO ingolstadt7) | 0.046 | 0.15 (10) | 0.077 |
| city_7 (RESCO grid4x4 dense) | 0.055 | 0.75 (11) | 0.54 |

city_1 stands out: highest absolute loss of any city by a wide margin, and the only one whose
loss doesn't meaningfully come back down by round 20 (it plateaus in a 3.6-3.9 band instead of
continuing to climb, so it's *capped*, but never recovers the way every other city does).

## 4. city_1 topology swap (this session)

**Hypothesis:** city_1 uses `2way-single-intersection` — 1 traffic light, 720 steps/round vs.
thousands for the grid/RESCO cities — so its local training does far fewer, higher-variance
gradient updates per round while getting aggregated with the same weight as 16-intersection
cities. Its outsized, non-recovering loss is consistent with this small-sample-size effect.

**Change made:** `environments/city_1/config.yaml` net/route swapped from
`2way-single-intersection` to `sumo_rl/nets/RESCO/arterial4x4` (16 traffic-light-controlled
intersections, ~2500-vehicle route file, 0-2992s departure window — fits the existing 3600s
`num_seconds` with no shifting needed).

**Why this net and not another:** surveyed every unused net bundled in the repo
(`2x2grid`, `4x4loop`, `Nguyen`, `OW`, `RESCO/{cologne1,cologne8,ingolstadt1,ingolstadt21,arterial4x4}`)
against the existing roster to avoid duplicating structure already covered:

| already in roster | structure |
|---|---|
| city_2 `3x3grid`, city_3 `4x4-Lucas`, city_5_holdout/city_7 `grid4x4` | regular grid |
| city_4 `cologne3`, city_6 `ingolstadt7` | real-world extract |

`arterial4x4` is a synthetic arterial-corridor layout (irregular node naming, not a rectangular
grid) — distinct from every net already in use, same "well-known RESCO benchmark" provenance as
the cities already in the roster, and the size class the swap was aimed at (16 intersections,
matching the "bigger than 2x2, 4x4-ish" ask).

**Caveat on roster balance:** city_1/city_3/city_5_holdout/city_7 are now all 16-intersection
cities (different topologies, same size). If size diversity matters as much as topology
diversity, `RESCO/cologne8` (8 TLS, real-world) or the Nguyen network (8 TLS, classic academic
test net) are the other unused, structurally-distinct options sitting in the repo.

**Status:** config changed, smoke-tested through `environments.federated_env.build_federated_env`
(the actual factory training uses) — 16 intersections detected, `own`/`neighbor`/`action_mask`
shapes match the shared contract (`own: (115,)`, `neighbors: (8,3)`, `action_mask: (5,)`),
non-zero rewards flowing by step 20. **No actual training run has used this config yet** — the
20-round run analyzed in §3 above started before this swap and used the old single-intersection
city_1 the whole time (confirmed: its action_counts never exceed 4 actions, the old city's phase
count, never arterial4x4's 5).

## 5. Root cause of the run-to-run non-determinism: parallel workers were never seeded

**Diagnosed and fixed 2026-08-04**, prompted by the same noise showing up again in a fresh 10-round
A/B comparison (`no_federation_vs_federated_comparison.md`) — B (federated) was much noisier
round-to-round than A (std 925 vs 370), and neither run showed a clean trend, so the open question
from §3/#1 above got picked back up.

**Root cause:** `ParallelFederatedServer` starts one worker per city via
`mp.get_context("spawn")` (`federated/parallel_server.py`). `spawn` launches a **brand-new Python
interpreter** per worker — unlike `fork`, it does not inherit the parent process's memory or RNG
state. `set_seed(args.seed)` (`experiments/federated_training.py:389`) runs exactly once, in the
main process, *before* the workers are spawned — so it never reaches them. Every worker's:

- epsilon-greedy exploration (`agents/dqn.py:228,232` — `random.random()`, `random.choice()`)
- replay-buffer minibatch sampling (`agents/dqn.py:42` — `random.sample()`)
- greedy-action tie-breaking (`agents/dqn.py:207` — `np.random.choice()`)
- training-side comm-dropout pattern (`CommDropoutWrapper` built in `_client_worker` with no
  `seed` key in `DEFAULT_COMM_DROPOUT`, so it defaulted to `seed=None` → OS entropy)

...was drawing from each worker's own **unseeded, OS-entropy-initialized** global `random`/
`numpy.random` state — different every process launch, regardless of `--seed`. This fully explains
§3: identical code/config/`--seed 42` can and did produce completely different training
trajectories, because the actual stochastic decisions during training were never under seed
control in the first place. (The sequential path, `federated/server.py`/`federated/client.py`,
runs in the *same* process as `set_seed()`, so it was never affected — this bug is specific to
`--parallel`, which is the path used for all real training runs per `CLAUDE.md`.) SUMO's own
traffic randomness was already correctly pinned via each city's `sumo_seed:` config key — not
part of the bug.

**Fix (`federated/parallel_server.py`, `experiments/federated_training.py`):** `_client_worker`
now seeds `random`, `numpy`, and `torch` explicitly at process start; `ParallelFederatedServer`
takes a `seed` param and derives a distinct-but-deterministic per-city seed (`seed + city_index`)
so cities don't all explore identically; the derived seed is also threaded into the training-side
`CommDropoutWrapper`. `args.seed` is now passed through from `federated_training.py`.

**Verified with a smoke test**, not just by inspection: built a temporary 2-city roster
(`city_4`/cologne3, `city_6`/ingolstadt7, `city_5_holdout`/grid4x4, `num_seconds` shortened to 300
for speed), ran the same `--seed 123`, `--rounds 2` config twice. Before this fix, two such runs
were guaranteed to differ (per the mechanism above). After the fix: **identical
`federated_history.json` eval metrics round-by-round, and byte-identical `global_round_002.pth`
checkpoints** (`torch.equal` true on every tensor) — full determinism confirmed under `--parallel`.

## 6. First real multi-seed run post-fix: loss is clean, holdout reward is noisy (confounded)

**2026-08-04, same session as §5.** Cheap validation of the seeding fix: 3 seeds (1, 2, 3), 20
rounds each, `--parallel`, plain `fedavg`, on a deliberately small 2-city roster
(`environments_multiseed/`: `city_4`/cologne3 [3 intersections] + `city_6`/ingolstadt7 [7
intersections]) — chosen as the two cheapest cities in the roster so 3 seeds x 20 rounds is
affordable. `city_5_holdout` (grid4x4, 16 intersections) picked up via the existing base_dir
fallback for eval, same as always. Full round-by-round numbers in
`results/run_2026_08_04-{14_15_27,14_57_31,15_22_52}/federated_history.json` (seeds 1/2/3
respectively).

**Holdout reward: still noisy, no clean trend in any of the 3 seeds** (round-20 reward: seed1
-644.9, seed2 -576.9, seed3 -2.3; std across rounds 277-518 depending on seed). At first glance
this looks like the same unresolved problem as §3 — but there's a real confound this time: the
model was trained *only* on two small cities (3 and 7 intersections) and evaluated on a
16-intersection holdout it never saw anything structurally similar to during training. That
mismatch alone is enough to produce erratic holdout behavior independent of whether local
training itself is stable. This setup wasn't built to isolate that — worth fixing before reading
too much into the holdout numbers here (see open question below).

**Per-city local training loss (the metric Phase 0's gate actually asks about, and not subject to
the holdout-mismatch confound): clean and consistent across all 3 seeds.**
- `city_4`: monotonic-ish downward trend in every seed — round 1 loss 0.60-0.84, round 20 loss
  0.42-0.46, roughly halving over the run, same shape in all three seeds.
- `city_6`: stays bounded and low throughout (0.03-0.07) in every seed, no blow-up, no runaway
  growth, mild wobble but no divergence.

No sign of the city_1-style "high loss, never recovers" pattern from §3 in either city, in any
seed. This is a meaningfully better result than anything pre-fix: three *different* seeds now
produce three *differently-detailed-but-qualitatively-matching* loss curves — exactly what
"reproducible but not identical" should look like, as opposed to §3's "identical seed, wildly
different outcome."

**Reading:** the core training-stability question Phase 0 asks (does local loss trend down /
stay bounded) looks genuinely healthy and reproducible now. The holdout-reward volatility is real
but likely dominated by the scale mismatch in this particular cheap setup, not by leftover
training instability — needs a same-scale-ish holdout (or accepting this roster can only speak to
loss, not holdout reward) before treating it as a second open problem.

## 7. Speed optimizations, then the real test: city_1 (the hardest case) revalidated post-fix

**2026-08-04, same session.** §6 deliberately tested the two *easiest* cities (city_4, city_6 —
neither had ever shown instability, even pre-fix). Before spending more compute redoing that with
`city_1` — the city with the worst, most persistent divergence in every prior run (§3) — added two
speed optimizations, both verified risk-free before trusting them on a real run:

- **Torch thread pinning** (`federated/parallel_server.py`): each city worker now runs with
  `torch.set_num_threads(1)`. Previously every worker defaulted to 6 intra-op threads; with 6-7
  cities training concurrently on a 12-core box that's up to 36-42 threads fighting over 12 cores.
  Each worker is already its own OS process — the thread pool was pure redundant oversubscription
  on top of that, not additional real parallelism.
- **Batched per-tick action selection** (`agents/dqn.py`): `train()`'s action-selection loop
  previously called the network once per intersection per tick (`agents/dqn.py`'s old
  `{ts_id: self.act(o, ...) for ts_id, o in obs_dict.items()}`) — 16 separate batch-1 forward
  passes per tick for a 16-intersection city. New `act_batch()`/`_greedy_action_batch()` batch the
  network forward pass across every intersection in one call (batch size = however many
  intersections that city has that tick, not a fixed constant), while preserving the *exact* same
  per-intersection RNG draw order/semantics (explore-vs-greedy still decided independently per
  intersection from the same two RNG streams) — verified genuinely **byte-identical** output
  (not just close) on a city_4+city_6, `--seed 777`, 2-round before/after comparison:
  `federated_history.json` eval metrics matched exactly and `global_round_002.pth` checkpoints
  were `torch.equal`-identical on every tensor. `optimize()`'s replay-buffer training step was
  already properly batched — this only affects action selection.

**The real test**: `city_1` (`arterial4x4`, 16 intersections) + `city_4` + `city_6`, 3 seeds
(1/2/3), 20 rounds, `--parallel`, plain `fedavg`. `city_1` being 16 intersections (same scale as
the holdout) also removes §6's scale-mismatch confound.

**`city_1`'s loss — the actual thing being re-tested — is now well-behaved in all 3 seeds:**

| seed | round 1 | round 20 | range across all 20 rounds |
|---|---|---|---|
| 1 | 0.49 | 0.33 | 0.24 – 0.63 |
| 2 | 0.42 | 0.17 | 0.16 – 0.42 (clean downward trend, more than halved) |
| 3 | 0.42 | 0.38 | 0.25 – 0.42 |

Compare to §3's pre-fix `city_1`: peaked at 3.75 (round 13) and *never recovered*, plateauing at
3.6-3.9 through round 20 — roughly **an order of magnitude worse** than anything seen here.
`city_4` and `city_6` again show the same healthy, consistent-shape-across-seeds pattern as §6
(`city_4`: 0.57-0.83 → 0.43-0.47, downward in all 3 seeds; `city_6`: bounded 0.04-0.10 throughout).
No sign of the old city_1-specific failure mode in any seed.

**Holdout reward/waiting time: still noisy overall, but with a striking new pattern — all three
seeds independently converge to near-optimal waiting times in the same round window, then regress
at round 20:**

| seed | round 15 | round 16 | round 17 | round 18 | round 19 | round 20 |
|---|---|---|---|---|---|---|
| 1 waiting(s) | 145.9 | 664.9 | 1284.8 | **9.2** | 474.6 | 829.8 |
| 2 waiting(s) | 1990.2 | 1466.7 | **10.2** | **3.8** | **10.7** | 223.2 |
| 3 waiting(s) | 1601.2 | **10.1** | **10.0** | 13.3 | 255.8 | 1499.0 |

Every seed hits single-to-low-double-digit waiting time (i.e. a genuinely near-optimal signal
control policy) somewhere in rounds 16-19, then every seed regresses at round 20. This is not
random noise — three independent seeds landing on the same round window for both the good phase
and the round-20 regression is a real, reproducible pattern, not coincidence. Not yet explained;
candidates: `explore_fraction=0.5` means epsilon hits its floor around round 10 of 20, so rounds
16-19 are pure exploitation of an already-good policy, and something about the last round
specifically (LR near its floor, one more aggregation round, a target-network sync) may be
knocking the policy off a sharp optimum. Needs its own look before trusting round-20 numbers as
"final performance" in any future run of this length.

**Reading:** this is the actual Phase 0 hard-case test that was missing — city_1's specific,
long-standing failure mode is gone post-fix, confirmed across 3 seeds, not just 1. Combined with
§6, per-city training loss (Phase 0's core "does local training even work" question) now looks
solid across every city in the roster tested so far. The reward-variance side of Phase 0's gate
is more nuanced than "resolved" — there's clear evidence of real learning (the rounds 16-19
near-optimum) but also a new, specific, reproducible round-20 regression that wasn't visible
before because no prior run had reproducible seeds to compare against. That's arguably a much
better place to be than before (a narrow, analyzable pattern vs. total unpredictability), but it
means "reward variance shrinking over time" still isn't a clean yes.

## 8. Phase 1 masked-head ablation, redone properly: 3 seeds, post-fix, still ambiguous

**2026-08-04/05, same session as §7.** §1's ablation was 1 seed, pre-seeding-fix, 7-city roster.
Redone here with the seeding bug actually fixed: `city_1`+`city_4`+`city_6` (action_dim 5/4/3 —
real heterogeneity, the mechanism `masked_head_weighted_average` specifically targets), 3 seeds
(1/2/3), 20 rounds, plain `fedavg`, fix-on vs. `--disable_head_fix`. Fix-on reuses §7's runs
directly; fix-off is 3 new matched runs
(`results/run_2026_08_04-{21_38_15,22_26_24,23_14_29}`).

| seed | condition | mean reward | std reward | round 20 reward | best-round reward | mean wait(s) | round 20 wait(s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | fix_on  | -2741.2 | 1463.4 | -2568.2 | -120.9 | 1311.7 | 829.8 |
| 1 | fix_off | -2051.2 | 1082.8 |  -634.4 | -541.9 | 1345.3 |  53.9 |
| 2 | fix_on  | -2575.9 | 1376.5 | -1135.2 |  -65.5 | 1217.5 | 223.2 |
| 2 | fix_off | -2568.6 | 1295.0 |  -313.5 | -133.0 | 1375.8 | 440.7 |
| 3 | fix_on  | -2198.7 | 1490.2 | -4080.8 |  -73.8 | 1411.3 | 1499.0 |
| 3 | fix_off | -2313.4 | 1089.2 | -2640.4 | -534.5 | 1414.9 | 1138.7 |

**No clean separation, but a real and consistent pattern in *how* the two conditions differ:**
- **Mean reward across all 20 rounds**: fix_on avg -2505.3, fix_off avg -2311.0 — a ~200-point
  gap that's small relative to either condition's own round-to-round std (~1100-1490). Not
  distinguishable from noise on 3 seeds.
- **Best single round**: fix_on hits a strikingly consistent, near-optimal best round in *every*
  seed (-120.9, -65.5, -73.8 — all within a tight band). fix_off's best rounds are more variable
  and never get as close to zero (-541.9, -133.0, -534.5). Fix-on reaches a better peak, reliably.
- **Round 20 (final)**: the opposite pattern — fix_off's last round is less bad than fix_on's in
  *all three* seeds (-634/-314/-2640 vs -2568/-1135/-4081). This lines up with §7's finding that
  fix_on's round-20 regression (the still-unexplained dip after the rounds-16-19 near-optimum) is
  itself part of what's being measured here — fix_off's smoother-but-lower-peak curve just doesn't
  have as far to fall.
- **Per-city training loss** (the actual mechanism under test): checked `city_1` (action_dim=5,
  most exposed to the head-row-masking effect on this roster) and `city_6` (action_dim=3, most
  masked-out rows relative to the shared 5-wide head) in detail — **no meaningful separation in
  either city, any seed.** Loss curves for fix_on and fix_off sit within each other's seed-to-seed
  spread, both bounded in the same ranges (`city_1`: ~0.16-0.63 either way; `city_6`: ~0.04-0.09
  either way).

**Reading, per the plan's own decision-gate categories: this is the "ambiguous / overlapping
distributions" case**, not a clean win or loss for the fix. Unlike §1's single-seed result (which
looked like a clean loss for the fix, but was one sample), 3 seeds now show the fix trading peak
performance for final-round performance rather than being strictly better or worse — a more
nuanced, more interesting result than either "fix wins" or "fix loses," but not yet a basis for a
paper claim. Per the plan: don't scale to Phase 2 on this; either more seeds, or investigate
whether the round-20 regression (§7) is entangled with this comparison (both conditions might be
riding the same underlying end-of-schedule effect, in which case comparing final-round numbers
between conditions is comparing two samples of the same unexplained artifact, not the head-fix
mechanism itself).

## 9. Digging into the round-20 regression: it's not generic noise, it's specific to the fix

**2026-08-05, same session.** §7 flagged a round-20 regression as unexplained; §8's fix-off data
(collected for an unrelated purpose) turned out to contain the control condition needed to test
whether it's generic FedAvg noise or something the masked-head fix itself causes. No new training
needed — this used data already on disk.

**Where does each condition's best round actually land?**

| seed | fix_on best round | fix_off best round |
|---|---|---|
| 1 | **18** (reward -120.9) | 3 (reward -541.9) |
| 2 | **17** (reward -65.5) | 18 (reward -133.0) |
| 3 | **16** (reward -73.8) | 13 (reward -534.5) |

**fix_on's best round clusters tightly at 16-18 in all three seeds — practically the same 3-round
window every time.** `fix_off`'s best round is scattered with no pattern (3, 13, 18). A generic
"training is just noisy" explanation predicts scattered best-rounds in *both* conditions, the same
way `fix_off` actually looks. Getting the *same narrow window* independently in 3 different seeds,
only when the fix is on, is a specific, reproducible effect of the fix itself, not a property of
FedAvg/replay-buffer training in general on this roster.

**Per-city training loss doesn't explain the eval swing.** Checked `city_1` at rounds 19→20 for
each `fix_on` seed specifically (where the regression happens): seed3's loss does jump alongside
its reward regression (0.287→0.380), but seed2's reward collapses from -71.9 to -1135.2 while
`city_1`'s loss barely moves (0.1717→0.1734), and neither `city_4` nor `city_6` show a
corresponding spike for seed2 either. **No single city's local loss reliably explains the
holdout-reward collapse** — the regression shows up in the *aggregated* model's behavior without
a matching spike in any individual client's local training signal.

**Working hypothesis, not yet confirmed:** `masked_head_weighted_average` deliberately does *not*
smooth every city's Q-head row toward a common average every round — only the rows a city actually
touched get updated by that city's contribution (that's the whole point of the fix, see §2). Naive
full-head averaging (`fix_off`) implicitly regularizes the shared head every round, pulling all
cities' head weights toward each other regardless of use, which trades away peak performance for
smoother, more scattered results. The masked-head fix removes that regularization, letting the
head specialize more sharply per city — plausibly enough to reach a genuinely better policy (the
16-18 peak) — but with less of a stabilizing pull back toward a shared consensus, so one round's
per-city local updates landing slightly differently in weight-space can knock the *aggregated*
model off that peak without any individual city's own loss curve showing distress. This is the
same client-drift-in-weight-space failure mode the plan's `new_ideeas` list already names FedProx
as a targeted fix for — this investigation is independent evidence for that diagnosis, not a new
guess.

**Practical implication for §8:** the round-20 comparison between `fix_on` and `fix_off` isn't
comparing two samples of the same generic artifact (ruling out one of §8's two proposed
explanations) — the regression is real and fix-specific. That doesn't resolve §8's "ambiguous"
verdict on its own (fix_on still trades peak for stability, which is a genuine tradeoff either way
this mechanism is framed), but it does mean the round-20 numbers in §8 are measuring something
mechanistically connected to the fix, not noise — worth stating as such rather than discounting
them.

**Not yet done:** confirming the hypothesis directly would mean inspecting the actual Q-head
weight deltas between rounds 18-20 (do the untouched-row values actually swing more under
masked-head aggregation than under naive averaging, as the hypothesis predicts?) rather than
inferring it from eval/loss curves alone.

## 10. §9's own follow-up found a real bug: `--disable_head_fix` never worked under `--parallel`

**2026-08-05, same session, immediately after §9.** Went to confirm §9's hypothesis directly by
loading `head.4.weight`/`head.4.bias` from consecutive round checkpoints and measuring per-row
delta norms for `fix_on` vs `fix_off` around rounds 16-20. Result: **row deltas were statistically
indistinguishable between the two conditions** (both ~0.03-0.09 across all rows, no systematic
gap) — not what §9's hypothesis predicted. That non-result was the tell.

**Root cause: `ParallelFederatedServer` (`federated/parallel_server.py`) never gated its
aggregation call on `head_fix` at all.** It accepted a `head_fix` constructor argument, but only
ever forwarded it into each city worker's local network construction (toggling
`NeighborAttentionQNetwork` between full attention and a simplified neighbor-mean-pooling
architecture — an unrelated architectural knob). The actual aggregation line in `run()` called
`masked_head_weighted_average(...)` **unconditionally**, with no `if self.head_fix` branch
anywhere in the file. The sequential path (`federated/server.py:323`,
`aggregate_round(..., use_masked_head=self.use_masked_head, ...)`) has always done this
correctly — the parallel path was simply missing the equivalent gate.

**Blast radius: every `--disable_head_fix` ablation ever run through `--parallel` — which is all
of them.** `analyse/run_phase1_ablation.sh` (the project's standard Phase 1 script) passes
`--parallel` (confirmed, line 54). §1's `fedavg_without_fix_seed1` and §8's entire 3-seed `fix_off`
condition both used `--parallel`. None of these ever actually ran naive full-head averaging —
`masked_head_weighted_average` was active in every single "fix off" run this project has produced.
The only real variable those ablations tested was attention-vs-pooling network architecture, not
the aggregation mechanism the flag claims to control. **§1 and §8's conclusions about the
masked-head fix's effect are not evidence about that fix at all** — they're an accidental
architecture ablation, mislabeled.

**Fix applied** (`federated/parallel_server.py`): store `self.head_fix = bool(head_fix)` in
`__init__`; the aggregation branch now does
`masked_head_weighted_average(...) if self.head_fix else weighted_average(...)`, mirroring the
sequential path exactly.

**Verified mechanically, not just by inspection**, before trusting it: 2-city roster (`city_4`
action_dim=4, `city_6` action_dim=3 — `city_6` never touches row 3), 1 round, same seed, once with
the fix on and once off.
- `fix_on`: aggregated `head.4.weight[3] == city_4`'s local row exactly (100% from the only city
  that touched it) — correct masked-head behavior.
- `fix_off`: aggregated `head.4.weight[3] == 0.5*(city_4's row + city_6's row)` exactly — correct
  naive full-head behavior, and now *actually different* from the fix-on result, which it never
  was before.

**Status:** the `fix_off` condition of §8's ablation is being rerun correctly now
(`city_1`+`city_4`+`city_6`, 3 seeds, 20 rounds, otherwise identical config) — `fix_on`'s existing
data from §7/§8 doesn't need rerunning, since `masked_head_weighted_average` being the unconditional
default meant `fix_on` runs were always correct. §8's table and its "ambiguous, peak-vs-stability
tradeoff" conclusion should be treated as **retracted pending the corrected rerun** — not because
the numbers were wrong, but because they answered a different question than the one asked.

## 11. Phase 1 ablation redone correctly: a real, mechanistically-confirmed effect

**2026-08-05, same session, immediately after §10's fix.** `fix_off` rerun completed (3 seeds, 20
rounds, `city_1`+`city_4`+`city_6`, aggregation now genuinely disabled per §10's fix).

| seed | condition | mean reward | std reward | best-round reward | best round |
|---|---|---:|---:|---:|---:|
| 1 | fix_on  | -2741.2 | 1463.4 |  -120.9 | 18 |
| 1 | fix_off | -2544.1 |  822.2 |  -971.5 | 11 |
| 2 | fix_on  | -2575.9 | 1376.5 |   -65.5 | 17 |
| 2 | fix_off | -2669.5 |  956.4 |  -724.4 | 19 |
| 3 | fix_on  | -2198.7 | 1490.2 |   -73.8 | 16 |
| 3 | fix_off | -1728.6 | 1097.0 |  -147.4 | 19 |

**Mean reward across all 20 rounds: still not cleanly separated** (fix_on avg -2505.3, fix_off avg
-2314.1 — a ~190-point gap, small next to either condition's own std). On this metric alone, still
"ambiguous" by the plan's own gate categories.

**Best-achievable-round reward: now cleanly, non-overlappingly separated in fix_on's favor.**
fix_on's best round in every seed falls in a tight band (-120.9 to -65.5). fix_off's best round in
every seed is markedly worse (-971.5 to -147.4) — **fix_off's best result across all 3 seeds
(-147.4) is still worse than fix_on's worst best-result (-120.9).** Zero overlap. This is a real
effect, not noise from 3 samples.

**Q-head weight-delta magnitudes (rounds 16-20, averaged across all 3 seeds and every transition)
now confirm the mechanism directly — this is the check §9 called for and §10 caught as invalid:**

| head row | who touches it | fix_on mean Δ-norm | fix_off mean Δ-norm | ratio |
|---|---|---:|---:|---:|
| 0-2 | all 3 cities | 0.036-0.037 | 0.031-0.033 | ~1.1-1.2x |
| 3 | `city_1` + `city_4` only | 0.058 | 0.025 | **2.33x** |
| 4 | `city_1` only | 0.058 | 0.026 | **2.20x** |

Exactly what §9's original (pre-correction) hypothesis predicted, now properly confirmed: rows
shared by every client move at roughly the same rate under both conditions (~1.1-1.2x), but rows
touched by fewer clients move **more than twice as fast** under masked-head aggregation — because
`fix_off` dilutes every round's real update with 1-2 other clients' stale, untouched copies of
that row, while `fix_on` lets the touching client's full signal through undamped. This directly
explains the whole pattern: `fix_on`'s specialized rows can converge faster to a better value
(explaining the sharp, tight 16-18 best-round peak) but are also more exposed to a noisy round's
update swinging the aggregate model since there's no cross-client averaging to damp it (explaining
the higher `std_reward` in every seed: 1463/1377/1490 for `fix_on` vs 822/956/1097 for `fix_off`).

**Reading:** this is a real, reproducible, mechanistically-understood tradeoff — not noise, and
not the same "ambiguous, don't know why" result as the invalid §8 comparison. Masked-head
aggregation lets the shared head specialize enough to reach a substantially better *achievable*
policy (confirmed 3/3 seeds, no overlap), at the cost of higher round-to-round variance (confirmed
3/3 seeds) driven by a directly-measured ~2.2-2.3x faster effective update rate on the exact rows
the fix targets. Whether this counts as "fix wins" per Phase 1's gate depends on which metric the
paper cares about: mean-reward says ambiguous, best-achievable-policy says a clear, understood win
for the fix. Per-city loss (`city_1` checked in detail) still shows no separation between
conditions in either direction — expected, since loss reflects local TD-error fit, not the
resulting policy's quality, and isn't the right lens for this particular question.

## 12. §11 partially retracted: 2 more seeds break the "clean win" story

**2026-08-05, same session.** Ran 2 more seeds (4, 5) on both conditions — 5 total each, matching
the ablation script's original design. §11's "best-achievable-round is cleanly, non-overlappingly
separated in `fix_on`'s favor" **does not hold up.**

| seed | fix_on mean reward | fix_on best (round) | fix_off mean reward | fix_off best (round) |
|---|---:|---:|---:|---:|
| 1 | -2741.2 | -120.9 (18) | -2544.1 | -971.5 (11) |
| 2 | -2575.9 |  -65.5 (17) | -2669.5 | -724.4 (19) |
| 3 | -2198.7 |  -73.8 (16) | -1728.6 | -147.4 (19) |
| 4 | **-3821.7** | **-1936.1 (1)** | -2758.6 | -546.5 (13) |
| 5 | -2158.0 |  -61.6 (5) | -2712.5 | -490.3 (20) |

`fix_on` seed4 is a genuine outlier: reward gets *worse* from round 1 (-1936) through its worst
point around round 9-10 (-5061), only partially recovers by round 20 (-3400), and never
approaches the near-optimal range seeds 1/2/3/5 reach — while `city_1`'s local training loss
stays completely unremarkable throughout (0.20-0.45, no divergence signal at all). This failure
mode is **invisible to loss monitoring**; only the holdout-reward curve shows it. seed5 also
breaks the earlier "best round clusters at 16-18" pattern — its best round is round 5, not the
16-19 window — confirming that clustering was a 3-seed coincidence, not a structural effect of
training progress.

**Statistics with 5 seeds:**
- Mean reward: `fix_on` avg -2699.1 (stdev 603.4) vs `fix_off` avg -2482.6 (stdev 383.7).
  Difference -216.4 against an approximate standard error of ~320 → **|diff|/SE ≈ 0.68, not
  distinguishable from noise.** Same conclusion as before, now on firmer statistical footing.
- Best-round: still favors `fix_on` on the **median** (-73.8 vs -546.5) — 4 of 5 `fix_on` seeds
  still beat every `fix_off` seed on this metric — but no longer *cleanly, non-overlappingly* so,
  because of the seed4 outlier.

**What's still true, and doesn't depend on how many seeds we ran:** the Q-head weight-delta
measurement in §11 (rows touched by fewer clients move ~2.2-2.3x faster under masked-head
aggregation than under naive averaging) is a structural fact about the two aggregation functions,
confirmed directly from the actual saved weights — not a claim about outcomes across seeds, so it
isn't affected by this correction. It explains *why* `fix_on` is higher-variance in both
directions (better peaks **and** a real chance of a seed like 4 that fails outright), which is a
more accurate summary than §11's "clear win."

**Corrected reading:** this is the plan's "ambiguous / overlapping distributions" case for Phase 1
— a real, mechanistically-understood tradeoff (higher ceiling, higher variance, occasional
outright failure) rather than a clean win or loss. Two new open items worth tracking separately
from the fix-vs-no-fix question: (a) `fix_on` seed4's failure mode — reward degrading over 20
rounds of apparently-healthy local training is itself concerning and worth its own look,
independent of the ablation; (b) this is exactly the "single/few seeds can mislead" lesson the
project has hit repeatedly (§1's single pre-fix seed, the original run-to-run non-determinism) —
worth being more conservative about trusting n=3 conclusions going forward, even post-fix.

## 13. Minimal reproduction of seed4's failure: 2 cities is already enough

**2026-08-05, same session, immediately after §12.** Isolated the minimum roster that reproduces
`fix_on` seed4's failure mode, by reusing exactly the per-city seed that produced it: in that run,
`--seed 4` on a 3-city roster gives `city_1` seed 4, `city_4` seed 5, `city_6` seed 6 (confirmed
from the `[parallel] city=... seed=...` log lines; `ParallelFederatedServer` derives
`city_seed = seed + city_index`, §5). Reran with matching seeds on smaller rosters.

**`city_1` completely alone (seed 4, no federation at all — a single client is a no-op for
aggregation):** stable and excellent. Converges to near-optimal by round 3 (reward -31.1, waiting
5.1s) and stays there for nearly the whole 20-round run (mostly -15 to -85 reward, ~2000-2140
vehicles arriving consistently). Loss trends cleanly downward (0.45 → 0.17-0.33). Round 1's local
loss (0.445468) matches the 3-city run's round-1 `city_1` loss exactly, confirming per-city seeding
is deterministic regardless of roster composition — so anything that diverges after round 1 is a
federation effect, not a fluke of which cities happen to be present.

**`city_1` + `city_4` (seeds 4/5 — the minimal possible federation, 2 clients):** severe,
sustained oscillation for the *entire* run, not a one-time dip. Swings repeatedly between
near-optimal (round 4: -27.3, round 6: -25.3, round 12: -29.3, round 17: -30.3) and catastrophic
(round 2: -2911.3, round 5: **-5369.7**, round 10: -4581.0, round 16: -4943.9) — worse amplitude
than the original 3-city failure. `city_1`'s local loss trends *upward* over the run (0.45 → 1.01
at round 19), unlike either the 1-city case (trends down) or the original 3-city case (stays flat
0.20-0.45) — a third, distinct loss signature for a third roster size.

**Conclusion: the instability requires federation, but not any particular combination or count of
cities beyond the minimum of two.** `city_1` in isolation is fine; the moment a second city enters
the picture at all, aggregation-driven instability appears immediately, and 2 cities produces
*more* violent swings than 3 did. This rules out "something specific about the city_1+city_4+city_6
combination" and confirms the mechanism is federation/aggregation itself — directly supporting the
client-drift-in-weight-space diagnosis from §11 (the `new_ideeas` list already names FedProx as a
targeted fix for exactly this failure mode). Practical upshot: `city_1`+`city_4` (2 cities, not 3)
is now the cheapest available test bed for any follow-up work on this specific instability — same
cost as before (`city_1` at 16 intersections is the expensive part either way) but genuinely
minimal, which matters for isolating causes cleanly.

## 14. FedProx swept across mu and a 3rd city: no stabilizing effect

**2026-08-06.** §13 minimally reproduced seed4's failure and named FedProx (the `mu` proximal-term
mechanism already implemented in `agents/dqn.py::DQNAgent` — `start_round()` snapshots the
round-start global weights, `optimize()` adds `mu/2 * ||w - w_global||^2` to the loss, wired up
via `--fedprox_mu`) as the top-priority candidate fix, on the theory that it directly caps the
client-drift-in-weight-space mechanism §11 confirmed via weight-delta measurement. Tested it here
for the first time — every prior run had `fedprox_mu=0.0` (a no-op).

**Setup:** same seed-4 repro as §13, `--parallel`, `fedavg`, `lr=3e-4`, 20 rounds,
`local_episodes=2`. Four `mu` values on the 2-city roster (`environments_c1_4`:
`city_1`+`city_4`), plus one `mu` value on the 3-city roster (`environments_c1_4_6`:
`city_1`+`city_4`+`city_6`) to check whether any stabilizing effect seen would generalize past the
minimal repro.

| roster | mu | mean reward | best round | worst round |
|---|---:|---:|---:|---:|
| 2-city | 0.0 (baseline) | -3095.3 | -168.6 | -5031.3 |
| 2-city | 0.01 | -3148.9 | -29.0 | -4818.7 |
| 2-city | 0.03 | -2810.6 | -49.7 | -4301.1 |
| 2-city | 0.1 | -3483.7 | -1866.0 | -5874.2 |
| 3-city | 0.0 (from §12) | -3821.7 | -1936.1 | — |
| 3-city | 0.01 | -3791.9 | -1912.6 | -4762.3 |

**No monotonic dose-response, no stabilization at any tested strength:**
- `mu=0.01` is statistically indistinguishable from `mu=0.0` on the 2-city roster (mean -3149 vs
  -3095, within round-to-round noise) — matches the theoretical expectation that 0.01 is a very
  weak pull toward the round-start weights, but shows the mechanism isn't doing anything even at a
  level that should be safe.
- `mu=0.03` is the best of the four (mean -2811), but still swings from -50 to -4301 across the
  same 20 rounds — nowhere close to resolving the oscillation, and the improvement over baseline
  is small relative to that same run's own round-to-round spread.
- `mu=0.1` is clearly *worse* on every metric (mean, best, and worst all worse than baseline) —
  the classic FedProx failure mode of the proximal term being strong enough to fight useful local
  adaptation, not just excess drift.
- **The 3-city generalization check is the clearest negative result.** `mu=0.01` on
  `city_1`+`city_4`+`city_6` reproduces the §12 `mu=0.0` failure almost exactly (mean -3791.9 vs
  -3821.7, best -1912.6 vs -1936.1) — if the proximal term were damping client drift at all, this
  is precisely the case that should have shown it, and it produced no detectable difference from
  doing nothing.

**Caveat:** all of the above is a single seed (4), deliberately the known-hardest case from §13 —
suggestive, not a multi-seed statistical result. But it's a *consistent* null across 5 runs and
two roster sizes with no cherry-picking, not a borderline single-sample call.

**Reading:** FedProx, as implemented, is not the fix for this instability. The code is harmless to
keep (`mu=0.0` is a true no-op, matching every run before this one) but should not be relied on or
cited as a stability fix. The instability itself is still open — see `new_ideeas`' next item
(dueling network head), which targets the same action-indexed-head symptom structurally (a value
stream that aggregates cleanly regardless of action_dim) rather than penalizing drift after the
fact.

## 15. Dueling network head: the first intervention that actually helps

**2026-08-06/07.** Implemented the dueling head from `new_ideeas` (`agents/networks.py`:
`NeighborAttentionQNetwork(dueling=True)` splits the final layer into `value_head` (scalar, no
action_mask, aggregates cleanly across every city regardless of `action_dim`) + `advantage_head`
(still action-indexed, still masked-head-aggregated same as the plain head), combined as
`Q = V + A - mean(A)`. Wired through `DQNAgent`/`--dueling`/both servers; masked-head aggregation
updated to target `advantage_head.weight`/`.bias` instead of `head.4.weight`/`.bias` when dueling
is on (falls back to plain averaging otherwise, per `masked_head_weighted_average`'s existing
"key not found" guard -- verified this doesn't silently happen by checking the key names directly
before running the real experiment). Same seed-4 repro as sec 14, both rosters.

| roster | condition | mean reward | best round | worst round |
|---|---|---:|---:|---:|
| 2-city | baseline (mu=0.0, sec 14) | -3095.3 | -168.6 | -5031.3 |
| 2-city | dueling | -2281.1 | -40.8 | -4693.8 |
| 3-city | baseline (mu=0.0, sec 12) | -3821.7 | -1936.1 | — |
| 3-city | dueling | -2469.4 | -244.2 | -4335.2 |

**Consistent, generalizing improvement on both mean and best-round, on both roster sizes** --
unlike FedProx (sec 14, no effect at any strength) this is a real, structural effect: ~26% better
mean and ~5x better best round on 2-city; ~35% better mean and ~8x better best round on 3-city.
Does not eliminate the oscillation (worst-case rounds are still bad, -4694/-4335), but shifts the
whole distribution up consistently rather than trading peak for stability the way masked-head
aggregation itself does (sec 11).

**Caveat:** the 3-city baseline (sec 12) used `eval_episodes=3`; every run in this session
(sec 14 sweep, this section, sec 16) used `eval_episodes=5` (the code's default, unchanged this
session) -- more eval episodes generally means a less noisy mean estimate, so that one comparison
has a minor apples-to-apples asterisk. The 2-city comparison has no such issue (both runs this
session, same protocol). The 3-city gap (-2469 vs -3822) is far too large to be explained by eval
noise alone.

**Reading:** the first intervention this session that's a clean, structural win rather than a
wash or a tradeoff. Worth keeping and building on -- see sec 17 for a natural next step
(combining this with server-side momentum, sec 16).

## 16. Server-side momentum (FedAvgM-style): modest, mixed benefit

**2026-08-06/07.** Implemented `federated/aggregation.py::apply_server_momentum` -- treats
`agg_state - global_state_before` as this round's pseudo-gradient and applies it through an
exponentially-weighted velocity buffer (`velocity = beta*velocity_prev + delta; new_state =
global_state_before + velocity`) instead of jumping straight to the raw aggregate every round.
`beta<=0` is an exact no-op (unit-verified). Targets a different symptom than dueling or FedProx:
the *aggregated* model swinging sharply round to round with no matching spike in any individual
client's local loss (sec 9), by damping the applied update itself at the server rather than
anything client-side or architectural. Tested `beta=0.9`, same seed-4 repro, both rosters.

| roster | condition | mean reward | best round | worst round |
|---|---|---:|---:|---:|
| 2-city | baseline | -3095.3 | -168.6 | -5031.3 |
| 2-city | momentum (0.9) | -2826.2 | -819.8 | -4344.7 |
| 3-city | baseline (sec 12) | -3821.7 | -1936.1 | — |
| 3-city | momentum (0.9) | -3434.7 | -933.4 | -5416.3 |

**Small, consistent mean improvement on both rosters (~9-10%), but a mixed effect on the
extremes.** 3-city best round improves ~2x (-933 vs -1936); 2-city best round gets *worse* (-820
vs -169) -- momentum damps the sharp near-optimal peaks along with the crashes, so it doesn't come
free. Worst-case on 3-city (-5416) is also worse than baseline, so this run's worst-case isn't
actually being damped there either, just the mean is pulled up a bit overall.

**Reading:** a real but much weaker effect than dueling (sec 15) -- worth keeping as an available
knob (default off, `beta=0` no-op) but not a standalone fix. This session's note: the 3-city run
took an unusual wall-clock span (2026-08-06 18:24 -> 2026-08-07 17:11) because the machine went to
sleep for ~19h between rounds 17 and 18 (confirmed from `training.log` timestamps) -- the process
itself resumed cleanly with no errors when the machine woke, this is a wall-clock artifact of the
host machine, not a training issue.

## 17. Where this leaves things: dueling wins, next candidate is combining it with momentum

Ranking of everything tested against the seed-4 repro this session: **dueling (sec 15) > momentum
(sec 16) > FedProx (sec 14, no effect) / naive full-head averaging (sec 11-13, trades peak for
stability but doesn't fix the underlying oscillation)**. Dueling and momentum target different
mechanisms (architecture vs. server-side update damping) and aren't mutually exclusive -- both
flags (`--dueling`, `--server_momentum`) can be set on the same run. Combining them is the
obvious next experiment: does momentum's mild worst-case damping stack with dueling's mean/best
improvement, or does damping dueling's now-larger, more-useful updates just eat back the gain
dueling provides on its own? Not yet run.

## 18. Dueling + momentum combined: net-negative interaction, confirmed on both rosters

**2026-08-07/09.** Direct test of §17's open question: `--dueling --server_momentum 0.9`
together, same seed-4 repro, both rosters (3-city leg interrupted by a ~2-day host-machine sleep
gap mid-run, same as sec 16 — resumed cleanly, no errors).

| roster | condition | mean reward | best round | worst round |
|---|---|---:|---:|---:|
| 2-city | baseline | -3095.3 | -168.6 | -5031.3 |
| 2-city | dueling alone (sec 15) | -2281.1 | -40.8 | -4693.8 |
| 2-city | momentum alone (sec 16) | -2826.2 | -819.8 | -4344.7 |
| 2-city | combined | -3163.7 | -1277.7 | -4621.7 |
| 3-city | baseline (sec 12) | -3821.7 | -1936.1 | — |
| 3-city | dueling alone (sec 15) | -2469.4 | -244.2 | -4335.2 |
| 3-city | momentum alone (sec 16) | -3434.7 | -933.4 | -5416.3 |
| 3-city | combined | -2777.7 | -1256.3 | -4160.4 |

**Consistent finding across both rosters: combined is always worse than dueling alone on mean and
best round.** On 2-city the interaction is unambiguously bad — combined loses to *both*
individual interventions on mean and best, and even to plain baseline. On 3-city the picture is
more nuanced (combined beats momentum-alone and baseline on mean, and has the mildest worst-case
of the three non-baseline conditions there), but the one comparison that holds in both cases is
the one that actually matters for picking a method: **dueling alone always beats
dueling+momentum, on both mean and best round, on both rosters.** Momentum never adds value on
top of dueling here, and on the smaller roster actively erases most of dueling's gain.

**Reading, confirms sec 17's hypothesis:** dueling's advantage comes from letting the
advantage-head rows move fast and undamped (same mechanism sec 11 identified for masked-head
aggregation generally, now shown to extend to the dueling architecture too) — server-side
momentum's whole design is to damp exactly that kind of fast movement, so stacking it on top of
dueling works against the thing that makes dueling effective. **Practical recommendation: use
`--dueling` alone. Do not combine it with `--server_momentum`** — at best neutral, at worst it
gives back most of dueling's improvement, with no case observed where it helps.

## 19. Three more `new_ideeas`, alone and combined with dueling: n-step is the new headline result

**2026-08-09/10.** Implemented the remaining `new_ideeas`/Feature-Development candidates —
n-step returns (`--n_step`, per-intersection sliding-window return accumulation in
`agents/dqn.py`, bootstraps with `gamma**n`), server-side pseudo-gradient clipping
(`--pseudo_grad_clip`, `federated/aggregation.py::clip_pseudo_gradient`, threshold 1.5 chosen
from real round-to-round delta norms measured on an existing dueling checkpoint sequence,
~1.2-3.3), and an EMA-averaged eval snapshot (`--eval_ema_decay`, evaluation-only, never touches
what's broadcast to clients). All three default to an exact no-op, unit-tested. 12-run matrix:
each alone, and each combined with dueling (the sec 15 winner), both rosters, same seed-4
methodology.

**Full results, both rosters, sorted best-to-worst mean reward:**

| roster | condition | mean | best | worst |
|---|---|---:|---:|---:|
| 2-city | **dueling+n_step** | **-1327.5** | **-20.8** | **-3541.2** |
| 2-city | n_step alone | -2134.0 | -23.3 | -4007.5 |
| 2-city | dueling alone (sec 15) | -2281.1 | -40.8 | -4693.8 |
| 2-city | dueling+ema_eval | -2314.7 | -116.9 | -3604.8 |
| 2-city | dueling+gradclip | -2494.8 | -71.2 | -4858.3 |
| 2-city | gradclip alone | -2551.3 | -56.6 | -4738.8 |
| 2-city | momentum alone (sec 16) | -2826.2 | -819.8 | -4344.7 |
| 2-city | ema_eval alone | -2897.7 | -2336.2 | -3495.3 |
| 2-city | baseline | -3095.3 | -168.6 | -5031.3 |
| 2-city | dueling+momentum (sec 18) | -3163.7 | -1277.7 | -4621.7 |
| 3-city | **dueling+n_step** | **-2300.7** | **-18.2** | **-4074.0** |
| 3-city | dueling alone (sec 15) | -2469.4 | -244.2 | -4335.2 |
| 3-city | dueling+gradclip | -2538.3 | -25.3 | -5356.0 |
| 3-city | ema_eval alone | -2763.0 | -2249.0 | -3678.6 |
| 3-city | dueling+momentum (sec 18) | -2777.7 | -1256.3 | -4160.4 |
| 3-city | n_step alone | -2845.8 | -23.0 | -4245.3 |
| 3-city | dueling+ema_eval | -3064.2 | -2233.2 | -3852.9 |
| 3-city | momentum alone (sec 16) | -3434.7 | -933.4 | -5416.3 |
| 3-city | gradclip alone | -3679.2 | -1768.5 | -5086.1 |
| 3-city | baseline (sec 12) | -3821.7 | -1936.1 | — |

**Headline result: `dueling+n_step` is a genuine, generalizing synergy — #1 on mean AND best
round on both rosters, not just an average of its two ingredients.** On 2-city its mean
(-1327.5) beats *both* dueling alone (-2281.1) and n_step alone (-2134.0) by a wide margin, not
just splits the difference — same qualitative pattern on 3-city (-2300.7 vs -2469.4 / -2845.8).
Best round on 3-city (-18.2) is the best single number recorded anywhere in this entire
investigation, across every condition tested. This is the opposite outcome from
dueling+momentum (sec 18): two mechanisms that stack constructively instead of fighting.
**Mechanistic read:** n-step returns give a cleaner, less-noisy training signal per transition
(the credit-assignment problem n-step is designed to fix), while dueling lets the head
specialize fast per action; the two don't compete for the same "resource" the way momentum's
damping directly opposes dueling's fast-movement mechanism (sec 18's explanation) — plausible
they're complementary because one improves what gets learned per step and the other improves how
fast the network can act on it.

**n-step alone is also the strongest single new-idea result** — better than dueling alone on
every metric on 2-city, and the best best-round of any single (non-combined) intervention on
3-city (-23.0). Cheap, no architecture change, and combines the best of anything tested.

**gradclip and ema_eval, alone or combined with dueling, are unconvincing:**
- `pseudo_grad_clip=1.5` alone helps meaningfully on 2-city but is barely distinguishable from
  baseline on 3-city — the threshold was calibrated from a 2-city checkpoint sequence and
  evidently doesn't transfer; a fixed clip norm doesn't generalize across roster sizes the way
  dueling and n-step's mechanisms do. Combined with dueling: roughly neutral on 2-city, mixed
  (much better best-round, worse mean/worst) on 3-city — no clean win either way.
- `eval_ema_decay=0.9` alone does exactly what its mechanism predicts and nothing more: compresses
  the *reported* variance (far-and-away best worst-case on both rosters, far-and-away worst
  best-case on both rosters) without changing training at all, since it's evaluation-only by
  design (see the implementation note in `PROJECT_NEXT_STEPS.md`). Combined with dueling: decent
  on 2-city (keeps ~dueling's mean, damps the worst-case, doesn't sacrifice best-case nearly as
  much as ema_eval alone), but net-negative on 3-city (worse mean than either ingredient alone,
  best-case collapses back to ema_eval-alone levels). Not reliable enough to recommend generally.

**Practical recommendation, updated: use `--dueling --n_step 3` together.** This supersedes the
sec 15 "use dueling alone" recommendation — n-step wasn't tested yet when that was written, and
the combination is unambiguously better than dueling alone on every metric, on both rosters
tested. `--server_momentum` and `--pseudo_grad_clip` combined with dueling remain not
recommended (sec 18, and gradclip's inconsistency above); `--fedprox_mu` remains not recommended
(sec 14).

## 20. Phase 1 masked-head ablation redone on `dueling+n_step`, three roster sizes: the fix's
    benefit shrinks as the roster grows

**2026-08-11/12, run unattended overnight.** Every prior Phase 1 ablation (§1, §8, §11, §12) was
measured on the noisy pre-dueling/pre-n_step baseline. With §19's validated best config
(`--dueling --n_step 3`) now established, redid the fix-on vs `--disable_head_fix` comparison on
top of it — 5 seeds each on the 2-city and 3-city rosters (matching the project's standard 5-seed
methodology), plus a first-ever look at the full 7-city paper roster (2 seeds, `base_dir
environments`) since no dueling/n_step data existed there at any seed count. All runs `--parallel`,
`fedavg`, `lr=3e-4`, 20 rounds, `local_episodes=2`. 2-city fix-on reuses the 5 seeds from §19's
validation batch; every other condition is fresh.

**Summary (mean/std across seeds):**

| roster | condition | mean reward | std (across seeds) | best-round mean |
|---|---|---:|---:|---:|
| 2-city (n=5) | fix-ON | -2030.4 | 515.0 | -43.9 |
| 2-city (n=5) | fix-OFF | -3004.0 | 374.0 | -906.3 |
| 3-city (n=5) | fix-ON | -2590.6 | 498.9 | -172.7 |
| 3-city (n=5) | fix-OFF | -2772.5 | 286.2 | -726.8 |
| 7-city (n=2) | fix-ON | -7602.8 | 483.3 | -4038.9 |
| 7-city (n=2) | fix-OFF | -6895.1 | 629.1 | -3762.5 |

**Per-seed numbers (2-city fix-ON reuses §21's 5-seed validation set):**

| roster | condition | seed1 | seed2 | seed3 | seed4 | seed5 |
|---|---|---:|---:|---:|---:|---:|
| 2-city | fix-ON mean | -2455.2 | -1667.1 | -1954.8 | -1327.5 | -2747.4 |
| 2-city | fix-ON best | -13.5 | -18.9 | -142.8 | -20.8 | -23.5 |
| 2-city | fix-OFF mean | -3399.4 | -2471.7 | -2792.0 | -3455.9 | -2901.2 |
| 2-city | fix-OFF best | -753.5 | -52.3 | -1333.0 | -2352.4 | -40.2 |
| 3-city | fix-ON mean | -2729.2 | -3368.2 | -1864.8 | -2300.7 | -2690.2 |
| 3-city | fix-ON best | -32.8 | -790.1 | -10.2 | -18.2 | -12.0 |
| 3-city | fix-OFF mean | -2526.2 | -2602.4 | -3163.0 | -3074.4 | -2496.4 |
| 3-city | fix-OFF best | -750.9 | -1229.0 | -14.7 | -1613.1 | -26.1 |
| 7-city | fix-ON mean | -7119.5 | -8086.1 | — | — | — |
| 7-city | fix-ON best | -3125.3 | -4952.5 | — | — | — |
| 7-city | fix-OFF mean | -6266.0 | -7524.1 | — | — | — |
| 7-city | fix-OFF best | -1877.2 | -5647.8 | — | — | — |

(3-city fix-ON seed4 reused from §19's matrix, `results/run_2026_08_10-07_16_31`; every other cell
is a fresh run from this batch, run directories listed in §20's companion notes below.)

**2-city: a real, statistically clean win for the fix, for the first time in this project's
history.** Mean-reward gap (974) against combined standard error (~285) gives **|diff|/SE = 3.42**
— compare to §12's final ambiguous read of 0.68 on the pre-dueling/n_step baseline. Best-round
also wins decisively (-44 vs -906). This is the first time the masked-head fix has shown an
unambiguous *mean*-reward win, not just a peak-vs-stability tradeoff — strongly suggests the
ambiguity in every earlier ablation (§8, §11, §12) was substantially the underlying training
instability adding noise on top of the fix's real effect, now that dueling+n_step has cleaned that
noise up.

**3-city: mean reward is back to ambiguous (|diff|/SE = 0.71, same order as the old inconclusive
result), but best-round still wins clearly** (-173 vs -727). This reproduces the *original* §11
pattern almost exactly (fix reaches a better peak reliably, doesn't move the round-to-round mean
outside noise) — on a much cleaner baseline than §11 had, which strengthens confidence this
specific pattern (peak-win, mean-ambiguous) is a real property of the 3-city roster/mechanism
combination, not just noise from the old instability.

**7-city: fix-off looks numerically better on this data (|diff|/SE = 1.26) — but this is not a
trustworthy read, only a flag.** n=2 seeds gives essentially no statistical power; a ratio of 1.26
on 2 samples is not meaningfully different from n=5's noise floor. Checked whether the two runs
hitting near -10000 (`fixon_seed2`, `fixoff_seed1`) were a reward-clipping/gridlock-ceiling
artifact — they are not: `fixon_seed2` spends nearly the *entire* 20-round run in the -5000 to
-10000 band (not a one-round spike), and `fixoff_seed1`'s -10012.6 is only its first round, which
then recovers substantially (down to -1877 by round 5). Real signal, just very noisy and far from
converged — 20 rounds is evidently nowhere near enough for the full 7-city roster the way it is
for 2-3 cities. Absolute reward scale here (-6000 to -10000 range throughout) also dwarfs the
2-city/3-city runs' typical range, consistent with CLAUDE.md's note that 7-city Phase 1 needs its
full standard treatment (5 seeds, likely more rounds) before trusting any number from it.

**Reading:** the masked-head fix's benefit appears to shrink as roster size grows — clean mean-
reward win at 2 cities, peak-only win at 3 cities, unclear-to-negative at 7 (on statistically thin
data). This is a genuinely interesting pattern worth reporting either way it resolves: possibly the
row-sparsity mechanism the fix targets (§2, §9) matters more when action-space heterogeneity is
concentrated across fewer clients, and gets diluted/complicated as more, more-varied clients enter
the aggregation. **Not yet a basis for a paper claim at 7-city** — needs 3+ more seeds (bringing it
to the standard 5) and likely more rounds before the 7-city number can be trusted at all. The
2-city and 3-city results, by contrast, are on solid footing (5 seeds each, matching project
standard) and are ready to report as-is.

**Run directories (for re-derivation):**
`2city_fixoff`: seed1 `run_2026_08_11-10_23_10_1199787`, seed2 `..._1199786`, seed3 `..._1199788`,
seed4 `run_2026_08_11-11_52_39_1220777`, seed5 `run_2026_08_11-11_55_34_1224641`.
`3city_fixon`: seed1 `run_2026_08_11-13_21_10_1250573`, seed2 `..._1250574`, seed3
`run_2026_08_11-15_16_22_1280250`, seed5 `run_2026_08_11-15_16_27_1280445` (seed4 per above).
`3city_fixoff`: seed1 `run_2026_08_11-17_10_58_1312435`, seed2 `..._1312436`, seed3
`run_2026_08_11-18_38_24_1339061`, seed4 `run_2026_08_11-18_38_30_1339260`, seed5
`run_2026_08_11-19_23_58_1358493`. `7city_fixon`: seed1 `run_2026_08_11-20_46_18_1384725`, seed2
`run_2026_08_11-22_54_47_1419099`. `7city_fixoff`: seed1 `run_2026_08_12-01_03_53_1448113`, seed2
`run_2026_08_12-02_44_57_1472126`. All under `results/`.

## 21. `dueling+n_step` 5-seed validation (2-city): holds up, no seed4-style outlier

> **⚠ CORRECTED BY §43 (2026-08-18):** the best-round numbers below were evaluated on `city_1`,
> one of this roster's own training cities (in-distribution, not a true holdout — see §25/§29's
> caveat, confirmed load-bearing by §43). On the actual `city_5_holdout`, best-round losses badly
> to `fixed_time`/`max_pressure` instead of beating them. The mean-reward numbers here are
> unaffected by this (mean was never the claim being made), but any "beats baselines" framing
> below should be read as "beats baselines in-distribution," not as evidence of generalization.

**2026-08-10, run between §19 and §20, written up here for completeness.** Before trusting
`dueling+n_step` as the new recommended config (§19 found it on a single seed, 4 — deliberately
the known-hardest case per §13, but still one sample), validated it across 5 seeds on the 2-city
roster (`environments_c1_4`), same 20-round/`fedavg`/`lr=3e-4` methodology throughout. Seed 4
reused from §19's matrix (`results/run_2026_08_10-05_37_47`, mean -1327.5); seeds 1/2/3/5 run
fresh.

| seed | mean reward | best round | worst round |
|---|---:|---:|---:|
| 1 | -2455.2 | -13.5 | -5440.3 |
| 2 | -1667.1 | -18.9 | -4787.1 |
| 3 | -1954.8 | -142.8 | -4265.1 |
| 4 | -1327.5 | -20.8 | -3541.2 |
| 5 | -2747.4 | -23.5 | -5003.3 |

**Mean across 5 seeds: -2030.4 (std 515.0).** Every seed individually beats the single-seed
baseline (-3095.3), dueling-alone (-2281.1), and n_step-alone (-2134.0) numbers from §15/§19 —
no seed behaves like §12's seed4 outlier that reversed the FedProx-era ablation's conclusion.
Confirms this is a genuine, seed-robust result, not a lucky draw — the number this doc and
`PROJECT_NEXT_STEPS.md` cite as `dueling+n_step`'s validated performance. This 5-seed set is also
what §20's Phase 1 re-ablation's 2-city fix-ON arm reuses directly (no need to rerun it there).

## 22. Infrastructure: concurrent batch runner (`analyse/run_concurrent_batch.sh`) — a real but
    more modest speedup than first measured, plus a real bug caught and fixed

**2026-08-10/11.** Investigated whether training was leaving CPU/RAM headroom unused. Measured
(single job running): each city worker uses only ~13-15% of one core (SUMO/libsumo per-tick
stepping is the bottleneck, not CPU/PyTorch compute) and ~2.5-3.5GB RAM per run — on a 12-core/
15GB-RAM dev machine, both facts said an idle-time win was available by running multiple
independent jobs (seed sweeps, flag ablations) concurrently instead of the sequential-only pattern
every earlier batch in this doc used.

**Real bug found and fixed while wiring this up:** `experiments/federated_training.py::main()`
computed `run_dir` as `results/run_<timestamp>` with only second-granularity timestamps. Two
processes launched within the same wall-clock second (exactly what a batch script does) computed
the *identical* directory string; `os.makedirs(run_dir, exist_ok=True)` then let the second
process silently write into the first's directory — interleaved checkpoints/logs/history from two
different seeds merged into one folder, no error, no warning. Caught this by accident (three
concurrently-launched seed runs collided; two of the three failed with a
`RuntimeError: Parent directory .../clients does not exist` from the third process's directory
having been deleted out from under them) before it could silently corrupt a real result. **Fix:**
suffix `run_dir` with `os.getpid()` and make directory creation strict (`exist_ok=False`), so a
collision fails loudly instead of merging data. Verified with a real 2-process concurrent launch
(two `federated_training` processes started in the same second correctly got distinct
`run_dir`s) before trusting the mechanism on any real experiment.

**Speedup — measured end-to-end, not estimated.** Batch: seeds 1/2/3 concurrent (3-way) + seed 5
solo (trailing, once a slot freed), all `dueling+n_step` 2-city, `MAX_CONCURRENT=3`.

| | duration | pace |
|---|---:|---:|
| seed1 (concurrent) | 161.6 min | 8.08 min/round |
| seed3 (concurrent) | 160.9 min | 8.04 min/round |
| seed2 (concurrent) | 158.4 min | 7.92 min/round |
| seed5 (solo, trailing) | 100.6 min | 5.03 min/round |

Solo pace (5.03 min/round) matches every prior solo run in this doc almost exactly — confirms the
concurrent runs' slowdown (~8.0 min/round, **~60% slower per run**) is real per-run contention, not
a measurement artifact. An early same-batch sample (first ~2 rounds only) had suggested only ~20%
slowdown — contention evidently worsens as a run progresses, plausibly from growing replay-buffer
memory pressure across the 3 concurrent processes. **Net result over the whole 4-job batch: 259
min actual wall-clock vs. ~400 min estimated if run fully sequentially at the solo baseline — a
real ~1.5x speedup**, meaningfully better than sequential despite the per-run tax, but well short of
the near-linear speedup the idle-CPU/RAM-headroom framing alone would have predicted.

**Resulting artifact:** `analyse/run_concurrent_batch.sh` (persisted in the repo, not scratchpad;
documented in `CLAUDE.md` under "Common commands") is now the project's default way to run any
multi-run batch — `MAX_CONCURRENT=3` default, override per-machine/per-roster-size. Every batch
from §19's 5-seed validation onward that used it is noted as such; every batch through §18 predates
it and ran strictly sequentially.

## 23. 7-city Phase 1 ablation brought to 5 seeds: the fix's mean-reward benefit doesn't just
    shrink with roster size, it vanishes — but the best-round win survives at every scale tested

**2026-08-13.** Ran the 3 remaining seeds per arm (seeds 3/4/5, fix-on and fix-off, 6 runs total)
flagged as the standing next action in §20/item 6 above, `--dueling --n_step 3`, 7-city roster
(`base_dir environments`), `--parallel fedavg lr=3e-4`, 20 rounds. Used
`analyse/run_concurrent_batch.sh` at `MAX_CONCURRENT=2` (not the originally-planned 1) — real-time
`top`/`ps` monitoring during the first job showed the 6 city-worker processes are bursty (heavy
during backprop, idle during SUMO/libsumo per-tick stepping), not steadily CPU-bound the way §22's
`MAX_CONCURRENT=1` recommendation for 7-city assumed; load average stayed around 4-5 of 12 cores
with 2 concurrent 7-city jobs running. RAM was the tighter constraint (~9GB/15.8GB used with 2 jobs
active, 12 city workers total) but never hit swap. Net result: all 6 runs finished in ~7h wall-clock
(11:59 → 19:00) rather than the ~12h sequential estimate — a real, measured speedup, consistent with
§22's general finding that concurrency helps even when a single job looks compute-heavy on paper.

**Per-seed numbers (new seeds 3/4/5; seeds 1/2 from §20, reused not rerun):**

| condition | seed1 | seed2 | seed3 | seed4 | seed5 |
|---|---:|---:|---:|---:|---:|
| fix-ON mean | -7119.5 | -8086.1 | -7052.6 | -5330.2 | -7003.5 |
| fix-ON best | -3125.3 | -4952.5 | -1404.0 | -409.9 | -1018.4 |
| fix-OFF mean | -6266.0 | -7524.1 | -7855.9 | -6375.4 | -7137.0 |
| fix-OFF best | -1877.2 | -5647.8 | -4927.3 | -3399.6 | -3670.1 |

**Full 5-seed summary:**

| condition | mean reward | std (across seeds) | best-round mean |
|---|---:|---:|---:|
| fix-ON | -6918.4 | 889.0 | -2182.0 |
| fix-OFF | -7031.7 | 624.5 | -3904.4 |

**Mean reward: no signal at all, |diff|/SE = 0.23** — weaker than even 3-city's already-ambiguous
0.71 (§20), and a long way from 2-city's clean 3.42. The 2-seed read that triggered this batch
(fix-off looking *better*, |diff|/SE=1.26, §20) does not survive more data — it was noise, as
flagged at the time. With the full 5 seeds the direction is back to fix-on nominally ahead (-6918
vs -7032) but the gap is small relative to the per-seed spread on both arms; this is a genuine null
result on mean reward at 7-city, not a coin-flip that happens to have landed near zero.

**Best-round: fix-on still wins clearly, gap 1722 (-2182 vs -3904).** This is the third roster size
in a row (2-city, 3-city, 7-city) where the fix reaches a meaningfully better peak, even as its
effect on the round-to-round mean disappears. In relative terms the peak win *also* shrinks with
scale — roughly 95% better at 2-city, 76% at 3-city, 44% at 7-city (comparing each roster's fix-on
vs fix-off best-round mean) — but it never crosses over to a wash or a loss at any scale tested.

**Reading — this resolves §20's open question and sharpens the paper's honest framing.** The
masked-head fix's benefit on *mean* reward monotonically shrinks with roster size (3.42 → 0.71 →
0.23) and is genuinely gone by 7 cities, not just harder to see. But its benefit on *best achieved
policy* is real and persists at every roster size tested, shrinking in magnitude but never
disappearing. The honest claim this data supports: **the masked-head fix reliably helps a
federated run reach a better peak policy, at any roster size tested, but its effect on
average/expected round-to-round performance is roster-size-dependent and not distinguishable from
noise at the full 7-city scale.** This is a substantive, reportable finding on its own — a
conditional result, not a clean "fix wins," consistent with the plan's own guidance (`PROJECT_NEXT_STEPS.md`
Phase 1 decision gate) for treating this as legitimate rather than something to keep chasing more
seeds to reverse. All three roster sizes (2/3/7-city) now have the standard 5 seeds per arm — no
roster in the Phase 1 ablation needs more data to be trustworthy.

**Run directories (new seeds 3/4/5 only; seeds 1/2 listed in §20):**
`fixon7_seed3` `run_2026_08_13-12_01_38_3778`, `fixon7_seed4` `run_2026_08_13-12_01_38_3779`,
`fixon7_seed5` `run_2026_08_13-14_37_48_33224`, `fixoff7_seed3` `run_2026_08_13-14_38_01_33418`,
`fixoff7_seed4` `run_2026_08_13-16_36_52_54700`, `fixoff7_seed5` `run_2026_08_13-17_07_13_59988`.
All under `results/`. Batch log: `results/phase1_7city_seeds345.log`.

## 24. Major bug found while starting Phase 2: the `fixed_time` rule-based baseline never actually
    ran fixed-time control — every `fixed_time` number in this project's history is invalid

**2026-08-13.** Picked up item 5 from "Open questions" (`baseline_max_pressure`'s implausible
`reward=-0.34, waiting_time=2.9s` numbers, flagged since §1, 7-city, never investigated) while
Phase 2's 7-city strategy-comparison batch was being scoped. Reproduced cheaply via
`--baseline_controller max_pressure` (no training needed, ~15s). Then compared against
`--baseline_controller fixed_time` under the *exact same* code path (same holdout city, same
episode count) rather than cross-referencing old numbers from a different run configuration —
`fixed_time` came back `reward=-9995.52, waiting_time=1900.21s, arrived=241`, i.e. near-total
gridlock, a ~4-order-of-magnitude gap from `max_pressure`. Both numbers individually matched
historical citations (§1's `baseline_fixed_time`: reward -9996), so this wasn't a fluke of this
session — it's what the project has been reporting all along.

**Root cause (three-layer bug, traced with a debug call-counter, not guesswork):**
`HoldoutEvaluator._evaluate_policy` (`federated/evaluator.py`) toggles rule-based-baseline mode via
`if hasattr(env, "fixed_ts"): env.fixed_ts = (policy_name == "fixed_time")` — this is meant to make
the underlying `sumo_rl.SumoEnvironment` skip applying any external action and let SUMO run its own
native default signal-timing program, which is what "fixed-time control" is supposed to mean.
Three independent bugs combined to make this toggle a complete no-op on the real pipeline:
1. **`MultiAgentFederatedWrapper`, `ActionMaskPadder`, `CommDropoutWrapper`, and
   `RewardShapingWrapper`** (`environments/federated_env.py`, `federated/comm_dropout.py`) each
   wrap the raw SUMO env and each define `__getattr__` to delegate attribute *reads* down to
   `self.env` — but none of them delegates attribute *writes*. `env.fixed_ts = True` on any of
   these wrapper objects therefore just creates a new same-named instance attribute on the
   wrapper's own `__dict__`, shadowing all future reads (so `hasattr`/`getattr` on the wrapper
   look correct) while never reaching the real `SumoEnvironment` object underneath. The holdout
   evaluator's env is `CommDropoutWrapper(ActionMaskPadder(MultiAgentFederatedWrapper(raw_env)))`
   (see `make_holdout_evaluator`'s `build_holdout_env` closure) — three layers deep, so this bug
   fired at every layer simultaneously, and the flag never once reached `raw_env.fixed_ts`.
2. Even had the flag reached the raw env, `sumo_rl.environment.env.SumoEnvironment.step()`'s
   multi-agent branch (used by this entire federated pipeline; the single-agent branch is legacy)
   applied actions unconditionally — `if self.traffic_signals[ts].time_to_act: self._apply_actions(...)`
   — with no `if not self.fixed_ts:` guard, unlike the single-agent branch a few lines above it
   which has one. Multi-agent `fixed_ts` was silently a dead flag at the environment level too.
3. Net effect: for `policy_name == "fixed_time"`, `HoldoutEvaluator._policy_action`'s fallback
   (`return int(valid[0])`, i.e. "always the first valid action") was the *only* thing determining
   behavior — a "never switch off the first phase" degenerate policy, not real fixed-time signal
   timing. This produces exactly the catastrophic gridlock numbers on record.

**Fix:** added a `fixed_ts` `@property` (get + set, forwarding to `self.env.fixed_ts`) to all four
wrapper classes, and added the missing `if not self.fixed_ts:` guard around the multi-agent
action-application loop in `SumoEnvironment.step()`, mirroring the existing single-agent guard.
Verified with a debug call-counter on `_apply_actions` that it now fires exactly 0 times across a
full 720-step fixed-time episode (was 11520 = 16 ts × 720 steps before the fix), and that a
manually-driven probe env shows the SUMO traffic light actually cycling through many distinct
phase indices under `fixed_ts=True`, not frozen on one. Confirmed the fix doesn't touch the
trained-model path: `fixed_ts` defaults to `False`, the new guard's `if not self.fixed_ts` branch
still applies actions exactly as before, and a 1-round real training smoke test
(`environments_c1_4`, `--dueling --n_step 3`) completed normally with healthy varied action
distributions after the fix. (Note: `pytest tests/` has 3 pre-existing failures unrelated to this
fix — they import `sumo_rl` from a different, stale checkout at
`/mnt/c/Users/Deea/SUMO/SUMO_Reinforcement_learning_traffic` that this machine also has installed
editable, not this repo's local `sumo_rl/`; confirmed by the traceback's file paths. Pre-existing
environment quirk, not something this session introduced or fixed.)

**Numbers, same holdout city / episode count, before vs. after the fix:**

| controller | reward (before → after) | waiting_time (before → after) | arrived (before → after) |
|---|---:|---:|---:|
| `fixed_time` | -9995.52 → **-2.73** | 1900.21s → **6.97s** | 241 → **1439** |
| `max_pressure` | -0.34 (unaffected — this controller's own logic was always correct) | 2.91s | 1462 |

**Why this matters far beyond fixing one number.** Real fixed-time control on this network turns
out to be *good* — nearly matching `max_pressure`, not four orders of magnitude worse. Every
`fixed_time` citation anywhere in this project's history (§1's Phase 1 rule-based reference,
Phase 3's planned "trained policies should beat fixed-time" sanity floor) was measuring the broken
degenerate policy, not real fixed-time control, and needs to be treated as invalid, not just
imprecise. **More importantly: with a correct `fixed_time` number now available, the current
7-city trained federated DQN (§23: mean reward -6918.4, best-round -2182.0) is dramatically
*worse* than both rule-based baselines** (`fixed_time` -2.73, `max_pressure` -0.34) **on this same
holdout city.** This was structurally invisible before today, since the only baseline comparison
point was itself broken in a way that made the DQN look relatively less bad than it apparently is.
This is a significant, previously-hidden finding that argues for treating "does the trained policy
even beat simple rule-based control" as a live open question requiring its own investigation
before sinking more compute into aggregation-strategy comparisons that implicitly assume the
trained model is already in a competitive regime.

**Not yet done:** the `fixed_time`/`max_pressure` numbers above are single-episode, non-seeded
(deterministic eval, `deterministic_eval=True` means episodes only vary if `eval_seed_base` offset
changes, and neither rule-based controller has any stochastic component, so std=0.0 here is
expected, not a bug) — fine for confirming the bug and its fix, not yet run with proper multi-seed
rigor or folded into a full baseline table. Also not yet checked: whether this same bug affected
any *other* code path relying on `fixed_ts` (grep shows only the evaluator uses it), or whether the
2-city/3-city Phase 1 rosters would show the same DQN-loses-to-baseline pattern (not yet measured
there).

## 25. Multi-seed follow-up on §24: the DQN-loses-to-baseline finding is real and seed-robust on
    7-city, and the picture is different (and more nuanced) at 2-city

**2026-08-13, same session as §24.** Varying `--eval_sumo_seed` (1-5) *does* perturb the
deterministic rule-based controllers slightly (confirms SUMO's own seed affects something even
though the route file's vehicle demand is otherwise deterministic — small but real spread, not
identical runs), so this is a legitimate multi-seed check, not 5 copies of the same number.

**7-city holdout (`city_5_holdout`, the real paper holdout), 5 seeds each:**

| controller | mean reward | std |
|---|---:|---:|
| `fixed_time` | -2.250 | 0.505 |
| `max_pressure` | -0.044 | 0.016 |
| trained DQN (§23, 5 seeds) | -6918.4 | 889.0 |

Gap is enormous and the baselines' variance is tiny relative to it — this is not a noisy read. **On
7-city, the trained DQN does not beat either rule-based baseline, not even close, at any seed
tested, mean or best-round** (DQN best-round -2182.0 is still ~550x worse than `fixed_time`'s worst
seed).

**2-city (`environments_c1_4`) — important methodological caveat first:** the baseline-controller
path's holdout-city selection (`make_holdout_evaluator` in `experiments/federated_training.py`)
falls back to a *compatible* city when the true `city_5_holdout`'s action space is wider than the
roster's global action_dim — for the 2-city roster (`city_1`+`city_4`, global action_dim capped at
5) it silently evaluates on `city_1` instead, logged as `"Using 'city_1' as evaluation city ...
(compatibility fallback)"`. **`city_1` is one of the 2-city roster's own *training* cities, not a
held-out one** — this fallback affects the *trained* model's own per-round eval during real 2-city
training runs too (worth independently confirming this is really what §19/§20/§21's 2-city numbers
were evaluated against, since "holdout" in this project's vocabulary may not mean what it's assumed
to mean for the smaller rosters — flagging as a new open item, not yet confirmed).

With that caveat, on `city_1` as the eval city: `fixed_time` reward=-563.77, `max_pressure`
reward=-256.93 (single seed only, not yet a 5-seed check). Compare against the 2-city trained DQN's
own 5-seed numbers on this same fallback city (§21): **mean -2030.4 (worse than both baselines,
same direction as 7-city) but best-round -43.9 (better than both baselines — the opposite of
7-city).**

**Reading:** the roster-size pattern from §20/§23 (masked-head fix's benefit shrinking with scale)
now has a companion pattern for absolute competitiveness against simple heuristics: **at 2-city,
the trained DQN's peak performance can beat simple rule-based control even though its average
performance can't (consistent with a policy that's still unstable round-to-round but capable of
good policies); at 7-city, the DQN does not beat rule-based control even at its best round out of
20 — it isn't just noisier, it's uniformly worse.** This is consistent with (though not proof of)
a scaling/sample-efficiency problem — 20 rounds may simply be far short of enough for a 7-city,
16-way-heterogeneous-action-space shared policy to reach competence, whereas 2 cities is a much
easier learning problem. Not yet root-caused further (e.g. not checked: does more rounds close the
gap on 7-city, or is there a structural ceiling).

**Open item (1) confirmed, not just suspected:** checked `results/run_2026_08_10-02_20_32/training.log`
(a real 2-city `environments_c1_4` training run, not just the baseline-controller probe) —
`WARNING | Holdout evaluator city is incompatible (dims_match=True, holdout_action_dim=8,
global_action_dim=5). Falling back to a compatible city from base dirs.` followed by `Using
'city_1' as evaluation city for this run (compatibility fallback).` **Every 2-city (and, unverified
but structurally identical, likely every 3-city) result anywhere in this document — §6 onward, all
of §15/§16/§18/§19/§20/§21's dueling/n_step/momentum/masked-head validations on the 2-city roster —
was evaluated in-distribution on `city_1`, one of the 2-city roster's own training cities, not a
genuinely unseen holdout.** This does **not** invalidate the fix-on/fix-off or config ablation
*comparisons* themselves (both arms of every such comparison used the identical fallback city, so
the relative read is still fair) — but any framing of those results as "generalizes to an unseen
city" is incorrect and should be corrected to "evaluated in-distribution on a training city" until
this is fixed (e.g. by capping the global action_dim padding differently, or accepting the
holdout's wider action space and padding other cities up to it instead of down). `CLAUDE.md`'s
architecture section states city_5_holdout is "auto-excluded from training and reserved for
HoldoutEvaluator" without this caveat — needs updating.

**Remaining open items:** ~~(2) 3-city roster's fallback eval city and DQN-vs-baseline comparison
not yet run.~~ **Done — see §29: the 3-city roster falls back to the identical `city_1` eval city
as 2-city (confirmed on all 20/20 runs of a dedicated check), so it adds no distinct holdout
endpoint.** ~~(3) whether more training rounds closes the 7-city gap is untested~~ **Done — see
§28: it doesn't close, the model regresses past round 20 instead.** (4) whether the 7-city roster
itself (which does use the true `city_5_holdout`, action_dim=8 matching) is the only trustworthy
"real holdout" data in this entire document — worth an explicit audit of which past results used a
true holdout vs. the `city_1` fallback before writing the paper's evaluation-methodology section.

## 26. Mechanism dig on §25's 7-city gap: not a collapsed/degenerate policy, not a confidence
    problem — reward decomposition points at residual end-of-episode congestion, cause still open

**2026-08-13, zero new training compute — reused existing checkpoints.** Before spending hours on
longer 7-city runs, loaded the actual best-ever 7-city checkpoint on disk (`fixon7_seed4` from
§23/§25, `results/run_2026_08_13-12_01_38_3779/global_round_014.pth`, round 14's -409.9 was that
run's best of 20) and re-ran it through the exact same `HoldoutEvaluator` path used in training, to
directly inspect what the policy is actually doing rather than only looking at the scalar reward.

**Ruled out: policy collapse.** Action distribution across all 16 intersections is diverse (e.g.
`A0: {4: 198, 0: 436, 7: 1, 5: 71, 1: 14}`) — not stuck on one action like §24's pre-fix bug. Vehicle
throughput is close to the heuristics': 1384 arrived vs. `max_pressure`'s 1462 / `fixed_time`'s
~1439-1441 on the same city. The policy is functioning, not broken.

**Ruled out (surprisingly): low Q-value confidence as the scale-specific cause.** Hypothesis going
in: 7-city's shared network sees more context diversity per round, so maybe its Q-values are less
differentiated (smaller top1-vs-top2 gap) than a 2-city model's, i.e. it hasn't learned confident
preferences yet. Tested by loading the single best 2-city checkpoint on disk too
(`results/run_2026_08_10-17_05_38_1001848/global_round_008.pth`, round 8, -13.5, the best 2-city
result recorded anywhere in this document) through the identical inspection. **Result: 7-city's
Q-gap mean (0.140) is actually slightly *higher* (more confident) than 2-city's best checkpoint
(0.096), not lower.** Whatever separates 2-city's near-heuristic-beating performance from 7-city's
catastrophic gap, it is not "the network hasn't learned to be confident yet."

**What the numbers actually show:** the reward function is a telescoping sum of per-step waiting-time
*decreases* (§25's derivation), so a bad total-episode reward means the policy leaves a lot of
accumulated waiting time unresolved by episode end, not that it fails to move vehicles at all.
7-city trained: waiting_time=426s, stopped=81 vs. `max_pressure`'s waiting_time=2.9s, stopped~0-1 —
despite near-equal arrival counts. **Reading: the policy handles steady-state throughput
reasonably but is far worse than the heuristics at draining queues down to zero rather than merely
keeping them from exploding** — a qualitatively different failure mode than gridlock, more like
"good enough to avoid collapse, not good enough to be efficient."

**Not yet resolved — two live hypotheses, not yet distinguished:** (a) **aggregation dilution**:
7-city's FedAvg step blends gradients from 6 heterogeneous clients every round instead of 2,
plausibly making each round's *net* movement noisier/slower to converge even though each city still
gets the same `local_episodes=2` of local training — consistent with §20/§23's independent finding
that the masked-head fix's own benefit shrinks with roster size, a second data point for "more
clients per round makes aggregation-based learning slower/noisier in this codebase," not proof by
itself. (b) **genuine undertraining**: `fixon7_seed4`'s full 20-round reward trace oscillates
without a visible convergence trend (round1 -10068, round6 -632, round9 -988, round14 -410 [best],
round20 -7746) — consistent with a run that simply hasn't reached a stable basin yet, not with one
that converged to a ceiling and stayed there. Distinguishing (a) from (b) needs an actual longer
run (the "test more rounds" experiment from the fork this section was written instead of running) —
this section's zero-cost analysis narrows *what* to look for once that run exists (does the
oscillation dampen, and does the residual-waiting/queue-clearing gap specifically shrink) but
cannot resolve the fork on its own.

## 27. Phase 2 aggregation-strategy comparison, 7-city, auto-generated 2026-08-15

**Auto-generated by `experiments/analyze_phase2_strategies.py`** once the overnight strategy-comparison batch (`ema_loss`, `ema_alignment`, `velocity_novelty`, `gradient_survival`, `clustered_fedavg`, all `--dueling --n_step 3`, 7-city roster, masked-head fix on) finished. Compares each strategy's per-seed mean/best-round eval reward (loaded straight from each run's `federated_history.json`) against the known `fedavg` reference (§23: 5 seeds, mean -6918.4 std 889.0, best-round mean -2182.0).

| strategy | seeds | mean reward | std | best-round mean | vs fedavg | \|diff\|/SE |
|---|---:|---:|---:|---:|---:|---:|
| `clustered_fedavg` | 5 | -6494.5 | 681.5 | -4053.9 | +423.9 | 0.85 |
| `gradient_survival` | 5 | -6933.2 | 576.4 | -1566.6 | -14.8 | 0.03 |
| `ema_loss` | 3 | -8022.6 | 586.1 | -4390.0 | -1104.2 | 2.11 |
| `velocity_novelty` | 5 | -8045.0 | 793.6 | -4687.7 | -1126.6 | 2.11 |
| `ema_alignment` | 3 | -8419.7 | 587.5 | -4785.3 | -1501.3 | 2.87 |
| `fedavg` *(known, §23)* | 5 | -6918.4 | 889.0 | -2182.0 | — | — |

**Best mean reward: `clustered_fedavg`** (-6494.5, 5 seeds, |diff|/SE=0.85 vs fedavg). This does **not** clear the |diff|/SE >= 2 bar this project has used elsewhere for a real (not noise-level) signal -- treat as a lead, not a settled result.

**No strategy clears |diff|/SE >= 2 over plain `fedavg` on mean reward.** Phase 2's core question ("does any smarter aggregation strategy beat plain FedAvg") reads as a negative/null result so far, on the seed counts gathered.

**The bigger unresolved issue is unchanged by this batch.** Even the best strategy here (`clustered_fedavg`, mean -6494.5) is still far below both rule-based baselines (`fixed_time` -2.73, `max_pressure` -0.34, §24 -- single-episode, not yet multi-seed). Comparing aggregation strategies against each other doesn't touch this gap; all of them lose to trivial heuristics by 3-4 orders of magnitude. Open item 7 in this file's "Open questions / next steps" list is still the higher-priority open question.

**Recommended next step (not auto-executed -- needs a decision, same as item 7 already flagged):** before spending more compute on further strategy seeds or Phase 2 scale-up, investigate *why* every trained-DQN configuration loses to `fixed_time`/`max_pressure` on the 7-city holdout. §26's mechanism dig (residual end-of-episode congestion, not policy collapse) narrows this but doesn't resolve it -- the standing fork from §26 (aggregation dilution vs. genuine undertraining) is still open. The 2026-08-14 40-round `fedavg` mechanism-test run (`results/run_2026_08_14-00_59_53_6995`) exists as data toward that fork and hasn't been read yet as of this writeup.

## 28. The 40-round `fedavg` mechanism-test run resolves §26's fork: not undertraining — the model
    regresses, not converges, past round 20

**2026-08-15.** Read `results/run_2026_08_14-00_59_53_6995` (7-city, `fedavg`, `--dueling
--n_step 3`, seed 6, run to 40 rounds instead of the usual 20 specifically to test §26's open
fork: does the DQN-loses-to-baseline gap close with more training (undertraining), or does it
persist regardless of round count (a structural/aggregation ceiling)?

**Round-by-round eval_reward, first half vs. second half:**

| window | mean | std | best | worst |
|---|---:|---:|---:|---:|
| rounds 1-20 (usual budget) | -4895.7 | 3051.7 | -1154.3 (r13) | -10033.1 (r5) |
| rounds 6-20 (post-warmup) | -3347.2 | — | -1154.3 (r13) | -5666.8 |
| rounds 21-40 (extension) | -5623.5 | 2249.0 | -679.4 (r35) | -8549.6 (r31) |

5-round rolling means make the shape clearest: -9541 (r1-5, warmup) → -4987 (r6-10) → **-1741.5
(r11-15, the best window of the entire run)** → -3313 (r16-20) → -5672 (r21-25) → -5557 (r26-30)
→ -4843 (r31-35) → **-6421 (r36-40, second-worst window of the entire run, nearly back to
warmup-level badness)**.

**This is a regression, not a plateau or continued improvement.** The run's best sustained
performance (rounds 11-15) happens *inside* the normal 20-round budget; every 5-round window
after round 20 is worse than that peak, and the final window (36-40) is nearly as bad as the
initial warmup. A whole-run linear fit gives a nominally positive slope (+27.8 reward/round) only
because it's dragged by the catastrophic first 5 rounds — it does not reflect a "still climbing"
trend in the region that matters (post-round-20). Round 35 does set a new single-round best
(-679.4, beating round 13's -1154.3) but round 36 immediately crashes to -7943.8 — a one-round
spike, not a new stable level, consistent with the same round-to-round volatility seen throughout
the run rather than convergence.

**Answers §26's fork: undertraining is not supported by this data; the aggregation-dilution /
instability hypothesis is.** More rounds did not close the gap to rule-based control — if
anything, the back half of the run is worse on average than the front half. Even the single best
round of all 40 (-679.4) remains roughly 300-1500x worse than the corrected multi-seed 7-city
baselines (§25: `fixed_time` -2.250±0.505, `max_pressure` -0.044±0.016) — this is not a
"needs a longer run to get there" gap, it's an order-of-magnitude gap that 2x the round budget did
not meaningfully narrow.

**Caveat:** this is one seed, one extended run, not a multi-seed extension study — doesn't rule out
a different seed behaving differently, and doesn't by itself distinguish *which* structural cause
(aggregation dilution vs. some other instability source) is responsible, only that "just train
longer" is not it. Reallocates priority: further compute is better spent diagnosing *why* federated
aggregation destabilizes a 7-city shared policy (e.g. per-round weight-divergence / gradient-
conflict measurements across cities) than on running this same 40-round extension on more seeds.

## 29. Multi-seed `fixed_time`/`max_pressure` baselines on the 2-city and 3-city rosters — and the
    3-city roster turns out to eval on the same fallback city as 2-city

> **⚠ CORRECTED BY §43 (2026-08-18):** these baseline numbers are themselves fine (rule-based
> controllers, not affected by which city they're measured on the same way a trained policy's
> generalization claim is) — what's corrected is the *comparison drawn from them*. The "DQN
> best-round beats both baseline means" reading below was an in-distribution comparison (`city_1`
> fallback on both sides). Re-run on the true `city_5_holdout` in §43: `max_pressure` -0.34,
> `fixed_time` -2.73, trained DQN best-round -2855.95 — the DQN loses badly instead.

**2026-08-15.** Filled the two gaps §25 flagged as not yet done: proper 5-seed (`--eval_sumo_seed`
1-5) `fixed_time`/`max_pressure` baseline numbers on `environments_c1_4` (2-city) and
`environments_c1_4_6` (3-city), via `--baseline_controller` (no training, ~1min/job, 20 jobs run
2-at-a-time in ~7 minutes total).

| roster | controller | n | mean reward | std |
|---|---|---:|---:|---:|
| 2-city | `fixed_time` | 5 | -472.400 | 70.311 |
| 2-city | `max_pressure` | 5 | -240.698 | 25.784 |
| 3-city | `fixed_time` | 5 | -472.400 | 70.311 |
| 3-city | `max_pressure` | 5 | -240.698 | 25.784 |

**The 2-city and 3-city numbers are identical** — not a coincidence or a bug in this measurement.
Checked all 20/20 runs' logs: every single one, both rosters, logged `Using 'city_1' as evaluation
city for this run (compatibility fallback)`. **The 3-city roster (`environments_c1_4_6`) falls
back to the exact same `city_1` holdout-compatibility substitute as the 2-city roster** — same root
cause as §25's finding for 2-city (`city_5_holdout`'s action_dim=8 doesn't fit either roster's
narrower global `action_dim`). This means "3-city" was never a distinct evaluation endpoint from
"2-city" for any baseline-controller or trained-model run on this roster — resolves §25's open item
(2).

**Consistency check against §25's single-seed numbers:** §25 reported single-seed `fixed_time`
-563.77 / `max_pressure` -256.93 on `city_1`; this 5-seed run gives means of -472.4 / -240.7 with
modest spread (std 70.3 / 25.8) — same ballpark, confirms §25's single-seed read wasn't a fluke,
now with proper multi-seed rigor.

**Reading against the trained DQN:** the 2-city trained DQN's own 5-seed numbers (§21, same
`city_1` fallback city) were mean -2030.4 (std 515.0), best-round -43.9. So on 2-city/3-city: DQN
mean is still worse than both baselines (same direction as 7-city, §25), but DQN best-round (-43.9)
now clearly beats both baseline means (-472.4, -240.7) with proper multi-seed grounding on the
baseline side too — the "peak-competitive, average-not" pattern from §25 holds up, not an artifact
of the baseline side being single-seed.

**Not yet done:** a 3-city-roster trained-DQN multi-seed number to compare directly against these
baselines (the 3-city `fedavg` runs already exist in `results/run_2026_08_11-13_21_10_*` etc. but
haven't been pulled into a table here) — since 3-city evaluates identically to 2-city, this
comparison would likely just reproduce §21's 2-city read rather than add new information, so may
not be worth the effort. Item (4) from §25 (audit which past results used the true `city_5_holdout`
vs. the `city_1` fallback) remains open and is now more clearly scoped: only 7-city results are on
a true holdout; both 2-city and 3-city results in this entire document are `city_1`-fallback,
in-distribution evaluations.

## 30. First real test of the newly-decoupled `--disable_neighbor_attention` flag: mean-pooling is
    actively worse than using no neighbor info at all, on one seed

**2026-08-15.** Until today, `--disable_head_fix` controlled two unrelated things at once: the
aggregation-time choice (masked-head weighted average vs. naive uniform averaging) *and* the
network-forward-time choice (`NeighborAttentionQNetwork`'s masked attention over `neighbor_obs`
vs. simple masked mean-pooling) — a naming collision, not a deliberate coupling, confounding every
past masked-head ablation (§9-§12, §20, §23) with an attention-vs-pooling comparison nobody
intended to run. Split into two independent flags in the working tree this session (not yet
committed as of this writeup): `--disable_head_fix` (aggregation-only) and
`--disable_neighbor_attention` (network-forward-only, threaded through
`ParallelFederatedServer.neighbor_attention` / `_client_worker`). This section is the first run
that actually exercises `--disable_neighbor_attention` as an independent knob.

**Setup:** `environments_c1_4` (2-city: `city_1`+`city_4`), `--dueling --n_step 3`, `fedavg`,
single seed (3), 20 rounds each, via `analyse/run_concurrent_batch.sh` (`MAX_CONCURRENT=2`) at
`results/neighbor_ablation_2city.log`. Three trained variants plus two rule-based baselines added
for reference (`--baseline_controller`, default eval seed 12345, single deterministic episode
each — a quick consistency check against §29's proper 5-seed numbers, not a new baseline
measurement):

| variant | comm condition | network | final-round reward | best-round reward | across-round mean |
|---|---|---|---:|---:|---:|
| A1 `max_pressure` | n/a (rule-based) | n/a | -236.27 (single eval) | — | — |
| A2 `fixed_time` | n/a (rule-based) | n/a | -469.03 (single eval) | — | — |
| B `no_neighbor` | fully isolated (`p_isolate=1.0`) | attention (unused — no neighbor_obs ever arrives) | -3030.75 (r20) | **-30.69 (r6)** | -2834.90 |
| C `clean_attention` | clean (`p_link=p_isolate=p_hop_cutoff=0`) | attention | **-83.32 (r20)** | **-5.60 (r12)** | **-1182.42** |
| D `clean_pooling` | clean (same as C) | `--disable_neighbor_attention` (mean-pool) | -3911.75 (r20) | -836.87 (r7) | -3364.11 |

A1/A2 line up closely with §29's proper 5-seed baselines on this same `city_1`-fallback holdout
(`max_pressure` -240.698±25.784, `fixed_time` -472.400±70.311) — both single-eval numbers land
well within 1 std of the 5-seed means, a good sanity check that this batch's eval setup is
consistent with §29's.

**C (clean comm, attention on) is the only trained variant that beats both rule-based baselines
outright**, on final-round, best-round, and across-round mean — the first time in this project a
trained-DQN configuration has cleared that bar on *every* one of those measures rather than just
best-round (cf. §21/§29's "peak-competitive, average-not" pattern for the standard-comm-dropout
config). Clean communication plus intact attention looks like it removes a real source of the
DQN's baseline-losing problem, at least at 2-city scale, one seed.

**D (mean-pooling, otherwise identical to C) is not just worse than C — it's worse than B
(no neighbor info at all).** D's best round (-836.87) is the single worst best-round of any
trained variant here, and worse than both rule-based baselines; B's best round (-30.69), despite
having *zero* neighbor information reaching the network all run, beats both baselines and is
within 6x of C's best round. This is not "neighbor info doesn't matter" — it's a specific claim
that this codebase's mean-pooling fallback path actively hurts relative to ignoring neighbors
entirely, at least on this seed. If this holds up, it reframes the whole masked-head-ablation
history (§9-§12, §20, §23): those results were measuring attention-vs-pooling noise on top of
whatever real aggregation-fix signal existed, not aggregation alone.

**B's best round beating both baselines despite zero neighbor info is itself the well-documented
round-to-round volatility (§3, §12, §28), not evidence that neighbor info is unnecessary** — B's
own final round (-3030.75) is close to its worst, a ~100x swing from its round-6 peak within the
same single run. Read B's result as "this run happened to hit a great round," not as a stable
own-obs-only capability.

**Caveats — this is one seed, not a validated result:**
1. All three trained variants are a single seed (3). Given the volatility documented throughout
   this file, none of the final/best/mean numbers above should be treated as more than a
   directional lead until repeated across seeds — especially D's "worse than no-neighbor-info"
   claim, which is the most novel and most consequential-if-true finding here.
2. This depends on uncommitted code (`experiments/federated_training.py`,
   `federated/parallel_server.py` — the `--disable_head_fix`/`--disable_neighbor_attention` split).
   The fact that C and D produce visibly different training trajectories from the same starting
   config is itself a functional confirmation the split isn't a no-op, but the code should be
   committed and this ablation re-run post-commit before citing it as settled.
3. A1/A2 are single-episode/single-seed reference points, included only as a sanity check against
   §29's real baseline numbers, not as a replacement for them.

**Next step, not yet run:** repeat B/C/D across 5 seeds before drawing conclusions about
attention-vs-pooling as a structural effect — this is exactly the kind of one-seed pattern (cf.
§11 "clean win" → §12 "2 more seeds break the story") that has previously reversed on more data in
this project.

## 31. §30's 5-seed follow-up: the single-seed story doesn't replicate — no clean win for C, no
    clean loss for D, B/C/D are statistically indistinguishable from each other

> **⚠ ADDITIONAL CAVEAT FROM §43 (2026-08-18):** independent of this section's own multi-seed
> correction to §30, every B/C/D number here was also measured in-distribution on `city_1`, not
> the true `city_5_holdout` (same issue as §21/§29). §43 showed that gap is large enough to flip
> conclusions on its own. Nothing here has been re-checked with `--pad_to_true_holdout` yet.

**2026-08-16.** Repeated B/C/D (2-city, `environments_c1_4`, `--dueling --n_step 3`, `fedavg`)
across seeds 1, 2, 4, 5 (seed 3 already had from §30), via `analyse/run_concurrent_batch.sh`
(`MAX_CONCURRENT=3`, 12 jobs, `results/neighbor_ablation_2city_multiseed.log`). One real
complication mid-run: an ~8.5-hour wall-clock stall on the first 3 concurrent jobs (round 12 to
round 13 of `C_clean_attention_s1`, and correspondingly `D_clean_pooling_s1`/`B_no_neighbor_s2`
running alongside it) — no CPU/IO activity during the gap, clean resume afterward, exit=0 on every
job. Signature matches the Windows host sleeping and freezing the WSL2 VM along with it, not a
training bug; all 12 jobs completed without errors once the host stayed awake.

**5-seed results (round-number-keyed parsing, robust to the log-interleaving line corruption noted
in §30):**

| variant | final-round (mean±std, 5 seeds) | best-round (mean±std, 5 seeds) | across-round mean (mean±std) |
|---|---:|---:|---:|
| B `no_neighbor` | -1856.88 ± 1581.51 | -257.25 ± 317.60 | -2783.49 ± 755.30 |
| C `clean_attention` | -1740.88 ± 2334.53 | **-124.40 ± 252.51** | **-1952.84 ± 682.68** |
| D `clean_pooling` | **-826.69 ± 1724.78** | -194.00 ± 359.62 | -2784.58 ± 486.94 |

Reference, §29's 5-seed baselines on the same `city_1`-fallback holdout: `fixed_time` -472.400 ±
70.311, `max_pressure` -240.698 ± 25.784.

**Per-seed breakdown (best-round, the metric §30 leaned on most):**

| seed | B best | C best | D best |
|---|---:|---:|---:|
| 1 | -677.89 (r8) | -17.14 (r20) | -19.58 (r20) |
| 2 | -31.30 (r20) | -8.70 (r10) | -49.09 (r20) |
| 3 | -30.69 (r6) | -5.60 (r12) | -836.87 (r7) |
| 4 | -24.55 (r6) | -14.54 (r11) | -43.87 (r7) |
| 5 | -521.83 (r15) | -576.03 (r4) | -20.57 (r19) |

**|diff|/SE against §29's baselines** (this project's bar for a real, non-noise signal is ≥2):

| comparison | vs `fixed_time` | vs `max_pressure` |
|---|---:|---:|
| B final-round mean | 1.96 | **2.28 (B significantly *worse*)** |
| C final-round mean | 1.21 | 1.44 |
| D final-round mean | 0.46 | 0.76 |
| B best-round mean | 1.48 | 0.12 |
| C best-round mean | **2.97 (C significantly *better*)** | 1.02 |
| D best-round mean | 1.70 | 0.29 |

**Pairwise B/C/D on best-round: all |diff|/SE ≤ 0.73** (B-vs-D 0.29, C-vs-D 0.35, C-vs-B 0.73) —
no statistically distinguishable difference between any two of the three trained variants.

**§30's two headline claims do not replicate:**
1. *"C beats both rule-based baselines on every measure"* — false at 5 seeds. C only clears the
   significance bar against `fixed_time`, and only on best-round (2.97). Against `max_pressure` —
   the stronger baseline — C is not significantly different on any of final-round, best-round, or
   across-round mean. Seeds 2 and 5 crashed hard on C's final round (-4089.59, -4496.80), pulling
   the final-round mean and std to roughly the same bad territory as B and D; seed 3 (§30's only
   data point) was the best of the five seeds on every measure, not a representative one.
2. *"D (mean-pooling) is worse than B (no neighbor info), the most novel/consequential finding"* —
   false at 5 seeds. D-vs-B on best-round is |diff|/SE=0.29, indistinguishable from noise. D's
   seed-3 result (best round -836.87, the worst of any cell in this whole table) was itself the
   outlier among D's 5 seeds — every other D seed's best round is between -19.58 and -49.87,
   competitive with or better than C and B on the same seeds. One bad seed, not a structural
   pooling-vs-attention effect.

**What does hold up:** C's across-round mean (-1952.84) and best-round mean (-124.40) are still the
best of the three trained variants numerically, and the one clean significant result in this batch
(C beats `fixed_time` on best-round, 2.97) is a real, if partial, signal that clean communication
plus intact attention has some peak-performance edge — just not the sweeping "beats everything"
result §30 reported from one seed. **B also produced one clean significant result, in the opposite
direction**: B's final-round mean is significantly worse than `max_pressure` (2.28) — full comm
isolation reliably fails to recover a good policy by round 20, even though (per the per-seed table)
it can still hit a strong best-round in 3 of 5 seeds.

**Reframes item 8 in "Open questions" below and the reuse-caution this doc has flagged before
(§11→§12 is the standing precedent): a single seed's ablation result — however clean-looking, and
however good the mechanistic story sounds — is not evidence on its own in this project.** The
`--disable_head_fix`/`--disable_neighbor_attention` code split itself is still confirmed working
(C and D produce visibly different, seed-varying trajectories from the same starting config), that
part of §30 stands; it's the *directional conclusion* about attention vs. pooling that doesn't.

**Not yet done:** the same check at 3-city/7-city scale — deprioritized given how much the 2-city
signal weakened here; probably not worth running before deciding whether this line of investigation
is worth further compute at all.

**Where this data lives (§30 and §31 combined, 17 runs total):** batch-runner logs at
`results/neighbor_ablation_2city.log` (seed 3 + the two rule-based baselines, all four run via
`--baseline_controller`/single seed) and `results/neighbor_ablation_2city_multiseed.log` (seeds
1/2/4/5, 12 runs). Each run's own `run_dir/federated_history.json` + `run_dir/training.log` is the
underlying source for every number in both sections' tables — the batch log is a tag-prefixed
merge of all concurrent runs' stdout, `run_dir` is where each individual run's own untangled
checkpoints and history live:

| tag | seed | run_dir |
|---|---:|---|
| `A1_max_pressure` | n/a (rule-based) | `results/run_2026_08_15-22_44_28_160971` |
| `A2_fixed_time` | n/a (rule-based) | `results/run_2026_08_15-22_44_30_161054` |
| `B_no_neighbor` | 3 | `results/run_2026_08_15-20_09_49_128043` |
| `C_clean_attention` | 3 | `results/run_2026_08_15-20_09_49_128045` |
| `D_clean_pooling` | 3 | `results/run_2026_08_15-21_10_10_138403` |
| `B_no_neighbor_s1` | 1 | `results/run_2026_08_16-00_00_56_180856` |
| `C_clean_attention_s1` | 1 | `results/run_2026_08_16-00_00_56_180857` |
| `D_clean_pooling_s1` | 1 | `results/run_2026_08_16-00_00_56_180862` |
| `B_no_neighbor_s2` | 2 | `results/run_2026_08_16-01_23_34_201543` |
| `C_clean_attention_s2` | 2 | `results/run_2026_08_16-10_28_19_212398` |
| `D_clean_pooling_s2` | 2 | `results/run_2026_08_16-11_00_32_224372` |
| `B_no_neighbor_s4` | 4 | `results/run_2026_08_16-12_13_56_245104` |
| `C_clean_attention_s4` | 4 | `results/run_2026_08_16-12_46_21_256622` |
| `D_clean_pooling_s4` | 4 | `results/run_2026_08_16-12_47_15_257777` |
| `B_no_neighbor_s5` | 5 | `results/run_2026_08_16-14_32_20_287009` |
| `C_clean_attention_s5` | 5 | `results/run_2026_08_16-14_34_51_287841` |
| `D_clean_pooling_s5` | 5 | `results/run_2026_08_16-15_01_38_293963` |

All 17 `run_dir`s are currently untracked local output (`results/` is not committed) — they exist
only on this machine as of this writeup; the tables in §30/§31 are the durable record if the
directories are ever cleaned up.

## 32. §28's weight-divergence/gradient-conflict diagnostic, finally run: negative result — simple
    weight-space metrics don't predict the round-to-round reward swings

**2026-08-16.** §28 flagged "diagnose *why* federated aggregation destabilizes a shared policy
(e.g. per-round weight-divergence/gradient-conflict measurements across cities)" as the
recommended next step, ahead of guessing at more hyperparameters. Built `diagnostics/
weight_divergence.py` (new, reusable — takes any `run_dir` and two city names) and ran it against
checkpoints already on disk from §30/§31's runs (no new training needed — every round's
per-client and global `.pth` are saved by `parallel_server.py` regardless of this ablation).

**Method, extending §11's precedent (which measured per-row Q-head delta magnitude between
fix_on/fix_off) to whole-network and to cross-city *direction*, not just magnitude:** for each
round r, `delta_city = flatten(client_round_r) - flatten(global_round_(r-1))` for both cities,
then `||delta_city_1||`, `||delta_city_4||`, and `cos_sim(delta_city_1, delta_city_4)` (negative =
the two cities' updates pull the shared model in different directions that round — direct evidence
of the aggregation "dilution/conflict" §26/§28 hypothesized but never measured directly). Correlated
against that round's actual reward change (`eval_reward[r] - eval_reward[r-1]`), on 3 runs (19
rounds each) spanning both a crash-prone seed and a comparatively stable one:

| run | mean cos_sim (whole-net) | corr(cos_sim, d_reward) | corr(max_client_norm, \|d_reward\|) |
|---|---:|---:|---:|
| `C_clean_attention_s2` (late crash, round 20: -2732) | -0.077 (18/19 rounds negative) | -0.224 | -0.424 |
| `C_clean_attention_s1` (comparatively stable) | -0.082 (18/19 rounds negative) | -0.138 | -0.455 |
| `C_clean_attention` seed3 (§30's original) | -0.062 (16/19 rounds negative) | -0.051 | +0.108 |

**No reproducible predictive signal.** Correlations are weak (|r|<0.45) and, critically, **flip
sign across runs** for `max_client_norm` (-0.424, -0.455, **+0.108**) — the opposite of a
consistent "bigger/more-conflicting update this round → worse reward this round" story. Restricting
to just the dueling output heads (`advantage_head`+`value_head`, the layer §11 found the real
effect in for the masked-head question) doesn't recover a signal either — correlations stay weak
and sign-flip the same way (`cos_sim` vs `d_reward`: +0.140, -0.223, +0.031 across the same three
runs).

**One real, if secondary, structural finding survives:** whole-network cross-city cosine similarity
is consistently mildly negative (mean -0.06 to -0.08, negative in 16-18 of 19 rounds in every run
tested) — `city_1` and `city_4`'s updates are persistently, mildly opposed, not aligned, as a
constant background feature of this 2-city federation. Restricted to just the output heads, that
conflict mostly disappears (mean -0.02 to +0.05) — **the cross-city tension concentrates in the
shared backbone (attention + encoder layers used identically by both cities' different traffic
patterns), not in the task-specific output head.** This is real and consistent across all three
runs, but it's a constant, not a crash predictor: it doesn't spike before a bad round or relax
before a good one, so it explains *that* the cities are in tension, not *when* that tension turns
into a reward collapse.

**Reading:** this rules out the most obvious next hypothesis rather than confirming it. The
instability documented since §3 is not visible as an unusual weight-space event in the round that
precedes it — whatever drives a good round into a catastrophic one isn't "the clients disagreed
more than usual" or "the aggregated model moved further than usual" at the level of raw parameter
deltas. That pushes the likely mechanism toward something downstream of the weights themselves:
e.g. a small, unremarkable weight change flipping the greedy action at one or two pivotal
intersections/states (where SUMO's traffic dynamics could amplify a tiny policy change into a large
queue/waiting-time cascade), or eval-episode noise itself (few episodes, single SUMO seed per
round) rather than a genuine policy regression at all. Neither is tested here. **Caveat:** 19
autocorrelated samples per run is a small, non-independent sample for a correlation claim — the
sign-flipping across just 3 runs is itself the main evidence (a real effect should show *some*
directional consistency), not a formal power calculation. `diagnostics/weight_divergence.py` is
reusable if a future session wants to extend this to more runs/seeds or a different key filter.

## 33. §32's hypothesis (b) tested and rejected: the crashes are real, reproducible policy
    failures, not eval noise — they survive 6x more episodes almost unchanged

**2026-08-16.** §32 flagged eval-episode/SUMO-seed noise as the cheaper of two remaining
hypotheses to check. Built `diagnostics/reeval_checkpoint.py` (new, reusable — loads any
`global_round_NNN.pth` into a fresh `DQNAgent` and re-runs the same `HoldoutEvaluator` pipeline a
real training run uses, just with more episodes) and re-evaluated three checkpoints from
`C_clean_attention_s2` (§30/§31's run with the clearest late-run crash) at 30 episodes instead of
training's default 5 — 30 distinct SUMO seeds (`eval_seed_base + episode_index`) instead of 5:

| round | original (5 ep) | re-eval mean (30 ep) | re-eval std | episode pattern | verdict |
|---|---:|---:|---:|---|---|
| 10 ("good") | -8.70 | -42.16 | 188.17 | 29/30 excellent (-51 to +5), 1/30 catastrophic (-1036.76) | real good policy, one rare tail-risk episode |
| 16 ("crashed") | -3470.15 | -3389.13 | 672.84 | 1/30 good (-101.02), 29/30 bad (-2900 to -4189) | **real regression, survives averaging almost unchanged** |
| 20 ("crashed", the worst) | -4089.59 | -4094.58 | 301.45 | 0/30 good, all 30/30 uniformly bad (-3350 to -4677, tight) | **real, robustly consistent policy collapse** |

**Hypothesis (b) is rejected.** If the training-time crashes were 5-episode sampling flukes, more
episodes/seeds should have pulled rounds 16 and 20 back toward round-10-like numbers. Instead both
reproduce their original bad reward almost exactly (-3470→-3389, -4089→-4095) with 6x the sample
size — round 20 especially, where every single one of 30 different SUMO seeds lands in a narrow
bad band (std only 301, the tightest of the three). These are genuine policy failures, not
measurement artifacts.

**Secondary finding, not previously visible from 5-episode evals:** even round 10's *good* policy
has a real tail-risk failure mode — 1 in 30 seeds still produces a -1036 catastrophe despite 29
excellent episodes. The training-time 5-episode eval was likely just lucky not to sample it (or
similar rare bad seeds) in most rounds; this is a real, if rare, robustness gap in even the
best-performing checkpoints, and 5-episode training-time evals systematically under-sample it.

**Narrows the open mechanism question from §32 to hypothesis (a) alone** (a small weight change
flipping the greedy action at a handful of pivotal intersections/states, amplified by SUMO's
traffic dynamics into a large, durable queue/waiting-time regime) — or some other still-untested
weight/policy-level mechanism, but specifically *not* eval measurement noise. A natural next check
(not done here): compare round 16/20's action distributions (already logged per-episode by the
evaluator) against round 10's to see whether the bad rounds show a qualitatively different
(narrower, more degenerate) policy at specific intersections, extending §26's "not a collapsed
policy" mechanism dig — done there for a different run/roster (7-city) and not yet checked on this
2-city case. `diagnostics/reeval_checkpoint.py` is reusable for that or any other checkpoint
re-evaluation.

## 34. §33's action-flip hypothesis (a), tested via Q-gap: crashed rounds show a genuinely
    degenerate, near seed-independent policy — and it's confidence, not uncertainty, that's the
    signature of the failure

**2026-08-16.** User's question prompted this: is pure-argmax ("greedy") action selection fragile
when the top-2 Q-values are close, and would a softmax-style tie-break help? This maps directly
onto the Q-gap diagnostic the evaluator already computes (`|Q(top1)-Q(top2)|` per intersection per
episode, the same metric `diagnostics/q_gap_trend.py` was originally built around) — extended
`diagnostics/reeval_checkpoint.py` to surface it per-episode alongside reward, and re-ran the same
three checkpoints from §33 (round 10 "good", round 16 "crashed, one escape", round 20 "worst
crash", 30 episodes each = 30 different SUMO seeds per checkpoint).

**Round 16 is a smoking gun for a genuinely degenerate policy, not an eval-noise or tie-break
artifact:** 18 of its 30 episodes produced the *identical* reward, -3421.65 to two decimal places,
across 30 *different* SUMO seeds. A policy actually responding to different randomized traffic
cannot produce byte-identical outcomes across different seeds — this is direct evidence the
network locked into a fixed action sequence that ignores its own (seed-varying) observations most
of the time. Round 20 shows the same signature, weaker: 13/30 episodes identical (-4079.94).

**Q-gap correlates strongly with this — but in the opposite direction from the hypothesis under
test:**

| checkpoint | mean_gap range | corr(mean_gap, reward) | corr(min_gap, reward) | identical-reward episodes |
|---|---|---:|---:|---|
| round 10 (good) | 0.196-0.265 | -0.511 | -0.389 | 0/30 (all 30 distinct) |
| round 16 (crashed, 1 escape) | 0.145-0.990 | -0.565 | **-0.884** | 18/30 at -3421.65 |
| round 20 (worst crash) | 0.859-1.393 (uniformly high) | +0.360 | -0.060 | 13/30 at -4079.94 |

Within round 16 — the one checkpoint whose episodes actually span a wide gap range (0.14 to 0.99)
— **higher confidence (bigger gap) predicts worse reward, and the rare low-gap episodes are the
ones that escape the bad loop** (episode 11: gap 0.145, reward -101.02, the best result in the
whole run). Round 20 shows no informative variation to test against: every one of its 30 episodes
sits in the high-gap band (no escape valve sampled at all), consistent with a more completely
locked-in failure. Round 10's healthy policy has no degenerate repeats and stays in a narrow,
comparatively low-gap band throughout (0.20-0.27) — a different, more responsive regime.

**Reading:** not "near-ties cause fragile flip-flopping" (the hypothesis under test) but close to
the inverse — **the network gets *confidently* locked into a bad, repeating action loop, and
moments of relative uncertainty are what let it escape.** This is a genuinely new mechanism finding
for §32/§33's open question, more specific than "action-flip amplified by SUMO dynamics": it's not
that any small weight perturbation flips a coin-toss decision, it's that the aggregated policy can
collapse into ignoring its own inputs and repeating one confident, wrong action regardless of
traffic state. This doesn't contradict §26 (which found "not a collapsed/degenerate policy" on a
7-city run) — different roster, different run; the two findings just haven't been reconciled and
may reflect a roster-size-dependent difference in how the instability manifests.

**Practical implication for beating the rule-based baselines (ties back to the earlier "how do we
raise reward" question):** the fix implied here is close to what was originally proposed (softmax
tie-breaking) but for a different reason — not to arbitrate close calls more carefully, but to give
a confidently-locked-in-bad policy an escape hatch. Softmax or light epsilon-greedy action
selection at eval/deployment time, instead of pure argmax, is a concrete, cheap, untested next
experiment: re-run `diagnostics/reeval_checkpoint.py`-style evaluation on round 16's checkpoint
with stochastic instead of greedy action selection and see whether it reliably avoids the -3421.65
attractor. Not yet implemented — `HoldoutEvaluator._policy_action`'s `"trained"` branch currently
hardcodes `model.act(obs, explore=False)` (federated/evaluator.py:132), so this would need either a
temporary explore=True/temperature-based variant or a new policy_name branch.

## 35. Literature/tooling check: how does this project's reward, loss, and action-selection compare
    to RESCO (the benchmark its own city configs are drawn from) and the standard SOTA baselines?

**2026-08-16.** Not an experimental result from this repo — a sourced comparison against external
code/papers, prompted by §34's finding and the standing "how do we beat the rule-based baselines"
question. This project's `environments/*` city configs are literally RESCO's benchmark maps
(cologne3, ingolstadt7, grid4x4, arterial4x4 — see CLAUDE.md), so RESCO
(`github.com/Pi-Star-Lab/RESCO`, NeurIPS 2021 Datasets & Benchmarks) is the most direct comparison
available, fetched and read directly (not from memory) for this write-up. CoLight and PressLight
are well-established published baselines cited from prior knowledge, not re-verified against
source here.

**Reward function — this project trains against a reward RESCO doesn't even offer, and never tries
the one the literature argues is best-motivated.** This project uses `sumo_rl`'s default
`diff-waiting-time` (change in accumulated per-lane waiting time between consecutive steps, /100 —
inherited unchanged from the upstream `sumo-rl` package; no city config overrides `reward_fn`).
RESCO's `mdp_options/rewards.py` offers a different menu: `wait` (raw negative total wait, not
differenced), `wait_norm` (same, clipped to ±4 after /224 — RESCO's own defensive scaling, in the
same spirit as this project's `reward_clip=10.0`), `pressure` (entering-queued minus
exiting-queued — the reward MPLight actually trains against), `phase_queue`, `coslight` (a weighted
combination), and `oracle_delay` (privileged full-network vehicle time-loss, not realistic for
deployment). **PressLight (Wei et al., KDD'19) and MPLight both train against the `pressure`
reward specifically because it's provably connected to max-pressure control theory** — pressure-
based reward is argued in the literature to correlate with throughput maximization in a way
delta-waiting-time isn't. This project already has `pressure`/`max_pressure` wired in as a
*rule-based eval baseline controller* (`--baseline_controller max_pressure`) but has never used it
as the *training reward* for the DQN. That's a concrete, cheap, untested experiment: swap
`reward_fn` to a pressure-style signal (or add `sumo_rl`'s built-in `pressure`/`_pressure_reward`,
already implemented in `sumo_rl/environment/traffic_signal.py`) and see whether it changes the
crash dynamics documented in §3-§34, not just final performance.

**Action selection — this project's pure-argmax-at-eval convention is the field standard, not a
project-specific choice.** RESCO's PFRL-based `DQNAgent` (used by both IDQN and MPLight) uses
`LinearDecayEpsilonGreedy` during training and falls straight to `batch_argmax` (pure greedy) once
`self.training` is `False` (`resco_benchmark/agents/action_value/pfrl_dqn.py`) — exactly this
project's train-with-epsilon / eval-with-argmax split. **This means §34's "confidently locked into
a bad repeating action" failure mode is a real vulnerability of the standard convention shared
across this whole line of work, not a quirk of this codebase** — and a softmax/stochastic
eval-time policy (§34's proposed next step) would be a genuine departure from the field standard,
not "catching up" to something RESCO/MPLight/IDQN already do differently.

**Loss function — same family (Huber/TD), different optimizer for a documented reason.** RESCO's
`DQNAgent` uses PFRL's standard `DQN` class (Huber/smooth-L1 TD loss, PFRL's default) with plain
`torch.optim.Adam`. This project also uses Huber loss (already noted in CLAUDE.md's Phase 0 audit)
but uses `AdamW` instead of Adam — not an oversight, a deliberate fix from earlier in this project
(commit `dfadab5`) for a specific bug where plain Adam's weight-decay term slowly decayed masked-out
(never-gradient-touched) Q-head rows toward zero. Same loss family as the standard tooling; the
optimizer choice is a project-specific, tested correction, not a divergence from convention.

**Coordination architecture — this project is a genuine hybrid, not a reproduction of any one
baseline, and its central premise (cross-*city* weight sharing) has no direct RESCO/CoLight
analog.** RESCO's `IDQN` is fully independent per-intersection agents with zero sharing (closest
analog in this project: `--no_federation` combined with `--disable_neighbor_attention`). RESCO's
`MPLight` is one shared network *within a city* using the FRAP architecture (explicit phase-pair
competition embeddings, heterogeneous per-signal action spaces handled via `pair_to_act_map`/
`reverse_valid` index remapping). CoLight (Wei et al., CIKM'19 — not in RESCO's default agent set,
but the standard neighbor-attention baseline in the field) uses an index-free graph attention
network shared across intersections *within a city*, architecturally the closest published relative
to this project's own `NeighborAttentionQNetwork`. **None of RESCO's algorithms, MPLight, or
CoLight share one policy's weights *across different cities/maps*** — RESCO evaluates each
algorithm separately per scenario (Cologne, Ingolstadt, Grid4x4, ...), it does not do cross-map
federation. This project's actual central premise — one shared foundation-model policy federated
across topologically-different cities, with `action_mask`/`neighbor_mask` (not FRAP's phase-pair
structure) as the topology-generalization mechanism — has no direct equivalent in any of the three
comparisons above. The instability this whole document has been chasing since §3 is, in that sense,
a cost of doing something none of these established baselines attempt.

**Sources:** [RESCO GitHub](https://github.com/Pi-Star-Lab/RESCO), specifically
[`mdp_options/rewards.py`](https://github.com/Pi-Star-Lab/RESCO/blob/main/resco_benchmark/mdp_options/rewards.py)
and [`agents/action_value/pfrl_dqn.py`](https://github.com/Pi-Star-Lab/RESCO/blob/main/resco_benchmark/agents/action_value/pfrl_dqn.py)
(fetched and read directly, 2026-08-16); RESCO paper (Ault & Sharon, NeurIPS 2021 Datasets &
Benchmarks); PressLight (Wei et al., KDD 2019); CoLight (Wei et al., CIKM 2019, arXiv:1905.05717).

## 36. §35's experiment (b), softmax eval on crashed checkpoints: a good policy is reachable from
    the exact same weights — pure argmax just never finds it

**2026-08-16.** Tested §34/§35's proposed fix directly: added `--temperature T` to
`diagnostics/reeval_checkpoint.py` (a `SoftmaxPolicy` wrapper around the loaded agent, sampling
`softmax(Q/T)` over valid actions instead of pure argmax at eval time, non-invasive — production
`federated/evaluator.py` untouched). Ran at `T=0.2` on the same two crashed checkpoints from
§33/§34 (round 16, round 20), 30 episodes each, same seeds as the pure-argmax baseline.

| checkpoint | pure argmax (§33/§34) | softmax T=0.2 | escaped episodes (reward > -1000) |
|---|---:|---:|---|
| round 16 | mean -3389.13, std 672.84, 0/30 near-optimal | mean -3191.23, std 532.44 | 0/30 — modest, uniform improvement, no true escapes |
| round 20 | mean -4094.58, std 301.45, **0/30** near-optimal (fully locked) | mean -4018.42, std **2004.51** | **6/30 (20%)**, rewards -36 to -857 — matching C's best-known results |

**Round 20 is the headline result: a genuinely good policy is reachable from the exact same
weights that produce a uniformly catastrophic outcome under pure argmax.** Under greedy action
selection this checkpoint never once escaped the bad regime in 30 different SUMO seeds (§33).
Under softmax at the same temperature, 6 of 30 episodes land in the -36 to -104 range — on par
with this project's best-known trained results anywhere in this document (cf. §30's C best-round
-5.60). This is direct, positive confirmation of §34's diagnosis: the "crash" is the policy
confidently walking a bad deterministic path, not an inability to do well from these weights.

**But softmax is not a clean fix — it trades a lower floor for occasional escapes, roughly a wash
on the mean.** Round 20's *non-escaped* episodes got worse under softmax than under pure argmax
(-4974.04 mean vs -4094.58), because perturbing away from the locked bad trajectory without any
guidance mostly still lands in a different bad outcome, occasionally a much worse one — net effect
on the overall mean is small (-4018 vs -4095, not a reliable win). Round 16 shows a smaller,
more uniform gain (better mean, similar floor, no true escapes) — the same intervention doesn't
generalize identically to both checkpoints, plausibly because round 16's Q-gaps were already more
varied under pure argmax (§34) while round 20's were uniformly high (less "give" for a fixed
temperature to work with).

**Reading and next steps:** this is genuine evidence that the failure is a policy/inference-time
issue superimposed on otherwise-servicable weights, not (only) a training-data/weight-quality
problem — reinforcing §32's finding that weight-space metrics don't explain the crashes, and
sharpening §34's mechanism. Practical directions this opens, none tried yet: (1) multi-sample
eval/deployment — draw N stochastic rollouts and keep the best one via a cheap simulator check,
which would capture round 20's 20% escape rate without paying for the worse floor on the other 80%;
(2) temperature tuning/annealing rather than one fixed T; (3) most structurally interesting — since
epsilon has already decayed to ~0.05 by round 16-20 in this training schedule, the fact that a good
branch exists but the deterministic policy walks past it raises the question of whether training
itself has enough exploration noise late in the schedule to find and consolidate onto that branch,
which would tie this finding back into §28's still-unresolved "why does aggregation regress past
round 20" question rather than treating it as purely an eval-time fix.

## 37. §35's experiment (a) pilot result: pressure reward looks worse than `diff-waiting-time` —
    but `reward_clip=10.0` is hardcoded and almost certainly destroys most of pressure's signal

**2026-08-16/17.** `environments_c1_4_pressure/` pilot finished (2-city, seed 3, `--dueling
--n_step 3`, `fedavg`, 20 rounds, `run_2026_08_16-23_27_18_433878`), same everything as §30's
`C_clean_attention` seed 3 except `reward_fn: pressure` instead of the project default
`diff-waiting-time`.

| metric (`waiting_time`, reward-fn-agnostic — comparable across runs) | diff-waiting-time (§30 seed3) | pressure (this pilot) |
|---|---:|---:|
| best round | 3.20s (round 17) | 656.60s (round 15) |
| worst round | 2303.80s (round 1) | 2713.23s (round 1) |
| mean across 20 rounds | 571.1s (std 798.4) | 1836.6s (std 585.9) |
| final round (20) | 12.57s | 1089.41s |

**The pressure run never approaches a good policy at all — not even once in 20 rounds** (best
waiting_time 656.60s vs. diff-waiting-time's 3.20s, a >200x gap at each run's own best). It's also
*more* stable round-to-round (std 585.9 vs 798.4) — but stably bad, not stably good; no crash
dynamic, no escape either, just flat mediocrity the whole run (own reward trajectory: mean
-39405.6, std only 1715.1, never gets close to whatever "good" looks like on pressure's own scale).

**This is very likely explained by the confound flagged when the pilot was launched, not a genuine
verdict on pressure reward.** `DQNAgent.reward_clip` defaults to 10.0 (`agents/dqn.py:116`) and is
**not exposed as a CLI flag anywhere in `experiments/federated_training.py`** — confirmed by
grepping the whole training entry point, zero references outside `agents/dqn.py` itself. Every
training-time reward, regardless of `reward_fn`, gets hard-clipped to ±10 before it ever reaches
the replay buffer or a TD target (`agents/dqn.py:353-359`). `diff-waiting-time` is already
scaled (divided by 100 inside `_diff_waiting_time_reward`) to roughly fit this range by design.
Raw `pressure` (`entering_queued - exiting_queued`, unscaled vehicle counts) is not — this pilot's
round-1 unclipped *episode total* was -41482, meaning individual-tick pressure values are very
plausibly saturating the ±10 clip on nearly every tick, throughout training. If so, the network was
trained on an almost-binary "clipped high/low" signal that carries far less information than real
pressure differences do, which would fully explain uniformly-bad-but-stable performance without
saying anything about whether pressure itself is a worse reward design.

**Not a fair test as run. Two ways to fix it, neither done yet:** (1) add a `--reward_clip` CLIflag
so it can be set proportional to pressure's actual scale for this experiment (quick, but changes a
currently-hardcoded value everywhere it's threaded, worth checking nothing else assumes 10.0), or
(2) follow RESCO's own pattern (§35 — their `wait_norm` divides raw wait by 224 and clips to ±4
specifically so a differently-scaled reward still fits the same range) and add a `pressure_norm`-
style reward function that pre-scales pressure into roughly `diff-waiting-time`'s natural range
before it ever hits the existing clip, no CLI/agent changes needed. (2) is probably the smaller,
safer change. **Don't treat this pilot as a verdict on the pressure-reward hypothesis from §35 —
rerun with one of these fixes before concluding anything either way.**

## 38. §37's fix applied: `pressure_norm` pilot rerun properly-scaled — still doesn't beat
    `diff-waiting-time`, and shows the same degenerate-lock-in signature from §34

**2026-08-17.** Reran the §37 pilot with the fix: `pressure_norm` (new reward function,
`sumo_rl/environment/traffic_signal.py`, `clip(get_pressure()/10, -5, 5)`) instead of raw
`pressure`. Confirmed empirically before launching that this keeps the signal well inside both the
new internal clip (hit 0.1% of ticks) and `DQNAgent`'s existing `reward_clip=10.0` (hit 0% of
ticks) — the saturation problem from §37 is fixed. Same setup otherwise: 2-city, seed 3, `--dueling
--n_step 3`, `fedavg`, 20 rounds (`run_2026_08_17-09_51_35_580341`).

| metric (`waiting_time`, comparable across reward functions) | diff-waiting-time (§30 seed3) | pressure (§37, unscaled) | pressure_norm (this pilot) |
|---|---:|---:|---:|
| best round | 3.20s | 656.60s | 472.61s |
| worst round | 2303.80s | 2713.23s | 2960.11s |
| mean across 20 rounds | 571.1s (std 798.4) | 1836.6s (std 585.9) | 1933.0s (std 701.8) |

**Fixing the clip saturation didn't fix the underlying result — pressure_norm still never gets
anywhere near `diff-waiting-time`'s best rounds** (472.61s vs 3.20s, still two orders of magnitude
apart), and is actually marginally *worse* on mean/worst than the broken §37 pilot was, well within
noise for a single seed. This rules out §37's specific confound as *the* explanation — the clip
fix changed the signal quality substantially (confirmed above) but not the outcome, which points
toward a real difference between the reward designs on this setup rather than an artifact of the
earlier scaling bug.

**A second, unplanned finding: pressure_norm's training shows the same degenerate-lock-in signature
§34 found in `diff-waiting-time`'s crashed rounds.** 6 of 20 rounds (2, 6, 7, 13, 15, 16) have
eval-episode reward std of ~0.0000 across the default 5 eval episodes (different SUMO seeds each,
same mechanism as §34) — the same byte-identical-across-seeds fingerprint of a policy that's
stopped responding to its own (seed-varying) observations. **This is evidence the lock-in mechanism
isn't specific to `diff-waiting-time` as a reward design** — it reproduces under a differently-
scaled, differently-shaped reward too, which weakens the case that reward redesign alone would fix
it and strengthens §28's original suspicion that the cause is in the federated
aggregation/training dynamics rather than the reward function.

**Caveats, same as everywhere else in this document: single seed, one run.** Seed 3 might just be
an unlucky seed for `pressure_norm` specifically — `diff-waiting-time`'s own single-seed history in
this document (§21) shows real seed-to-seed spread too. This pilot is a real, useful negative data
point (rules out §37's confound as *the* explanation), not a final verdict on the pressure-reward
hypothesis from §35; would need multi-seed validation before treating "pressure doesn't help" as
settled, same standard applied to every other intervention here.

## 39. Item 11(a)'s recovery-finetune test: a short burst of reset exploration reliably walks
    "locked" checkpoints out of the bad regime — the strongest positive result in this document

**2026-08-17.** Built `diagnostics/recovery_finetune.py` (new, reusable): loads a checkpoint's
*weights* into a fresh `DQNAgent` and continues training via a real `ParallelFederatedServer` for
a short burst, deliberately **not** using `--resume` — that path computes `init_steps_done =
completed_round × local_episodes × steps_per_ep` specifically so epsilon keeps decaying from where
it left off (already ~0.05 by round 16-20, the exact regime §34 found the lock-in in). This script
instead resets `init_steps_done=0`, so epsilon restarts at 1.0 and decays over a fresh schedule
sized to the short recovery run (`compute_eps_decay`, `federated/utils.py`), while the network
starts from the checkpoint's actual weights, not random init. Ran 5-round recovery bursts on the
same two crashed checkpoints from §33/§34/§36 (round 16, round 20 of `C_clean_attention_s2`), same
roster/config otherwise.

| checkpoint | recovery round 1 | round 2 | round 3 | round 4 | round 5 (end) |
|---|---:|---:|---:|---:|---:|
| round 16 (partially locked) | **-22.67** | -1007.08 | -3364.83 | -721.25 | **-124.44** |
| round 20 (fully locked, worst crash) | -4426.64 | -4437.18 | -4114.01 | -4078.38 | **-243.96** |

**Both recoveries end in a good state — round 20's especially, since under pure argmax (§33) that
checkpoint never escaped the bad regime in 30 different SUMO seeds, and under eval-time softmax
(§36) it only escaped in 6/30 episodes with the non-escaped episodes getting worse on average.**
Here, actual training (not just eval-time sampling) on top of the same starting weights needed 4
rounds stuck in the bad regime before breaking out, but broke out decisively by round 5
(-243.96, waiting_time 77.14s) — and because this is *training*, that's now the network's actual
weights, not one lucky rollout: the good behavior should persist rather than needing to be
re-sampled every episode the way §36's softmax fix did. Round 16 (the less severely locked
checkpoint) recovered almost immediately (round 1: -22.67, near this document's best results
anywhere) before dipping and recovering again, ending at -124.44.

**This is the strongest positive result in this document for actually fixing (not just explaining)
the crash dynamics** — stronger than §36's eval-time softmax patch, because it changes the
underlying weights rather than requiring stochastic action selection at every deployment step.
Reframes the practical recommendation from §36: rather than (or in addition to) a
multi-sample-and-select deployment strategy, a cheap post-hoc recovery pass — detect a
crashed/locked round via eval reward or the eval-episode-std~0 signature (§34/§38), then burn a
handful of extra rounds with epsilon reset — looks like a genuinely deployable fix for this
specific failure mode.

**Caveats, consistent with the standard applied throughout this document:** single seed, single
starting checkpoint each, 5-round bursts only — not yet multi-seed, not yet tested on other crashed
rounds/checkpoints, and the two recoveries' paths look different enough (round 16 escaping almost
immediately vs. round 20 needing 4 rounds first) that the "how long does recovery take" question
is not yet answered with any confidence. Also not yet tested: whether a *shorter* burst (e.g. 2-3
rounds) is enough on average, whether this generalizes to 3-city/7-city rosters, and whether
repeatedly relapsing into a locked state during a full run (not just once, near the end) would make
this an expensive whack-a-mole rather than a one-time fix. Item 11(b) (full training-time softmax
exploration swap, replacing epsilon-greedy for the whole schedule) is now lower-priority relative
to this — the cheap option worked well enough on both tested checkpoints that the more invasive
change may not be needed.

## 40. Relapse-risk check on §39's recovery: durable for the moderately-locked checkpoint, not
    durable for the fully-locked one — the fix isn't uniform

**2026-08-17.** Extended §39's 5-round recovery bursts to 15 rounds on the same two checkpoints
(round 16, round 20 of `C_clean_attention_s2`), same `diagnostics/recovery_finetune.py`, to test
whether a recovered good state holds once exploration decays back down, or relapses the way normal
training does throughout this document (§3, §12, §28).

| round | round 16 (moderately locked) | round 20 (fully locked, worst crash) |
|---|---:|---:|
| 1-5 | -211, -3021, -2265, -1734, -2172 | -3513, -998, -41, -817, -3755 |
| 6-10 | -219, **-16**, **-49**, **-11**, -497 | -159, -3690, -84, -3852, -253 |
| 11-15 | **-18**, **-17**, -188, -725, **-17** | -760, **-19**, -1482, **-4114**, -949 |
| rounds 6-15: good/bad split (>-500 vs ≤-500) | **9/10 good**, mean -175.7 | **4/10 good**, mean -1536.1 |

**Round 16 stabilizes durably — this is the clean positive case.** After the rocky first 5 rounds,
rounds 6-15 stay in a good regime almost the whole way (9 of 10 rounds better than -500, several
at or near this document's best results anywhere), with only one shallow dip (round 14, -724.50) —
nowhere near the -1700 to -3000 range of the initial crash. This looks like genuine convergence to
a good policy, not luck holding out.

**Round 20 never stabilizes — it keeps relapsing through round 15**, including a fresh crash to
-4114.05 at round 14, essentially as bad as anything seen anywhere in this checkpoint's history.
Good and bad rounds keep alternating with no visible trend toward settling (4/10 good in rounds
6-10 vs. rounds 11-15, no improvement). Extending the recovery burst from 5 to 15 rounds did not
fix round 20's checkpoint the way it appeared to in §39's shorter test — §39's round-5 endpoint
(-243.96) was a good ROUND, not evidence the run had actually stabilized; round 20's own subsequent
rounds 7, 9, 11, 13, 14, 15 in this extended run are all back in the bad range.

**Reading: §39's fix is real but not uniform, and depends on how deeply locked the starting
checkpoint was.** Round 16 (partially locked — pure argmax still escaped 1/30 episodes, §33) fully
recovers. Round 20 (fully locked — pure argmax escaped 0/30 episodes, §33; the same checkpoint
softmax eval only rescued 20% of episodes in §36) keeps relapsing under continued training just as
it did under continued eval sampling. This tracks §34's "confidently locked" severity gradient
directly: the more completely a checkpoint had collapsed, the less a single recovery
intervention — eval-time softmax (§36) or training-time exploration reset (§39) alike — durably
fixes it, and the more it looks like the underlying aggregation dynamics (§28's still-standing
suspicion) keep pulling it back rather than the fix itself being wrong.

**Practical implication:** a recovery burst is not a one-shot cure-all — it may need to be applied
repeatedly (detect-and-recover as a running policy throughout training, not a single post-hoc pass)
for severely-locked cases, while a lighter touch might suffice for moderately-locked ones. Not yet
tested: whether *starting* training with this kind of periodic exploration-reset (rather than the
standard monotonic epsilon decay) prevents reaching the fully-locked state in the first place,
which would be a training-*design* fix rather than a post-hoc *repair* — closer to item 11(b)'s
full training-time exploration-policy change, now worth re-examining given round 20's result here.

## 41. Item 11(b) built and tested from scratch on the worst 2-city seed: periodic epsilon reset
    doesn't durably fix a bad seed either — consistent with §40, not a contradiction of it

**2026-08-17.** Built `--epsilon_reset_every N` (new CLI flag, `experiments/federated_training.py`
+ `federated/parallel_server.py`): every N rounds, each client's epsilon schedule restarts at
`eps_start=1.0` (`agent.steps_done = 0`) instead of continuing its monotonic decay — a periodic,
built-into-training version of §39/§40's one-shot post-hoc recovery burst. Mechanics: the round
number is now threaded into the existing per-round `("train", state)` message the server sends each
worker (`parallel_server.py::run()`), and each worker resets its own agent's clock when
`round_num % epsilon_reset_every == 0`. Reuses the run's existing `eps_decay` — no separate schedule
needed, confirmed fast enough to reach the floor again well before the next reset at this interval.

Tested on the worst-performing seed from §21's 5-seed validation of this project's actual
recommended config (`--dueling --n_step 3`, standard `DEFAULT_COMM_DROPOUT`, not the "clean comm"
override used in the B/C/D ablation thread) — **seed 5** (§21: mean -2747.4, best -23.5, worst
-5003.3) — with `--epsilon_reset_every 5` added, otherwise identical
(`run_2026_08_17-18_27_49_683258`).

| metric | seed 5 baseline (§21, no reset) | seed 5 + `--epsilon_reset_every 5` |
|---|---:|---:|
| mean reward | -2747.4 | -2579.8 (std 1486.8) |
| best round | -23.5 | -4.54 |
| worst round | -5003.3 | -5066.01 |
| rounds >-500 ("good") | not tabulated in §21 | **2/20 (10%)** |

**No meaningful improvement.** Mean is ~6% better, within noise for a single seed given the
round-to-round std (1486.8) is more than half the mean's own magnitude. Best round improved in
absolute terms but both were already near-optimal-scale. Worst round is marginally *worse*, not
better. Confirmed via the training log that resets fired exactly on schedule (rounds 5, 10, 15,
20) — the mechanism works as designed — but the wild alternation between near-optimal and
catastrophic rounds continued essentially unchanged through the whole 20-round run (round 4:
-23.49 → round 6: -5066.01 just one reset later; round 11: -4.54 → round 13: -3770.92 two rounds
later).

**This doesn't contradict §39's positive result — it extends §40's finding to a fresh full-schedule
run instead of post-hoc recovery from one specific already-crashed checkpoint.** §40 already showed
the same mechanism (exploration reset) durably fixed a *moderately*-locked checkpoint (round 16)
but not a *severely*-locked one (round 20, kept relapsing through 15 rounds). Seed 5 is this
project's worst-performing 2-city seed by a wide margin — the periodic-reset-from-scratch result
here (no durable fix) is the severity-dependent pattern §40 already predicted, not a new surprise.
**The standing hypothesis is now reasonably well-supported across two different test designs (§40's
post-hoc recovery and this section's from-scratch training): periodic/one-off exploration resets
help specifically when a run is moderately, not severely, destabilized — they are not a general
cure for this project's underlying round-to-round instability (§3, §12, §28's still-unresolved
"why does federated aggregation regress past round 20").**

**Not yet tried:** other reset intervals (5 may be too frequent — every reset costs several rounds
of re-exploration before the network can exploit again, which could itself be contributing to the
instability rather than fixing it; a longer interval, or resetting to a partial epsilon rather than
full 1.0, are both untested), other seeds (seed 5 alone doesn't establish whether this generalizes
even negatively — a less-bad seed might respond differently), and whether combining periodic reset
with the best-round-checkpoint-selection idea from this document's very first "how do we beat the
baselines" discussion (deploy the best round reached, whichever mechanism produced it) is more
promising than expecting the *mean* trajectory to improve.

## 42. §41 brought to all 5 seeds: `--epsilon_reset_every 5` is a clean null across the full 2-city
    validation, not just the worst seed

**2026-08-17/18.** Completed the other 4 seeds §41 didn't cover, same config as §21's baseline
(`--dueling --n_step 3`, standard `DEFAULT_COMM_DROPOUT`, `environments_c1_4`) plus
`--epsilon_reset_every 5`, via `analyse/run_concurrent_batch.sh` (`MAX_CONCURRENT=3`,
`results/epsilon_reset_5seed_batch.log`). One real-world interruption mid-batch: the host went to
sleep during seed 4's run (round 8 completed 23:04, round 9 didn't complete until 15:55 the next
day, ~17-hour gap) — same freeze-and-cleanly-resume signature as §30's incident, not a bug; the run
finished correctly from where it left off, confirmed by sequential round numbers with no restart.
Run dirs: seed 1 `run_2026_08_17-20_17_59_710286`, seed 2 `..._710290`, seed 3 `..._710289`, seed 4
`run_2026_08_17-22_22_42_744398`, seed 5 reused from §41 (`run_2026_08_17-18_27_49_683258`).

| seed | baseline mean (§21) | baseline best | reset mean | reset best | Δ mean |
|---|---:|---:|---:|---:|---:|
| 1 | -2455.2 | -13.5 | -2209.8 | -17.67 | +245.4 |
| 2 | -1667.1 | -18.9 | -2148.0 | -114.55 | -480.9 |
| 3 | -1954.8 | -142.8 | -1723.3 | -100.60 | +231.5 |
| 4 | -1327.5 | -20.8 | -1368.4 | -12.98 | -40.9 |
| 5 | -2747.4 | -23.5 | -2579.8 | -4.54 | +167.6 |
| **mean of 5** | **-2030.4** (std 515.0) | **-43.9** | **-2005.9** (std 468.3) | **-50.1** | — |

**|diff|/SE = 0.07 (mean reward), 0.18 (best round) — both far below this project's ≥2 bar for a
real signal.** Per-seed deltas are mixed in sign (3 of 5 positive, 2 negative) with no consistent
direction, exactly the pattern noise around a true null effect produces. This is now a clean,
properly-powered (5 seeds both sides) null result, not just a single-seed impression from §41:
**`--epsilon_reset_every 5` has no detectable effect, positive or negative, on this project's
standard 2-city config.**

**Reading, tying together §39-§42:** the periodic-reset idea helps specifically when a checkpoint
is *already* badly locked (§40's round-16 case: durable recovery) and does nothing reliable
otherwise — it's neither a broad improvement across typical seeds (this section) nor a reliable
fix for the worst case on its own (§41's seed 5, and §40's round-20 case both kept relapsing). The
practical takeaway for this project's actual training config: `--epsilon_reset_every` is not worth
turning on by default. It remains a plausible *targeted* tool — apply it only after detecting a
locked/degenerate round (the eval-episode-std~0 signature from §34/§38), not as a standing part of
the training schedule. Item 11(b)'s more invasive full softmax-exploration-policy swap is now even
less clearly worth building — the milder, cheaper exploration intervention already tested null in
aggregate, and the standing "why does aggregation regress" question (§28) still looks like the
higher-leverage target than further exploration-schedule tweaks.

## 43. First-ever true-holdout evaluation of a 2-city trained policy: the "best-round beats
    baselines" claim was entirely an artifact of in-distribution evaluation — it reverses
    completely once measured on a genuinely unseen city

**2026-08-18.** Merged in `debugging_andreea`'s `--pad_to_true_holdout` flag (widens a reduced
roster's shared Q-head to `city_5_holdout`'s action width up front, so `make_holdout_evaluator`
can select the real holdout instead of always falling back to an in-distribution training city —
see the merge commit and CLAUDE.md). Ran the first true-holdout 2-city training pilot in this
project's history: `environments_c1_4`, seed 3, `--dueling --n_step 3`, `fedavg`, 20 rounds,
`--pad_to_true_holdout` (`action_dim` widened 5→8). Confirmed in the log: `"Holdout city not found
under base_dir='environments_c1_4'; using 'environments' for evaluation"` — no
`"!!! NOT A TRUE HOLDOUT"` warning this time, meaning this run genuinely evaluated on
`city_5_holdout`, not `city_1`.

| condition | reward |
|---|---:|
| Trained DQN — best round (1 of 20) | **-2855.95** |
| Trained DQN — mean across 20 rounds | -6624.9 (std 1587.1) |
| Trained DQN — worst round | -9895.42 |
| `max_pressure` (also re-run with `--pad_to_true_holdout`, same true holdout) | **-0.34** |
| `fixed_time` (same) | **-2.73** |

**The trained policy's *best* round of the entire run is ~1000x worse than `fixed_time` and
~8400x worse than `max_pressure`.** This is not a subtle, statistical-noise-level gap the way
most comparisons in this document are — it's categorical. Both baselines were re-run with
`--pad_to_true_holdout` too (cheap, eval-only, no training needed) specifically so this is a fair
apples-to-apples comparison: same evaluation city on both sides, not the trained side being
penalized by an unfair target.

**This directly reverses §21/§29's headline positive claim.** Every "best-round reward -43.9 beats
both rule-based baselines" statement in this document (§21, §29, and CLAUDE.md's own "RESUME HERE"
section as of this writeup) was measured with the model evaluating on `city_1` — one of its own
*training* cities, confirmed in-distribution by §25/§29's own caveat, which was **already known and
already flagged as a caveat** but had never actually been tested against the real alternative until
now. It turns out that caveat wasn't a minor asterisk — it was load-bearing for the entire claim.
Once evaluated on a city the model never trained on, "best-round beats baselines" **does not
survive contact with a genuine holdout at all.**

**This brings the 2-city picture into alignment with the 7-city picture (§24-§29): at every
roster size tested so far, once evaluated on a true holdout, the trained DQN loses badly to both
`fixed_time` and `max_pressure`.** The 2-city roster's "it might still generalize, unlike 7-city"
framing implicit throughout §21-§42 (differentiating 2-city's best-round win from 7-city's
across-the-board loss) no longer has a basis — the only genuine difference was never re-run, until
now, on a fair target.

**Caveats, though the effect size makes them matter less than usual:** single seed (seed 3) —
worth confirming the direction holds on other seeds, though a ~1000x gap is not the kind of thing
that plausibly flips sign on a different seed the way a 2x or |diff|/SE≈1 result might. Also
single training run at 20 rounds — §28 already showed more rounds regresses rather than converges
for this general instability pattern, so there's no strong reason to expect a longer run closes a
gap this large. Not yet checked on 3-city (`environments_c1_4_6`, same in-distribution-fallback
problem per §25/§29) or repeated with the neighbor-attention-ablation conditions (B/C/D from
§30/§31) — those results likely need the same re-evaluation, though given the size of this effect,
revisiting every past 2-/3-city claim's validity is now the more urgent item than running new
ablations.

**This resolves (in the negative direction) one of the two open decisions flagged in CLAUDE.md's
"RESUME HERE" section since 2026-08-13: "does the trained DQN actually beat simple rule-based
control?"** The answer, once measured correctly at every roster size now tested, is no.

**Where this data lives:** trained-DQN run `results/run_2026_08_18-19_46_23_818099`; true-holdout
`max_pressure` `results/run_2026_08_18-22_01_39_854474`; true-holdout `fixed_time`
`results/run_2026_08_18-22_01_48_854557`. All three untracked local output, same caveat as §31's
index — this table is the durable record if the directories are ever cleaned up.

## 44. First reward-shaping pilot (7-city, `wait_weight=0.001`): no help, looks worse on this one
    seed — inconclusive given the weight choice, not a verdict on the idea

**2026-08-18.** Alongside §43, piloted `debugging_andreea`'s other new capability:
`--reward_shaping_wait_weight`, aimed at §26/§28's diagnosed 7-city gap (policy avoids gridlock but
doesn't drain queues to zero by episode end). `environments` (7-city), seed 1, `--dueling --n_step
3`, `fedavg`, 20 rounds, `--reward_shaping_wait_weight 0.001` (`run_2026_08_18-19_46_49_818365`).
Weight chosen empirically (measured `{ts}_accumulated_waiting_time`'s actual per-tick distribution
first — mean 1172, p90 3996 — same lesson as §37's clip-saturation trap, picked small enough that
the shaping term mostly stays within `reward_clip`'s ±10 range rather than swamping the base
reward).

| metric | unshaped `fedavg` baseline (§23/§25/§27, 5 seeds) | this pilot (1 seed, `wait_weight=0.001`) |
|---|---:|---:|
| mean reward | -6918.4 | **-9898.4** (std 901.7) |
| best round | -2182.0 | **-6447.99** |

**Looks worse on both metrics, on this one seed.** Not the direction the hypothesis predicted.
Round-to-round pattern is also different from the usual chaotic alternation seen everywhere else in
this document — mostly flat-bad with one round-7 partial escape (-6447.99), then back to uniformly
bad for the rest of the run; several rounds show near-zero std (e.g. round 11: std 0.0738), the
same degenerate-lock-in signature as §34/§38.

**Read this as inconclusive on the reward-shaping idea itself, not a rejection of it — the weight
chosen may simply have been too conservative to matter, or (less likely given the calibration) still
wrong in a way §37 didn't anticipate.** Single seed, single weight value, no comparison at a
stronger `wait_weight` or with `stopped_weight` added. Given how much the diagnosed 7-city queue-
draining problem matters to this project's central open question (§43 just showed the trained
policy loses badly to rule-based control at every roster size), this is worth another pass with a
larger weight before concluding reward shaping doesn't help — but not before checking whether the
degenerate-lock-in pattern showing up here again is the more fundamental blocker regardless of
reward design, consistent with §38's finding that the same signature appears under a completely
different reward function too.

## 45. §43 brought to full 5-seed rigor (2-city) plus a 3-city true-holdout check: the cleanest,
    most statistically overwhelming result in this entire document

**2026-08-18/19.** Completed item 12(a)/(b): seeds 1, 2, 4, 5 on `environments_c1_4` with
`--pad_to_true_holdout` (seed 3 already had from §43), plus a 3-city (`environments_c1_4_6`) pilot
on seed 3. Same host-sleep-during-a-long-batch interruption hit twice more (2-city seeds 2/4, and
the 3-city run, all around round 17-18 → resumed 10 hours later) — same clean-resume signature as
§30/§42, confirmed no data lost via sequential round numbers and `exit=0` on every job.

| seed | best round | mean across 20 rounds |
|---|---:|---:|
| 1 | -4676.79 | -8538.9 |
| 2 | -8262.38 | -10184.3 |
| 3 (§43) | -2855.95 | -6624.9 |
| 4 | -3470.40 | -7488.6 |
| 5 | -7124.94 | -8751.2 |
| **mean of 5** | **-5278.1** (std 2335.2) | **-8317.6** (std 1348.5) |
| 3-city (seed 3 pilot) | -3545.41 | -6111.3 |

Baselines (re-run on the same true holdout, §43): `max_pressure` -0.34, `fixed_time` -2.73.

**|diff|/SE = 5.05 (best-round) and 13.79 (mean reward) against `max_pressure`** — both far past
this project's ≥2 bar, by a wider margin than almost any other result in this document. This isn't
a borderline call requiring careful interpretation the way most §-numbered findings here are; it's
about as clean and decisive as a 5-seed comparison gets. **Every seed's best round is worse than
either baseline by three to four orders of magnitude; there is no seed where the direction is even
ambiguous.**

**3-city doesn't change the picture.** One seed on `environments_c1_4_6` lands right in the same
range as the 2-city seeds (best -3545.41, mean -6111.3) — adding a third training city doesn't
narrow the generalization gap at this scale. Not multi-seeded (lower priority given how consistent
the 2-city result already is and how expensive 3-city runs are), but nothing here suggests 3-city
would tell a different story.

**This closes out item 12 from "Open questions."** §43's finding was already large enough that a
seed flip seemed unlikely to matter; this confirms it formally. **The standing conclusion for this
entire document, updated: at every roster size and every seed tested with a genuine holdout
(2-city here, 3-city pilot here, 7-city since §24), the trained federated DQN loses to both simple
rule-based controllers, decisively.** The in-distribution "best-round beats baselines" framing that
shaped how §21/§29/§30/§31 were written should be considered fully superseded, not just caveated —
see the correction notes added to those sections. The open mechanistic question from §28 ("why does
federated aggregation produce this instability") remains exactly as open as before; this section
answers a different question (does the resulting policy generalize/compete with trivial baselines)
definitively in the negative, at every scale tested.

**Where this data lives:** run dirs for seeds 1/2/4/5 are logged in
`results/pad_to_true_holdout_2city_multiseed.log`'s `finished ... run_dir=` lines; 3-city pilot is
`results/pad_to_true_holdout_3city_pilot.log`. All untracked local output, same caveat as every
other reproducibility index in this document.

## 46. Does the architecture recommendation itself survive true-holdout evaluation? Single-seed
    check: yes for dueling+n_step over the plain baseline, but the gap to rule-based control is
    unmoved either way

**2026-08-19.** §43/§45 corrected the *evaluation* methodology but every architecture/head-fix
comparison that produced this document's standing recommendation (`--dueling --n_step 3`, §15/§19)
was itself run and ranked under the old, leaky in-distribution eval — never re-checked under
`--pad_to_true_holdout`. Ran three more seed-3, 2-city (`environments_c1_4`), true-holdout pilots
alongside the existing `--dueling --n_step 3` (head-fix on) data point from §43: plain `fedavg` (no
dueling, no n_step), dueling-only (no n_step), and `--dueling --n_step 3 --disable_head_fix`.

| config | best round | mean (20 rounds) |
|---|---:|---:|
| plain FedAvg (no dueling, no n_step) | -5705.06 | -8729.18 |
| dueling only (no n_step) | -6067.35 | -7937.38 |
| dueling+n_step, head-fix **off** | -4037.32 | -6159.30 |
| dueling+n_step, head-fix **on** (§43) | **-2855.95** | -6624.90 |
| `fixed_time` baseline | -2.73 | — |
| `max_pressure` baseline | -0.34 | — |

**The architecture ranking holds up under honest evaluation.** `--dueling --n_step 3` (head-fix on)
is still the best of the four on both metrics — not an artifact of the old leaky eval. The
masked-head fix's own contribution is smaller and mixed here (better best-round, slightly worse
mean than head-fix-off), consistent with Phase 1's own "ambiguous on mean, real peak benefit"
characterization (§11/§12) rather than a new finding.

**It doesn't matter for the standing question.** Even the best config's best round (-2855.95) is
still ~3 orders of magnitude worse than `fixed_time` and ~4 than `max_pressure` — architecture
choice moves the trained-DQN numbers around by a factor of ~2, not by the ~1000x needed to approach
either rule-based baseline. **Practical read: don't scale Phase 2 (aggregation-strategy comparison)
on the assumption a better architecture closes this gap** — every variant tested so far is still
catastrophically behind trivial control, so ranking aggregation strategies against each other right
now would only be ranking different flavors of "still loses badly."

**Caveats: single seed (seed 3) for all three new configs.** Not yet known whether the
dueling+n_step-over-baseline ranking holds on other seeds — given this document's standing pattern
of single-seed stories not replicating (§11→§12, §30→§31), this specific ranking should be treated
as provisional. **Follow-up launched same day:** extending the plain-FedAvg baseline (currently the
only one of these four configs with just one seed and no multi-seed reference point) to seeds
1/2/4/5 under the same true-holdout setup, via `analyse/run_concurrent_batch.sh`
(`results/true_holdout_baseline_5seed.log`) — so the architecture-recommendation claim above can
eventually get the same 5-seed rigor §45 already gave the "does DQN beat baselines" question.

**Where this data lives:** `results/run_2026_08_19-15_51_32_969415` (plain fedavg),
`results/run_2026_08_19-15_52_06_969729` (dueling-only), `results/run_2026_08_19-15_52_09_969822`
(dueling+n_step, head-fix off). All untracked local output, same caveat as every other
reproducibility index in this document.

## 47. §46's 5-seed follow-up: the architecture-recommendation gap over plain FedAvg does NOT reach
    significance — another single-seed story that doesn't replicate

**2026-08-19.** Completed §46's flagged follow-up: extended the plain-FedAvg (no dueling, no
n_step) true-holdout baseline from seed 3 alone to the full 5-seed set (1/2/4/5 added), same
`environments_c1_4`/`--pad_to_true_holdout` setup, via `analyse/run_concurrent_batch.sh`
(`results/true_holdout_baseline_5seed.log`). Compared against `--dueling --n_step 3`'s existing
5-seed numbers (§45).

| | best round | mean (20 rounds) |
|---|---:|---:|
| plain FedAvg, mean of 5 seeds | -6227.66 (std 2433.75) | -8798.57 (std 1345.73) |
| `--dueling --n_step 3`, mean of 5 seeds (§45) | -5278.1 (std 2335.2) | -8317.6 (std 1348.5) |
| **\|diff\|/SE** | **0.63** | **0.56** |

**Both well below this project's own ≥2 significance bar — the §46 single-seed finding does not
replicate at 5 seeds.** Per-seed spread explains why: plain-FedAvg seed 4 was catastrophic (best
-10124.05, its worst seed by far) but seed 5 was actually *better* than three of the five
dueling+n_step seeds (best -3396.76, beating dueling+n_step's own seeds 1/2/5). The two
distributions overlap enough that "dueling+n_step beats plain FedAvg" is not a supportable claim at
this rigor, even though it looked clean on seed 3 alone. **This is the same standing pattern as
§11→§12 and §30→§31 — yet another single-seed architecture story that doesn't survive multi-seed
scrutiny once true-holdout evaluation is the yardstick.** Note this is a different (and weaker)
finding than §15/§19's original dueling/n-step wins, which were multi-seed themselves but measured
under the old in-distribution eval — this section doesn't re-litigate whether dueling+n_step helps
*in-distribution* (still true, per §15/§19), only whether it helps *on a true holdout*, which is
now genuinely unresolved rather than confirmed.

**Practical read, updating §46's:** there is currently no config — architecture or aggregation
strategy — with a statistically supportable claim to distance itself from a trivial `fedavg`
baseline once evaluated on a true holdout, and none come remotely close to `fixed_time`/
`max_pressure` regardless. The standing recommendation `--dueling --n_step 3` should be treated as
"still our best guess, not a confirmed win" rather than settled. **This reinforces, more strongly
than §46 did, that scaling to Phase 2 (comparing aggregation strategies against each other) is
premature** — there isn't yet a validated non-trivial baseline to build that comparison on top of.

**Where this data lives:** run dirs logged in `results/true_holdout_baseline_5seed.log`'s
`finished ... run_dir=` lines (seeds 1/2/4/5); seed 3 is `run_2026_08_19-15_51_32_969415` (§46).
All untracked local output, same caveat as every other reproducibility index in this document.

## 48. First direct test of §28's open question: is the confidently-locked degenerate policy an
    aggregation-specific effect, or does independent (no-federation) training show it too?

**2026-08-24.** §34 characterized crashed federated rounds as a genuinely degenerate, confidently-
locked policy (near-zero eval-episode reward variance, e.g. std ~0.07-2 in §33/§44) — but never
established whether federated weight-averaging *causes* this lock-in or whether it's just generic
DQN/SUMO training instability that federation happens to inherit. `--no_federation` (each client
trains fully independently, aggregation skipped entirely, `federated/parallel_server.py`'s
`eval_named_states` evaluates each city's own local model on the holdout separately) is the natural
control: same cities, same true-holdout eval, same architecture, only the aggregation step removed.

Ran the isolated variable directly against the existing federated data point: `environments_c1_4`,
seed 3, `--dueling --n_step 3`, `--pad_to_true_holdout`, 20 rounds, `--no_federation`
(`results/run_2026_08_24-12_50_13_4599`, `results/no_federation_c1_4_s3_pilot.log`) — the same
config as §43/§46's federated seed-3 run (`run_2026_08_19-15_51_32_969415`: best -2855.95, mean
-6624.90) except aggregation is skipped, so `city_1` and `city_4` each keep training on their own
frozen-apart local models the whole run, with the true holdout evaluated against both separately
every round.

| | best round | mean (across 20 rounds, both models) | min eval-episode std seen |
|---|---:|---:|---:|
| `city_1` alone (no federation) | -3710.34 | -6535.11 | 187.72 |
| `city_4` alone (no federation) | -2524.03 | -7108.22 | 24.63 |
| combined (both models, both cities) | **-2524.03** | -6821.67 | 24.63 |
| federated (aggregated global model, §43/§46 seed 3) | -2855.95 | -6624.90 | (not re-checked here) |

**Two findings, one clean and one still open.** (1) **Raw reward is not dramatically different** —
no-federation's best round is nominally slightly better than federated's, its mean slightly worse;
both are firmly in the same catastrophically-bad-vs-baselines range (§45/§46), so removing
aggregation doesn't rescue absolute performance, unsurprising given §45's baselines gap is
3-4 orders of magnitude. (2) **The near-zero-std lock-in signature never appears anywhere in this
run.** Across all 40 model-round evaluations (2 models x 20 rounds, 5 episodes each), the *lowest*
std observed is 24.63 — two orders of magnitude above the ~0.07-2 range that characterizes crashed
federated rounds in §33/§34/§38/§44. Every no-federation round instead looks like ordinary noisy
mediocrity (episode-to-episode variance in the hundreds), never the "byte-identical reward across
different SUMO seeds" pattern that defines the degenerate-lock-in failure mode. **This is evidence,
not proof, that the confident-lock-in specifically implicates aggregation** — a policy trained with
no aggregation at all can still be bad, but on this one seed it never collapses into the same kind
of confidently-repeating-bad-action trap that federated training regularly produces.

**Caveats, several stacking:** single seed (seed 3) only, one roster (`environments_c1_4`),
default `eval_episodes=5` per round (not the 30 §33 used to be fully sure a low std wasn't a small-
sample fluke — though 24.63 is far enough above the ~0-2 range that 5 episodes is probably enough
to rule it out here). `city_4` (3 intersections) and `city_1` (16, same scale as the holdout) are
structurally different training cities, so their no-federation numbers aren't a matched pair with
each other, only each against its own federated-aggregate counterpart. Given this project's
standing pattern of single-seed stories not replicating (§11→§12, §30→§31, §46→§47), **this result
should be treated as a promising first data point, not a settled answer to §28** — the natural
follow-up is the same one every other finding in this document has needed: more seeds before
trusting the direction, ideally alongside a `--temperature`/`diagnostics/reeval_checkpoint.py` check
on whichever no-federation round is worst, to positively confirm "not locked" rather than just
"no round happened to hit a low std at 5 episodes."

**Where this data lives:** `results/run_2026_08_24-12_50_13_4599/federated_history.json`
(`eval_per_model` has the per-city breakdown), `results/no_federation_c1_4_s3_pilot.log`. All
untracked local output, same caveat as every other reproducibility index in this document.

## 49. §48's 5-seed follow-up, and a correction: no-federation training DOES show the same
    confident-lock-in as federated training once checked properly — the single-seed read was an
    artifact of trusting a 5-episode std as sufficient

**2026-08-24/25.** Extended §48 to the full 5-seed set (seeds 1/2/4/5 added to seed 3, same
`environments_c1_4`/`--pad_to_true_holdout`/`--dueling --n_step 3`/`--no_federation` config, via
`analyse/run_concurrent_batch.sh`, `results/no_federation_c1_4_5seed.log`, all 4 exit=0).

**Raw reward, apples-to-apples (one model per seed, matching federated's sample size — the naive
combined-both-models number is a confound, see below):**

| | best round (mean of 5 seeds) | mean 20 rounds (mean of 5 seeds) | \|diff\|/SE vs. federated (§45) |
|---|---:|---:|---:|
| `city_1` alone, no federation | -2857.84 (std 2100.32) | -7629.43 (std 730.74) | 1.72 / 1.00 |
| `city_4` alone, no federation | -3826.02 (std 2369.41) | -7030.75 (std 1802.61) | 0.98 / 1.28 |
| federated (§45, aggregated global model) | -5278.1 (std 2335.2) | -8317.6 (std 1348.5) | — |

Both below this project's ≥2 significance bar — **no-federation is not a statistically supportable
win or loss on raw reward**, consistent with the single-seed read. (A naive "best of both models
combined" comparison gives a misleadingly significant-looking 2.33 — that's a sample-size confound,
not a real effect: pooling both cities' rounds gives no-federation 40 "shots" per seed against
federated's 20, so its max is expected to be higher purely from order statistics. Always compare
per-model, not pooled, against a single-model baseline.)

**The lock-in question is where this correction matters.** §48 used training-time 5-episode
`std_reward` as a quick screen and found nothing near the ~0.07-2 range federated crashed rounds
show, concluding (tentatively, single-seed) that aggregation might specifically cause the lock-in.
At 5 seeds, the same 5-episode screen still finds nothing below std=5.64 across all 200 model-round
evaluations — **but §33 already established that 5-episode std is not trustworthy enough on its own
to rule lock-in out**, and this dataset proves the point directly. Reran the single lowest-std
candidate (seed 5, `city_4`, round 2: 5-episode training-time std=5.64) through
`diagnostics/reeval_checkpoint.py --episodes 30 --pad_to_true_holdout` (needed adding
`--pad_to_true_holdout` support to that script first — it never got the flag when
`--pad_to_true_holdout` became the standard way to run anything after §43, so it couldn't load a
Q-head from any post-§43 checkpoint until now; fixed, `diagnostics/reeval_checkpoint.py`):

```
mean_reward=-9586.24  std_reward=1.5775
per_episode_reward: only two distinct values across 30 different SUMO seeds,
  -9584.47 (x14) and -9587.60 (x16) -- a spread of 3.13 out of ~9586
mean_gap=9.07  min_gap=1.21 (consistent across every episode)
```

**This is the exact confident-lock-in signature §33/§34 defined for federated crashed rounds** —
near-identical reward regardless of SUMO seed, moderate-not-huge Q-gap, no rare escape in 30 tries.
And it isn't isolated: `city_4` seed 5's rounds 1-5 are all tightly clustered (-9594 to -10190,
progressively falling 5-episode std) before a real escape at round 6 (-3472) — the same
multi-round-lock-then-escape shape §39/§40 studied in federated checkpoints.

**Corrected conclusion: the confident lock-in is not aggregation-specific.** A completely
independent, never-aggregated single city can get just as confidently locked into a bad repeating
policy as a federated one. This is the opposite lean from §48's tentative read, and **reframes
§28's open question** — "why does federated aggregation produce this lock-in" was itself probably
the wrong framing; the lock-in looks like a more fundamental property of DQN training against this
SUMO reward/action-space setup (consistent with §37/§38's finding that the same signature
reproduces under a completely different reward function too), which federated aggregation inherits
rather than causes. Doesn't rule out aggregation making it *worse* or *more frequent* — that
comparison needs a matched lock-in-rate count across the 5x2x20=200 no-federation model-rounds vs.
the federated runs' rounds, not yet done — but "aggregation is the root cause" is no longer a
supportable hypothesis on this evidence.

**Caveats:** one 30-episode confirmation on one candidate round — didn't repeat this on the other
low-std candidates (seed 2 `city_1` rounds 2/3, std 21.18/21.33; seed 3 `city_4` round 1, std 24.63)
or on a genuinely mid-range-std round as a negative control, so "5.64 was real, everything above it
is fine" isn't itself confirmed, just plausible. Same standing caveats as §48: 2-city roster only,
`city_1`/`city_4` aren't a matched pair with each other. Given how much this correction changes the
practical read of §28, this thread (which specific mechanism triggers the lock, and whether
aggregation changes its frequency/severity even if it isn't the root cause) is now a stronger
candidate for further compute than extending to another roster size blind.

**Where this data lives:** `results/no_federation_c1_4_5seed.log`, run dirs
`results/run_2026_08_24-18_18_09_{65147,65150,65151}` (seeds 1/2/4) and
`results/run_2026_08_24-22_45_28_110824` (seed 5); seed 3 is `run_2026_08_24-12_50_13_4599` (§48).
30-episode reeval: `results/reeval_no_fed_worst_round.log`. All untracked local output, same caveat
as every other reproducibility index in this document.

## 50. §49's open follow-up answered: aggregation does NOT measurably change the confident-lock-in's
    frequency — federated and no-federation show statistically indistinguishable lock-in rates

**2026-08-25/26.** §49 left one thing unmeasured: even though the confident-lock-in signature isn't
aggregation-*caused* (a completely independent no-federation city locks in just as readily as a
federated one), aggregation could still change how *often* it happens. Built the matched count §49
asked for: same screen (5-episode training-time `std_reward`), same absolute threshold (<50),
applied identically to both populations, then confirmed every candidate with a real
`diagnostics/reeval_checkpoint.py --episodes 30 --pad_to_true_holdout` run (not just trusting the
cheap screen, per §33/§49's own lesson that 5-episode std alone isn't reliable enough to call it).

**Populations compared:** the same 5-seed, 2-city (`environments_c1_4`), `--dueling --n_step 3`,
`--pad_to_true_holdout` runs already used in §45 (federated, 5 seeds × 20 rounds × 1 aggregated
model = 100 model-rounds) and §49 (no-federation, 5 seeds × 20 rounds × 2 independent per-city
models = 200 model-rounds) — no new training, all checkpoints already existed. (One correction made
during setup: the federated seed-3 run cited in §45's table is `run_2026_08_18-19_46_23_818099`
[§43's original run, `dueling: True`] — not `run_2026_08_19-15_51_32_969415`, which the fidings
prose elsewhere cites in a different context [§46's "plain fedavg" architecture-comparison arm,
confirmed `dueling: False` from its `training.log`]. Verified all 10 run dirs' actual CLI args
directly from `training.log` before using any of them, not just trusted prose cross-references.)

**Step 1 — screening rate (free, no new compute, both from existing `federated_history.json`):**
applying the identical `std_reward < 50` threshold to both populations gave 7/100 federated
model-rounds (7%) and 13/200 no-federation model-rounds (6.5%) as lock-in candidates — already
close before any confirmation step.

**Step 2 — 30-episode confirmation of all 20 candidates** (7 federated + 13 no-federation; ~15-20
min/checkpoint at 3-way concurrency, `analyse/run_lockin_reeval_batch.sh`, new, reusable for any
future matched-candidate reeval batch): classified each as **LOCKED** if the 30 episodes collapsed
onto a small number of near-identical reward values (≤12 distinct values, matching or tighter than
§33/§34's own confirmed round-20 case) or **not locked** if rewards were genuinely spread across the
full range (many distinct values, no repeats).

| | candidates screened (std<50) | confirmed LOCKED | confirmed not locked | rate over all model-rounds |
|---|---:|---:|---:|---:|
| federated (100 model-rounds) | 7 | 7 | 0 | **7/100 = 7.0%** |
| no-federation (200 model-rounds) | 13 | 12 | 1 | **12/200 = 6.0%** |

The one non-lock-in case (no-federation, seed 5, `city_1`, round 13) is a clean negative control:
21 distinct values across 30 episodes, spanning -321 to -4809 (no repeats), i.e. a policy that
actually responds to its (seed-varying) observations — exactly what a non-degenerate round should
look like, confirming the classification method isn't just rubber-stamping everything as locked.
Every other candidate showed 1-12 distinct values, most (10/19) showing 1-3 — e.g. `fed_s4_2`
(1 distinct value across all 30 episodes), `nofed_s2_3c1`/`nofed_s2_13c4`/`nofed_s5_4c4`/
`nofed_s5_5c4`/`nofed_s4_1c4` (also 1 distinct value each).

**Statistical comparison (two-proportion, pooled SE, same convention as every other comparison in
this document):** p_fed=0.070, p_nofed=0.060, pooled SE=0.0298, **|diff|/SE = 0.34** — nowhere near
this project's ≥2 significance bar. **Aggregation does not measurably change the confident
lock-in's frequency**, at least not at a magnitude this sample size could detect. Combined with
§49, this closes out §28's original question about as fully as it's going to get on this roster
size: the lock-in is a property of DQN training against this SUMO reward/action-space setup,
federated aggregation neither causes it nor makes it appreciably more or less frequent.

**Caveats:** this is a floor, not a census — only the 20 candidates below the std<50 screen were
confirmed; any lock-in hiding above that threshold in either population (possible in principle,
though every confirmed case here had 30-episode std under 65, well inside the screen, and §33's own
highest-CV confirmed case (round 20, ~7% CV) is matched or beaten by every case here) wouldn't be
counted. The screen itself was applied identically to both populations though, so even the
uncorrected *candidate* rate (7% vs 6.5%, before any 30-episode confirmation) already told the same
story — the confirmation step mainly ruled out the classification being an artifact of the cheap
screen, not the direction of the result. Same standing 2-city-only, `city_1`/`city_4` not a matched
pair caveats as §48/§49. A natural (not yet done) extension: repeat at a different roster size
(3-city or 7-city) to see if the null holds there too, though given how close 7%/6% already are and
how expensive each 30-episode reeval is (~15-20 min), this is a lower-priority spend than most other
open items in this document right now.

**Where this data lives:** `results/lockin_rate_reeval_2026_08_26/` (20 reeval logs +
`candidates.txt` recording exactly which checkpoint each candidate came from), driver script
`analyse/run_lockin_reeval_batch.sh` (new, reusable). All reeval logs are copied out of
`/tmp` into this results dir specifically so they survive past this session, unlike most of this
document's other "untracked local output" citations.

## 51. Does escaping the confident lock-in actually close the gap to baselines? Mostly no — one
    striking exception found, zero new compute

**2026-08-26.** Direct follow-up to §50, and to §26's older open question about what actually
drives the 1000-8400x baseline gap. §50 established that confident lock-in happens at roughly the
same ~6-7% rate whether or not aggregation is involved — but does *not* by itself establish how much
of the overall reward gap that lock-in accounts for. Tested directly, reusing existing
`federated_history.json` data from all 5 federated + 5 no-federation seed runs (§45/§49) — zero new
training or eval compute.

**Bucketed all 300 model-rounds (100 federated + 200 no-federation) by 5-episode `std_reward`** (a
noisy but free proxy for locked-vs-not, per §49's own caveat) and compared mean reward/waiting-time/
stopped/arrived against the `max_pressure`/`fixed_time` true-holdout baselines (§43):

| bucket | n | mean reward | mean waiting_time | mean stopped | mean arrived |
|---|---:|---:|---:|---:|---:|
| low-std (<50, mostly confirmed LOCKED per §50) | 20 | -9364.0 | 1779.3 | 1000.8 | 263.8 |
| mid-std (50-200) | 104 | -8977.3 | 1642.8 | 1009.0 | 304.5 |
| high-std (>200, NOT locked) | 176 | -6659.5 | 1226.9 | 849.5 | 553.4 |
| `max_pressure` baseline | — | -0.34 | 2.91 | 1.0 | 1462.0 |
| `fixed_time` baseline | — | -2.73 | 6.97 | 10.0 | 1439.0 |

**Escaping the lock-in helps, but only modestly — locked (-9364) to not-locked (-6660) is a ~29%
improvement, nowhere close to bridging the gap to either baseline (still 2400-3500x worse on
reward).** This directly answers the question against the optimistic reading: **confident lock-in
is not the main driver of the overall baseline gap** — it's a real, well-characterized failure mode
(§33/§34/§48-50) layered on top of a much larger, still-unexplained deficiency that afflicts locked
and unlocked rounds close to equally. This is consistent with, and sharpens, §26's older finding
("not a collapsed/degenerate policy... points at residual end-of-episode congestion") — the
policy's ceiling problem is broader than the lock-in phenomenon that's absorbed most of this
document's mechanism-hunting attention since §32.

**One striking exception, found by sorting all 300 model-rounds by reward:** exactly one —
`nofed_seed5_city_1_round_013` (`results/run_2026_08_24-22_45_28_110824/clients/city_1_round_013.pth`,
the same checkpoint §50 used as its confirmed-not-locked negative control) — lands anywhere near
baseline territory: reward -126.1 (5-ep training-time eval), waiting_time 71.96, stopped 69.2,
arrived 1382.6 (94.6% of `max_pressure`'s throughput). Still meaningfully worse than either baseline
(25x on waiting_time, not 2500x), but in a completely different regime from every other checkpoint
ever evaluated in this project — the next-best of all 300 rounds is -1215.8, nearly 10x worse. Its
30-episode reeval (§50) is less dramatic but still consistent with a real, if fragile, competent
policy: mean -2688.24 over 30 episodes (min -321.64, max -4808.77, 21/30 distinct values, no lock-in
signature) — worse than the 5-episode number suggested (likely partly a lucky 5-seed draw, per
§33's standing lesson that few-episode evals overstate good rounds) but still by far the best 30-
episode mean recorded anywhere in this document.

**Not yet investigated — the natural next step:** what's actually different about this one
checkpoint? Candidates worth checking directly, no new training needed: (a) diff its weights against
the immediately adjacent rounds (`city_1_round_012.pth`, `city_1_round_014.pth`) from the same run to
see if it's a sharp, isolated spike or part of a real trend; (b) inspect its action distribution and
per-intersection Q-gaps (same tooling as §26/§34) to see whether it looks qualitatively different
from typical checkpoints or just a less-unlucky sample of the same policy family; (c) check whether
`city_1`'s neighboring rounds in the *federated* (aggregated) run ever come close, or whether this is
specific to the no-federation condition — `city_1` never aggregates with `city_4` in this run, so if
this is a real, findable "good" region of weight space, it's worth knowing whether federation's
averaging step would have destroyed it.

**Caveats:** single checkpoint, single seed, single city — could be a fragile fluke rather than a
reproducible "good" region, and n=1 is a weak basis for any strong claim. The bucketed comparison
above is a global pattern across 300 rounds so is on firmer ground than the single-checkpoint
observation, but the std-based locked/not-locked split is still the same imperfect proxy §49 already
flagged as unreliable in absolute terms (only directly confirmed for the 20 candidates checked in
§50, not for all 300 rows bucketed here) — read the bucket comparison as indicative, not as a
replacement for a properly confirmed census.

**Where this data lives:** no new files — reuses `federated_history.json` from the run dirs already
cited in §45 (federated) and §49 (no-federation).

## 52. §51's outlier checkpoint inspected: a genuine isolated escape reached by an ordinary-sized
    gradient step, not a stable basin — and its own no-federation model's best-of-100 beats every
    federated seed's best-of-100

**2026-08-26.** Direct follow-up to §51's single striking exception
(`nofed_seed5_city_1_round13`). Two zero-new-training-compute checks, reusing existing checkpoints
and `federated_history.json` data.

**(1) Weight-space diff against immediate neighbors** (`torch.load` + L2 distance,
`city_1_round_011.pth` through `_015.pth`, same run):

| round transition | L2 weight distance | 5-ep reward at destination round |
|---|---:|---:|
| r11 → r12 | 2.97 | -7486.25 |
| r12 → r13 | 2.76 | **-126.10** |
| r13 → r14 | 1.95 | -4071.14 |
| r14 → r15 | 1.80 | -8501.01 |

**Round 13 is a genuine, isolated escape, not a stable basin the training process settled into.**
The full round 9-17 trajectory: -8600 → -9204 → -9406 → -7486 → **-126.10** → -4071 → -8501 → -8873
→ -9452 — a sharp one-round spike immediately relapsing back toward the same catastrophic range it
came from. Critically, **the weight movement producing this spike (L2=2.76) is unremarkable** —
essentially the same magnitude as every neighboring step (1.80-2.97), not a discontinuous jump.
**This means a genuinely good, near-competent policy is reachable by perfectly ordinary gradient
steps in this setup — it just isn't retained.** This is the same "confidently locked, rare
low-confidence moments let it escape" mechanism §34 characterized via Q-gap at the single-checkpoint
level, now visible at the training-trajectory level: escapes happen, but the very next update
(similarly ordinary in size) typically walks straight back into the bad regime rather than
consolidating the improvement. Directly explains why "just train longer" doesn't help (§28) — more
rounds means more chances to pass through a good region, not more chances to stay there.

**(2) Fair (matched-n, per-model, not pooled — same convention §49 established) best-of-100
comparison across the three populations already used throughout §45/§49/§50/§51:**

| population | n | best-of-100 (5 seeds × 20 rounds each) |
|---|---:|---:|
| `city_1` alone, no-federation | 100 | **-126.10** |
| `city_4` alone, no-federation | 100 | -1698.66 |
| federated (aggregated global model) | 100 | -2855.95 |

Unlike §49's pooled-both-models comparison (correctly flagged there as a sample-size confound),
this is apples-to-apples — 100 model-rounds on every side. **Both independent no-federation models'
best-ever round beat the federated model's best-ever round, on identical sample sizes.** The best
federated round anywhere in this document's 5-seed 2-city true-holdout data ranks only 14th out of
all 300 model-rounds evaluated across every run in §45/§49 combined; every round ranked 1-13 is
no-federation.

**Read with real caution, more than most findings in this document:** a best-of-N comparison is an
extreme-value statistic, not a mean — it doesn't admit the same |diff|/SE significance convention
used everywhere else here (max is far noisier/more outlier-driven than a mean under repeated
sampling), and this entire ranking is dominated by the single round-13 spike from part (1) above.
This is one run's worth of evidence, not independently replicated, and sits squarely in this
project's standing "single-seed/single-run story doesn't replicate" pattern (§11→§12, §30→§31,
§46→§47, all cautionary examples of exactly this kind of promising-looking result reversing on more
data). **Do not read this as "no-federation has a higher ceiling than federated" as a settled
claim** — it's a lead worth a multi-seed matched-pair replication (same seed, same city, federated
vs. no-federation, compare each seed's best-of-20 head to head) before trusting the direction, not
a result to build on yet. Notably, this would be a *different* claim from §49/§50 (mean reward and
lock-in *rate* were both statistically indistinguishable between federated and no-federation) — this
is specifically about the tail/ceiling, which those comparisons weren't designed to detect.

**Not yet done:** action-distribution and per-intersection Q-gap inspection of the round13
checkpoint itself (same tooling as §26/§34) to characterize *what* it's doing differently from its
neighbors, beyond the aggregate reward/waiting-time numbers already in §51.

**Where this data lives:** no new files — reuses checkpoints already cited in §50/§51
(`results/run_2026_08_24-22_45_28_110824/clients/city_1_round_0{11,12,13,14,15}.pth`) and
`federated_history.json` from the run dirs cited in §45/§49.

## 53. §52's checkpoint inspected further: round13's escape shows the exact §34 signature (low
    Q-gap, diverse actions) at the whole-round level, not just within a single checkpoint's episodes

**2026-08-26.** Direct follow-up, zero new compute — the 5-episode training-time eval already
recorded per-episode, per-intersection Q-gaps and action counts for every round in
`federated_history.json` (`eval_per_model[...]['q_gaps']` / `['action_counts']`), so round13 and its
neighbors could be compared without any new SUMO runs.

| round | reward | mean Q-gap | min Q-gap | max Q-gap | avg distinct actions/intersection | avg dominant-action fraction |
|---|---:|---:|---:|---:|---:|---:|
| 11 | -9406.42 | 3.8403 | 0.7023 | 10.4731 | 7.50 | 0.633 |
| 12 | -7486.25 | 5.0825 | 0.2316 | 18.2924 | 7.75 | 0.713 |
| **13** | **-126.10** | **0.1379** | **0.0610** | **0.2427** | 8.00 | **0.378** |
| 14 | -4071.14 | 0.9180 | 0.1646 | 3.6800 | 7.88 | 0.348 |
| 15 | -8501.01 | 7.1902 | 0.1745 | 21.7129 | 7.56 | 0.701 |

**Round 13's Q-gap is 30-50x lower than every neighboring round** (0.14 vs. 3.8-7.2), and its
dominant-action fraction is the lowest of the five (0.378 vs. 0.63-0.71 for the fully bad rounds) —
i.e., the network is markedly *less* confident and spreads its action choices more evenly across
each intersection's available actions during the escape round than during the locked ones. Round 14
(the partial-recovery round immediately after) shows the same pattern at intermediate strength
(Q-gap 0.92, dominant-fraction 0.348) before round 15 fully relapses to high-confidence,
high-dominant-fraction, catastrophic-reward territory.

**This is exactly §34's mechanism** — "the network gets confidently locked into a bad, repeating
action loop, and moments of relative uncertainty are what let it escape" — **replicated at a new
level of analysis.** §34 established this within a single fixed checkpoint's 30 evaluation episodes
(different SUMO seeds, same weights); this section shows the identical low-confidence-enables-escape
signature *across training rounds* (different weights, same city, same evaluation protocol) on a
completely different run (no-federation, `city_1`, this document's first inspection of this failure
mode outside a federated context). Strengthens §49/§50's conclusion that this is a fundamental
property of DQN training against this SUMO setup, not an artifact specific to how or when it was
checked: the same confidence/lock-in relationship shows up whether you hold weights fixed and vary
the SUMO seed (§34) or hold the SUMO seed protocol fixed and vary the weights round-to-round (here).

**Practical implication, sharpened from §34's original one:** since a low-Q-gap state is both **(a)
reachable by an ordinary gradient step** (§52) and **(b) the direct correlate of the only
near-competent round found anywhere in this document's 300 evaluated model-rounds** (§51/§52), the
open question shifts from "does uncertainty help escape" (now confirmed twice, independently) to
"why doesn't training preferentially move toward and stay in low-Q-gap regions" — i.e. why does an
ordinary DQN/SUMO training trajectory keep drifting back into high-confidence bad regions rather
than consolidating a low-confidence good one once found. §34 already flagged softmax/stochastic
eval-time action selection as an untested lever for this; a new, more direct one this section
suggests: some form of confidence-regularization or entropy bonus *during training* (not just at
eval time) that discourages the network from collapsing to a high-Q-gap, high-dominant-action state
in the first place — untested, would need a new training-time flag (e.g. a Q-value entropy penalty
term in the loss), not yet implemented anywhere in this codebase.

**Caveats:** single round, single city, single seed, no-federation only — the exact same "n=1,
needs replication" caveat as §51/§52. The Q-gap/dominant-fraction numbers here come from the
5-episode training-time eval, not the 30-episode gold-standard reeval §33 established as necessary
before trusting a single checkpoint's numbers fully — though the *contrast* between round13 and its
neighbors is large enough (30-50x on Q-gap) that this is unlikely to be a small-sample artifact the
way a marginal call would be.

**Where this data lives:** no new files — reuses `results/run_2026_08_24-22_45_28_110824/federated_history.json`
(`eval_per_model[...]['city_1']['q_gaps']` and `['action_counts']` for rounds 11-15), same run
already cited throughout §50-§52.

## 54. `--q_entropy_weight` implemented and piloted: first training-time intervention targeting §34's
    confident-lock-in mechanism directly — promising single-seed signal, not yet validated

**2026-08-26.** Direct action on §53's suggested lever. Implemented a new training-time
regularization term in `agents/dqn.py::DQNAgent.optimize()`: `loss -= q_entropy_weight *
mean_batch_entropy(softmax(Q_masked))`, computed on the online network's Q-values for the current
training batch (masked to each sample's valid actions, matching `_mask_q`'s existing convention).
0.0 (default) is an exact no-op — the entropy term is skipped entirely, not just multiplied by
zero. Wired through both the parallel (`--parallel`, primary) and sequential training paths;
`--q_entropy_weight` is the new CLI flag. Unlike §34/§36's softmax-eval idea (which only helps at
*deployment*, after training is already done), this acts *during* training, directly rewarding the
network for not collapsing into the high-Q-gap, high-dominant-action state §53 characterized.
Smoke-tested with a 1-round run before committing to real training compute (clean exit, ordinary
loss magnitude, no NaN/explosion) and confirmed the existing test suite's 3 pre-existing failures
(`gym_test.py`/`pz_test.py`, unrelated to `agents/dqn.py`) are unaffected — 19/22 tests pass either
way.

**Pilot (single seed, matching this project's standing cheap-screen-before-scaling convention —
§37/§44 used the same pattern): 3 weight values, seed 3, `environments_c1_4`, `--dueling --n_step 3
--pad_to_true_holdout`, 20 rounds each, `analyse/run_concurrent_batch.sh`,
`results/q_entropy_pilot_s3.log`, all exit=0.** Compared against the existing seed-3 baseline
(§43/§46, same config, `q_entropy_weight=0` implicitly, never re-run — reused):

| condition | best-round | mean (20 rounds) | min 5-ep std | rounds with std<50 |
|---|---:|---:|---:|---:|
| baseline (qew=0, §43/§46) | -2855.95 | -6624.90 | 45.2 | 1/20 |
| `qew=0.001` | **-2183.01** | **-5462.07** | 140.6 | **0/20** |
| `qew=0.01` | -4164.60 | -7177.24 | 33.7 | 1/20 |
| `qew=0.05` | **-1591.34** | **-5206.92** | 124.4 | **0/20** |

**Two of three weight values (0.001 and 0.05) beat baseline on both best-round and mean reward, and
neither hit a single round with 5-episode std below 50 anywhere in 20 rounds** — the baseline's one
low-std round (round 4, std=45.2) was confirmed as a genuine lock-in via 30-episode reeval in §50.
This is the first training-time intervention tested anywhere in this document that shows both a
reward improvement AND a reduction in the raw incidence of the low-std screening signal
simultaneously — §41/§42's `--epsilon_reset_every` was a clean null on reward, and no other training-
time lever (pressure reward §37/§38, FedProx §14, server momentum §18) has targeted the lock-in
mechanism this directly.

**The middle value (`qew=0.01`) was worse on both reward measures and did NOT avoid low-std rounds**
— a non-monotonic result across the three weights tested, which could mean either a narrow
"sweet spot" not centered on 0.01, or (more likely, given this project's standing pattern) that
n=1-seed comparisons here are simply noisy enough that 0.01's apparent badness isn't meaningful
either. No way to distinguish these from this pilot alone.

**Read with the same standing caution as every other single-seed result in this document
(§11→§12, §30→§31, §46→§47): promising, not proven.** A 3-value, 1-seed screen is exactly the kind
of result that has reversed on more seeds every previous time it's been tried here. Before treating
`--q_entropy_weight` as a real fix (or even a real lead) rather than a lucky seed-3 draw, the
natural next step is a 5-seed validation of the two promising values (0.001 and 0.05) against the
same seed-3/§45 baseline convention, ideally with true-holdout `--pad_to_true_holdout` eval
throughout (already used here) and, for whichever value survives, a 30-episode
`diagnostics/reeval_checkpoint.py` confirmation on its lowest-std round the way §50 did, to verify
the absence of low training-time std actually reflects an absence of lock-in rather than just a
shift in what the cheap screen catches.

**Where this data lives:** `results/q_entropy_pilot_s3.log`, run dirs
`results/run_2026_08_26-13_29_07_437380` (qew=0.001), `..._437383` (qew=0.01), `..._437384`
(qew=0.05). Baseline reused from `results/run_2026_08_18-19_46_23_818099` (§43/§46, no new run).
All untracked local output, same caveat as every other reproducibility index in this document.

~~**IN PROGRESS as of this writeup:** 5-seed validation launched for both promising values~~ **Done
— see [§55](#55-54s-5-seed-q_entropy_weight-validation-complete-reward-gain-doesnt-reach-significance-but-the-lock-in-rate-reduction-does--a-split-result-not-a-clean-win).**
Neither weight's reward improvement reaches significance at 5 seeds, but `qew=0.05`'s lock-in-rate
reduction does (z=2.71) — a split result, not the clean win this pilot's single-seed numbers
suggested.

## 55. §54's 5-seed `--q_entropy_weight` validation complete: reward gain doesn't reach
    significance, but the lock-in-rate reduction does — a split result, not a clean win

**2026-08-27.** Completed the 5-seed validation §54 launched (seeds 1/2/4/5 added to the seed-3
pilot, both promising weight values, same `environments_c1_4`/`--dueling --n_step 3
--pad_to_true_holdout`/20-round config, `results/q_entropy_5seed.log`, all 10 jobs exit=0). Baseline
5-seed numbers reused directly from §45 (no re-run needed — same config, `q_entropy_weight=0`).

| condition | best-round mean (5 seeds) | mean-reward mean (5 seeds) | \|diff\|/SE vs baseline |
|---|---:|---:|---:|
| baseline (§45) | -5278.1 (std 2335.2) | -8317.6 (std 1348.5) | — |
| `qew=0.001` | -4653.1 (std 1501.5) | **-7071.0** (std 1305.1) | 0.50 (best), **1.49 (mean)** |
| `qew=0.05` | -4932.3 (std 2140.3) | -7636.0 (std 1411.6) | 0.24 (best), 0.78 (mean) |

**Neither weight clears this project's ≥2 significance bar on reward, on either metric.** `qew=0.001`
gets closest (1.49 on mean) — a real lead, numerically better than baseline in 3 of 5 seeds
(seed3, seed5 clearly, seed2 modestly), worse in 2 (seed1, seed4) — but not statistically
supportable at 5 seeds. This is the same pattern this document has hit repeatedly (§11→§12,
§30→§31, §46→§47): a clean-looking single-seed pilot (§54: both weights beat baseline on both
measures, seed 3 only) doesn't survive multi-seed scrutiny.

**The lock-in-frequency claim tells a different, more interesting story.** Counting rounds with
5-episode std < 50 (the same cheap screen §49/§50 established and confirmed via 30-episode reeval)
across all 5 seeds:

| condition | low-std rounds | rate | z vs baseline |
|---|---:|---:|---:|
| baseline | 7/99 | 7.1% | — |
| `qew=0.001` | 3/100 | 3.0% | 1.31 (not significant) |
| `qew=0.05` | 0/100 | **0.0%** | **2.71 (significant)** |

**`qew=0.05` significantly reduces the raw incidence of the confident-lock-in signature (z=2.71),
even though that reduction doesn't translate into a statistically supportable reward improvement.**
This isn't a contradiction — it's exactly consistent with §51's earlier finding that confident
lock-in is a *secondary* factor in the baseline gap, not the main driver (locked vs. not-locked
rounds differed by only ~29% mean reward in §51, both still 2400-3500x worse than baselines).
Suppressing the lock-in signature is real and measurable, but the lock-in was never the dominant
reason this project's trained policies lose so badly to `fixed_time`/`max_pressure` — so fixing it,
even successfully, doesn't move the headline number much. `--q_entropy_weight` is a genuine,
verified, working intervention on the *specific mechanism* it targets; it just isn't a fix for the
larger baseline gap, because that gap isn't primarily caused by this mechanism.

**Reading:** don't adopt `--q_entropy_weight` as a standing default based on this — the reward
case isn't there. It remains legitimately interesting as confirmation that the confident-lock-in
mechanism (§34, §53) is real, training-time-controllable, and separable from whatever else is
producing the much larger baseline-comparison gap. Not yet done: a 30-episode
`diagnostics/reeval_checkpoint.py` confirmation on `qew=0.05`'s runs specifically (§54 flagged this
as the natural follow-up for whichever value survived — arguably still worth doing to confirm the
z=2.71 lock-in-rate reduction holds up the way §50 confirmed the original cheap-screen counts, even
though the headline reward result is now null).

**Where this data lives:** `results/q_entropy_5seed.log` (all round-by-round data for both
weights × seeds 1/2/4/5), `results/q_entropy_pilot_s3.log` (seed 3, from §54), baseline reused from
§45's run dirs. All untracked local output, same caveat as every other reproducibility index here.

**Session note:** this validation was launched by a separate session that was subsequently lost
(deleted/disconnected) before it could write up the result — the training processes themselves
kept running independently on the same machine and completed normally, and all prior work through
§54 was already safely committed to git, so nothing was actually lost. This section completes that
session's queued next step.

## 56. §55's follow-up done, but it overturned the thing it was supposed to confirm: the
    std<50 screen has substantial false negatives on BOTH arms, undermining the reported
    z=2.71 lock-in-rate reduction

**2026-08-27.** Set out to do the cheap confirmation §55 flagged as its natural next step (a
30-episode `diagnostics/reeval_checkpoint.py --pad_to_true_holdout` check on `qew=0.05`'s
screened-zero lock-in claim). Since `qew=0.05` had literally 0/100 rounds below the std<50
threshold, there was nothing to confirm directly — so, following §49's precedent (checking the
single lowest-std round in a batch even when nothing crossed the threshold, which is exactly how
§49 caught a real lock-in the screen had missed), checked the 4 rounds closest to the threshold
from above (5-episode std 56.9-107.0, all screened as "not locked") instead. **3 of 4 turned out to
be genuine confident lock-ins at 30-episode rigor** — reward collapsing onto 7-10 distinct values
with <1% relative spread across 30 different SUMO seeds, matching §50's own confirmation criterion
exactly. Only one (std=107.0, 30-ep spread 4.09%, the widest of the four) was a clean negative,
matching the escape signature instead.

**This meant the qew=0.05 side of §55's comparison was undercounting, so for a fair test, ran the
identical check on baseline's own near-threshold rounds (5-episode std 51.0-63.7, the closest four
above baseline's own 7 already-screened rounds).** Result: **4 of 4 also confirmed genuine lock-in**
(1-12 distinct values, spread 0.00-2.0% of magnitude).

| checkpoint | 5-ep std (screen) | 30-ep std | distinct values (of 30) | rel. spread | verdict |
|---|---:|---:|---:|---:|---|
| qew05 s2 round7 | 56.94 | 22.32 | 10 | 0.52% | **locked** |
| qew05 s1 round1 | 93.81 | 34.69 | 7 | 0.97% | **locked** |
| qew05 s2 round6 | 106.44 | 3.83 | 7 | 0.09% | **locked** |
| qew05 s5 round9 | 106.96 | 136.37 | 10 | 4.09% | not locked (escape) |
| baseline round2 | 51.04 | 0.09 | 2 | 0.002% | **locked** |
| baseline round18 | 56.23 | 2.23 | 2 | 0.04% | **locked** |
| baseline round9 | 56.46 | 59.51 | 12 | 1.97% | **locked** |
| baseline round15 | 63.65 | 0.00 | 1 | 0.00% | **locked** |

**Corrected minimum-bound counts** (originally-screened-and-confirmed, §50/§55, plus these newly
confirmed near-threshold rounds — a lower bound, since only 4 of each side's ~95-96 remaining
non-flagged rounds were checked, not all of them): baseline 11/99 (11.1%), qew=0.05 3/100 (3.0%),
**z = 2.24** (pooled-proportion two-proportion test) — still above this project's ≥2 bar, but a
much weaker and less clean result than §55's reported z=2.71, which rested on an unexamined 0%
floor for qew=0.05 that this check now shows was an artifact of the screen, not a real zero.

**Reading:** §55's headline "qew=0.05 eliminates the lock-in signature entirely (0/100, z=2.71)" is
**not reliable as stated** — don't cite that specific number going forward. The qualitative
direction (qew=0.05 reduces lock-in rate) still holds at the weaker corrected bound (z=2.24), but
the true rate on both sides is unknown until a full 30-episode recount is done on every non-flagged
round (baseline: ~95 remaining; qew=0.05: ~96 remaining) — expensive (each 30-episode reeval takes
several minutes; ~190 checkpoints is a multi-hour batch), not yet done, and not started without
being asked given the cost. This is the same std<50-screen-has-false-negatives lesson §49 already
established once (there, on a batch where the screen found *zero* candidates at all); this section
shows the same failure mode recurs even in a batch where the screen found *some* candidates — the
threshold is not a reliable dividing line anywhere near it, on either side of the comparison.

**Unrelated, cheap side-finding from the same session (queued together with the above): phase-
switching frequency is not the primary driver of the baseline gap, on the one non-locked checkpoint
tested.** Built `diagnostics/behavior_compare.py` (reuses `HoldoutEvaluator`'s existing per-tick
`action_log`, no new training) to compare the trained DQN's phase-switch rate and dominant-action
fraction against `max_pressure` on identical holdout episodes, using qew=0.05's best-ever checkpoint
(seed3 round9, reward -1591.34 — not a locked round). Result: switch rate 0.366/tick (DQN) vs.
0.368/tick (`max_pressure`) — essentially identical — and dominant-action fraction 0.445 vs. 0.312 —
same order of magnitude, not the qualitative difference a "thrashing" or "degenerate concentration"
explanation would predict. Yet mean waiting time is 593s (DQN) vs. 2.91s (`max_pressure`), a 204x
gap. **Rules out switching frequency/action-concentration as the primary driver on this checkpoint**
— the trained policy switches about as often as `max_pressure` does, it's simply picking worse
actions when it does, which narrows (but doesn't yet answer) the open §51/§55 question of what
*does* primarily drive the gap now that both confident lock-in (§51) and switching behavior (this
section) are ruled out as the main cause.

## 57. Reward-clip saturation ruled out for the default reward; the actual failure is a small,
    persistent, whole-episode per-tick deficit at every intersection that compounds toward the
    end of the episode — the first real quantitative handle on the primary-driver question

**2026-08-27.** §37's writeup asserted `diff-waiting-time` was "already scaled... to roughly fit"
`DQNAgent.reward_clip`'s hardcoded ±10 range (`agents/dqn.py:116`), by reasoning about the /100
scaling in `_diff_waiting_time_reward`'s source — but that scaling applies to the *accumulated*
waiting time before differencing, not to the diff itself, and was never actually measured the way
raw `pressure`'s saturation was (§37 found 26% of ticks exceeding the clip for unscaled pressure).
Built `diagnostics/measure_reward_clip_saturation.py` to check this directly, since if the default
reward is *also* getting clip-saturated during congested episodes, that would be a training-signal-
destruction mechanism affecting every single non-pressure experiment in this document, with nothing
to do with confident lock-in (§51) or switching behavior (§56).

**Two checks, both on the true holdout city (`city_5_holdout`, `--pad_to_true_holdout`), replaying
the exact trajectory that produces this project's catastrophic reported rewards:**

| policy | per-tick reward mean | std | first-half mean | second-half mean | episode-total reward | % ticks \|r\|≥10 |
|---|---:|---:|---:|---:|---:|---:|
| trained DQN (baseline round15, confirmed fully locked, §56) | -0.899 | 0.920 | -0.548 | -1.250 | -10356.62 | **0.00%** |
| `max_pressure` | -0.0000 | 0.093 | -0.0007 | 0.0006 | -0.34 | **0.00%** |

(`max_pressure`'s -0.34 total exactly matches the known baseline number from §43/§45, confirming
the diagnostic replicates the real eval faithfully.)

**Reward-clip saturation is definitively ruled out as a contributor to the baseline gap — 0.00% of
ticks exceed the clip on either policy, even for a maximally-locked, catastrophically-bad
checkpoint.** The assumption in §37 was correct, it just had never actually been checked; now it
has, on the actual holdout trajectory rather than an assumption from reading the source. Combined
with §56 (switching behavior ruled out) and §51 (lock-in ruled out as the *primary* driver), this
closes off three plausible mechanisms.

**What the data does show, precisely for the first time: the trained policy's per-tick reward is
never catastrophic (max magnitude 3.67, nowhere near the ±10 clip) — it's just persistently,
ubiquitously slightly negative, at every one of the 16 intersections, every tick of the whole
episode, while `max_pressure` stays essentially at zero throughout.** And the deficit compounds:
second-half-of-episode mean (-1.250) is 2.3x worse than first-half (-0.548), while `max_pressure`
shows no such trend (flat at ~0 in both halves). **This is the first quantitative confirmation of
the qualitative "not a collapsed policy, residual end-of-episode congestion" reading from way back
in §26** — congestion genuinely does build up disproportionately later in the episode under the
trained policy, consistent with small per-tick suboptimality compounding over time in a way
`max_pressure`'s locally-reactive control never lets happen (SUMO traffic doesn't self-clear;
un-drained queues only grow).

**Reading:** the primary-driver search has now ruled out three candidate mechanisms (lock-in §51,
switching behavior §56, reward-clip saturation this section) and converged on a more precise
picture of the failure itself: a chronic, small, compounding per-tick control deficiency, not an
intermittent catastrophic event. This points toward a genuinely different class of hypothesis than
anything tested so far — something about long-horizon credit assignment or value-function quality
(does the Q-function actually predict the compounding cost of a slightly-wrong action correctly?),
not exploration, reward scale, or degenerate action selection.

**Follow-up in the same session: the deficit is present essentially from round 1, not something
training grows in.** Same checkpoint run's `global_round_001.pth` (same seed, same holdout episode)
gives mean=-0.714, first-half=-0.393, second-half=-1.035 (2.6x compounding) — qualitatively the
same signature as round 15's fully-locked checkpoint (mean=-0.899, 2.3x compounding), just somewhat
less severe in total (-8223.57 vs -10356.62). **Training 15 more rounds barely changes the
qualitative picture and only modestly worsens the total** — this rules out "training progressively
learns/reinforces the bad behavior" and instead points to "the network never learns effective
moment-to-moment reactive control the way `max_pressure` gets for free from its hand-computed
pressure signal, from essentially the start of training onward." That reframes the open question
again: not "what does training do wrong" but **"why can't this architecture/observation design
learn `max_pressure`-level local reactivity at all, at any point in training"** — worth checking
next whether the *observation* actually contains what `max_pressure` uses (approach/exit queue
counts) with enough fidelity, since `max_pressure` computes its action directly and exactly from
that signal while the DQN has to learn the same mapping indirectly through reward alone.

**Where this data lives:** all output from `diagnostics/measure_reward_clip_saturation.py`, run
directly (not batched — single-episode, ad hoc), not persisted beyond this write-up's tables.

## 58. Paper-readiness check: pulled RESCO's actual published numbers on the exact same scenario
    this project trains on, and found two real, previously-unaccounted-for confounds — a training
    budget ~2.5-35x smaller than what published DQN methods need to converge, and an evaluation
    protocol RESCO's own numbers never attempt

**2026-08-27.** Before pushing further on the primary-driver mechanism hunt, checked whether this
document's headline finding ("trained DQN loses to rule-based baselines by 3-4 orders of magnitude")
is consistent with the actual published literature its own city configs are drawn from — §35 already
compared reward/loss/architecture/eval-convention choices against RESCO, but never pulled RESCO's
*numbers*. Fetched and read the RESCO paper directly (Ault & Sharon, NeurIPS 2021 Datasets &
Benchmarks — `datasets-benchmarks-proceedings.neurips.cc`, Table 1 and Figure 4).

**Scenario match confirmed exactly:** this project's `city_4` (`environments/city_4`,
`cologne3.net.xml`) has 3 traffic-light-controlled intersections (`grep -c "<tlLogic"`), matching
RESCO's "Cologne Corridor" benchmark task precisely (RESCO's Cologne Single/Corridor/Region
correspond to this project's `cologne1`/`cologne3`/`cologne8` net files by intersection count: 1/3/8).

**RESCO's Table 1, Cologne Corridor column (best episode, averaged over 5 seeds):**

| algorithm | Avg. Delay (s) | Avg. Trip Time (s) | Avg. Wait (s) | Avg. Queue |
|---|---:|---:|---:|---:|
| IDQN (independent DQN, closest architecture to this project's non-federated case) | 23.99 | 59.0 | 8.5 | 0.87 |
| IPPO | 22.13 | 57.45 | 7.37 | 0.76 |
| MPLight (shared DQN across intersections, pressure reward) | 83.65 | 123.93 | 46.25 | 5.4 |
| FMA2C | 25.37 | 61.68 | 11.3 | 1.68 |

**RESCO's own DQN-family methods land within a factor of ~2-3 of each other and of the rule-based
dashed-line baselines shown in Figure 4 for this scenario — nothing like this project's 200x+ gap
on `waiting_time`** (trained DQN 593s vs. `max_pressure`'s 2.91s, §56's behavior-compare checkpoint;
or -0.34 vs. -9500ish reward on the true holdout, §43/§45). **This is strong evidence the
catastrophic gap documented throughout this project is not an inherent property of DQN-based
traffic-signal control on these networks** — published implementations on the identical network
topology get DQN into the same ballpark as rule-based control, sometimes better (MPLight beats
`max_pressure` by 11-19% per §35/RESCO's own comparison), never orders of magnitude worse.

**Two concrete, previously-unmeasured confounds found by reading the paper's methodology, not
just its results table:**

1. **Training budget.** RESCO's Figure 4 states IDQN and MPLight reach their best performance by
   roughly **episode 100**; FMA2C and IPPO need "many times" more (~1,400 episodes) to converge.
   This project's standard training budget is `--rounds 20 --local_episodes 2` = **40 total
   episodes per city** — well under a third of even IDQN's own ~100-episode convergence point, let
   alone what a coordinated/attention-based method might need. Every number in this document's
   50+ sections about the trained-DQN-vs-baseline gap was measured at this budget. **Nobody has
   checked whether the gap persists, narrows, or closes at a training budget matched to what
   published methods actually need.**
2. **Evaluation protocol mismatch.** RESCO's Table 1 is entirely **in-distribution** — every
   algorithm is trained and evaluated on the identical scenario (there is no cross-scenario
   holdout anywhere in RESCO, MPLight, or CoLight; §35 already established this for architecture,
   worth restating for evaluation protocol specifically). This document's headline "loses
   decisively" claims (§43/§45 onward) are specifically about **true cross-city holdout**
   evaluation (train on cities A+B, eval on unseen city C) — a harder, non-standard protocol none
   of the compared literature attempts. That doesn't invalidate the true-holdout finding (it's
   still a real, correctly-measured result, and generalization-to-unseen-topology is this
   project's actual research premise, unlike anything in RESCO) — but it means **this document has
   never actually produced a true apples-to-apples comparison against RESCO's own numbers**, only
   an evaluation of a fundamentally harder task RESCO doesn't test.

**Action taken, not yet complete as of this write-up:** built `environments_c4_only/` (single-city
roster, `city_4`/cologne3 only, matching `environments_c1_only`'s existing convention) and launched
a `--no_federation` training run on it alone, budgeted to substantially exceed RESCO's ~100-episode
IDQN convergence point, **evaluated in-distribution** (on `city_4` itself via the natural
single-city fallback, deliberately *not* `--pad_to_true_holdout` this time — for this specific
comparison the in-distribution fallback is the *correct* protocol, not the bug it was flagged as
for generalization claims in §25/§43) — the first genuinely matched comparison (same scenario, same
protocol, comparable training budget) against RESCO's Table 1 numbers anywhere in this document.
Result to follow in the next section once the run completes.

## 59. §58's comparison run finished: under a budget-matched, in-distribution protocol, the trained
    DQN is competitive with `max_pressure` and clearly beats `fixed_time` — the "loses to baselines
    by 3-4 orders of magnitude" framing does not hold once the two confounds §58 identified are
    controlled for. The single most important correction in this document.

**2026-08-27.** The `environments_c4_only`/`--no_federation`/120-round/240-episode run (cologne3
alone, `--dueling --n_step 3`, seed 42) finished cleanly. 24 training-time evals (every 5 rounds,
3 episodes each) across the run:

| | reward | waiting_time (s) |
|---|---:|---:|
| best round (10) | -1.32 | 36.9 |
| median across 24 evals | -28.6 | 164.6 |
| mean across 24 evals | -222.0 | 348.5 |
| worst round (80) | -1253.2 | 1500.4 |

**Still highly volatile round-to-round — this document's confident-lock-in/instability findings
(§32-34/§51-53) are not contradicted, they're independently reproduced here too** (best -1.32 to
worst -1253.2 is itself a >900x swing within one single-city, non-federated, budget-matched run).
What's different is the *ceiling*: this run repeatedly reaches near-optimal rounds (10, 30, 35, 70,
75, 85, 105 all land in the -1 to -34 reward range), something no run anywhere in §43 onward's
true-holdout numbers ever came close to.

**Confirmed the best round (85) with a robust re-evaluation, not just the noisy 3-episode
training-time screen:** `diagnostics/reeval_checkpoint.py` at 15 episodes gives mean_reward=-1.55
(std 1.27, range -0.44 to -3.31 — a *tight*, non-locked, genuinely-good distribution, not a fluke
draw). `diagnostics/behavior_compare.py` at 10 episodes, same checkpoint, run against the rule-based
controllers on the identical (in-distribution) city:

| policy | mean_reward | mean_waiting_time (s) |
|---|---:|---:|
| trained DQN (round 85) | **-2.01** | **37.4** |
| `fixed_time` | -0.97 | 230.6 |
| `max_pressure` | -9.98 | 27.3 |

**The trained DQN beats `fixed_time` by 6.2x on waiting time and is within 1.4x of `max_pressure`
— on *reward* it actually beats `max_pressure` (-2.01 vs -9.98, though the two aren't directly
optimizing the same signal, so this specific comparison is weaker evidence than the waiting-time
one).** Against RESCO's own published IDQN number for this exact scenario (Cologne Corridor,
Table 1, §58): Avg Wait 8.5s vs. this run's 37.4s — about 4.4x worse, a real remaining gap, but
categorically different from the 200x+ gap this document has reported at every true-holdout
comparison since §43.

**This is the single most important correction anywhere in this document.** The headline claim
repeated from §43 through §57 — "the trained DQN loses to rule-based baselines by 3-4 orders of
magnitude, at every roster size, full stop" — **does not hold once the two confounds §58 identified
are controlled for** (adequate training budget, in-distribution evaluation matching what RESCO and
the rest of the literature actually test). It was never a wrong measurement — every true-holdout
number in this document is still a correct, real result **for the specific, harder task it measured
(generalizing a 40-episode-trained policy to an unseen topology)** — but the framing that gap says
something fundamental about "DQN-based traffic signal control" or even about "this project's
implementation" was too strong. The gap is much more consistent with **undertraining plus a genuine
cross-topology generalization penalty**, both of which are normal, expected, addressable factors —
not evidence of a broken pipeline or an intractable problem.

**What this does and doesn't change:**
- Does NOT invalidate the confident-lock-in mechanism work (§32-34/§51-53) or the reward-clip/
  switching-behavior ruling-outs (§56/§57) — those are real properties of this training setup,
  independently reproduced again in this very run's own round-to-round volatility.
- DOES mean every "trained DQN loses catastrophically to baselines" sentence in this document
  (§43, §45, §47, and the RESUME HERE summary) needs to be read as **"...under 40-episode training
  evaluated on an unseen topology,"** not as a general verdict on this project's DQN or on
  federated/non-federated traffic-signal RL as a method.
- DOES reopen Phase 2 scaling as a live option — the original 2026-08-26 user decision to hold off
  on Phase 2 pending the baseline-gap investigation was made without knowing the gap was this
  sensitive to training budget; worth revisiting once more data is in.
- Reframes the paper-readiness question entirely: the strongest version of
  this project's paper is no longer "surprising negative result, DQN fundamentally fails," it's
  closer to **"federated DQN training under realistic small-budget/aggregation-drift conditions
  degrades badly, and we characterize exactly how (confident lock-in, instability, and now training-
  budget sensitivity) even though the same architecture is capable of RESCO-competitive control
  given enough budget and in-distribution evaluation."** That's a different, arguably more
  interesting and more publishable paper than the one this document was building toward through §57.

**Caveats, stated plainly:** single seed (42), single scenario (cologne3/Cologene Corridor only),
single training-budget point (120 rounds/240 episodes — not a sweep, so the *shape* of the
budget-vs-performance curve, and whether it's monotonic, is still unknown), and the round-to-round
volatility means "best round" is doing a lot of work in this comparison, same standing caveat as
`max_pressure`/`fixed_time` comparisons elsewhere in this document. This is exactly the kind of
clean single-run result this document has learned (§11→§12, §30→§31, §46→§47) not to trust without
multi-seed replication. **Next step, not yet done: repeat this same run (`environments_c4_only`,
`--no_federation`, 120 rounds, budget-matched) across 5 seeds**, and ideally also run the
*federated* 2-city version at the same extended budget to check whether federation-with-adequate-
budget also closes most of the gap, before rewriting this document's standing conclusions any
further.

**Where this data lives:** `results/run_2026_08_27-21_58_40_747849/` (training run + history),
`environments_c4_only/` (new single-city roster, symlink-based per this project's existing
`environments_c1_only`/`environments_phase0` convention).

## 60. Launched: extending §45's federated 2-city 5-seed runs to a 1.25x-RESCO-budget training
    length via `--resume`, to test whether the *true-holdout* gap (not just the in-distribution
    one §59 already closed) shrinks with adequate training

**2026-08-27.** §59 answered the in-distribution question (single city, no federation). This
launches the more important remaining one: does the **true-holdout** gap this document has reported
since §43 — train on 2 cities, evaluate on the genuinely unseen `city_5_holdout` — also shrink with
more training, when federated? Rather than retraining from round 0, resumed §45's existing 5-seed
`environments_c1_4`/`--dueling --n_step 3 --pad_to_true_holdout` runs (all already at round 20,
checkpoints on disk) via `experiments/federated_training.py --resume`, extending each to round 63
(126 total episodes/city, ≈1.25x RESCO's ~100-episode IDQN convergence point, matching §58's
budget target on the federated/true-holdout side instead of the single-city/in-distribution side).

**Exact resume mapping** (seed → original run_dir, all confirmed at round 20 before launch):
seed1→`run_2026_08_18-22_31_10_863898`, seed2→`run_2026_08_18-22_31_10_863894`,
seed3→`run_2026_08_18-19_46_23_818099` (§43's original), seed4→`run_2026_08_18-22_31_10_863897`,
seed5→`run_2026_08_19-00_14_20_889188`. Launched via `analyse/run_concurrent_batch.sh` at
`MAX_CONCURRENT=3` (this project's standard batch runner), log at
`results/pad_to_true_holdout_extended_5seed.log`. All 5 confirmed via the "Resuming from ...
completed round 20 -- continuing to round 63" log line before moving on.

**Known caveat with `--resume` on this codebase, worth flagging explicitly (not a bug introduced
here, an existing property documented in `resolve_resume`'s docstring plus one more found while
checking it): only the global Q-network weights and an *approximated* epsilon step-counter survive
a resume** (`experiments/federated_training.py`'s docstring already covers replay
buffer/optimizer-momentum reset). **The learning-rate schedule also restarts from the base `--lr`
(3e-4) rather than continuing from wherever `lr_decay=0.97` had already brought it by round 20**
(~1.67e-4) — each resumed worker is a fresh process whose agent is constructed with the base LR and
decays from there, `agent.decay_lr()` has no resume-awareness. Net effect: rounds 21+ initially
train at a higher LR than a truly continuous 63-round run would have used at that point, before
decaying back down over the next several rounds. Worth keeping in mind when interpreting rounds
21-30 specifically; unlikely to matter much by round 63.

**Not yet complete as of this write-up — results to follow once the batch finishes.**

## 61. §60's batch finished: more training budget DOES significantly improve the true-holdout
    gap too — but nowhere near as much as it did in-distribution (§59). The cross-topology
    generalization gap is real, substantial, and NOT primarily a training-budget artifact.

**2026-08-28.** All 5 resumed seeds finished cleanly (exit=0) at round 63 (126 episodes/city,
≈1.25x RESCO). Compared against §45's original round-20 numbers on the identical true-holdout
protocol:

| | best-round (mean of 5 seeds) | mean-reward (mean of 5 seeds, matched-window\*) |
|---|---:|---:|
| round 20 (§45) | -5278.1 (std 2335.2) | -8317.6 (std 1348.5) |
| round 63 (§60/§61) | **-2285.2** (std 1558.1) | **-6013.2** (std 1640.9) |
| \|diff\|/SE vs round 20 | **2.38** | **2.43** |
| `max_pressure` baseline | -0.34 | -0.34 |
| ratio, round 63 vs `max_pressure` | ~6721x | ~17686x |

(\*mean-reward for round 63 computed over rounds 21-63 only, to compare like-for-like against
round 20's "mean across all 20 rounds" rather than diluting it with the already-known rounds 1-20.)

**Both improvements clear this project's ≥2 significance bar — more training budget does help the
true-holdout generalization gap, not just the in-distribution one (§59).** Per-seed, the pattern is
consistent: every seed's best round got better (seed3 most dramatically, -2855.95→-327.10, a
genuine sustained improvement plateau across rounds 45-63, not a single-round spike — round 59 hit
waiting_time=117.91s, the best true-holdout waiting time anywhere in this document outside the
single §51/§52 n=1 outlier). **But the remaining gap to `max_pressure` is still enormous — roughly
6700-17700x, not the ~1.4x §59 found in-distribution.** Going from 20 to 63 rounds roughly halved
the gap's magnitude; closing the rest would need an amount of further training this document has no
basis yet for estimating (the improvement rate itself isn't characterized — one budget point added
to one other budget point isn't a curve).

**This is the cleanest evidence yet that §58's two confounds are not equally responsible for the
two different comparisons this document has been conflating.** In-distribution (§59): the gap was
*almost entirely* a training-budget/protocol artifact — controlling for both nearly closed it.
True-holdout (§60/§61): training budget matters (statistically significant, |diff|/SE > 2 on both
measures) but is nowhere near sufficient on its own — **the cross-topology generalization penalty
is real, large, and not explained away by undertraining.** This validates rather than undermines
this document's and this project's original research premise (generalizing a shared policy across
topologically different cities is a genuinely hard, unsolved problem) — it just means the specific
"3-4 orders of magnitude, full stop" framing from §43-§57 was measuring a mix of two effects
(fixable undertraining + a real generalization gap) without distinguishing them, and this section is
the first to separate them.

**Reading for the paper-readiness question this whole thread started from:** the strongest version
of this project's contribution is now reasonably clear — not "federated DQN fails at traffic
control" (§59 disproves that framing) and not "the true-holdout gap is just a bug" (§61 disproves
that framing too) — but **"once training-budget and evaluation-protocol confounds are controlled
for, federated DQN traffic control is competitive in-distribution but still generalizes badly to
unseen topologies, and that gap persists (though shrinks) with more training."** That's a real,
publishable, well-evidenced finding, with the mechanism work (§32-34/§51-57) as a serious
complementary thread on top of it (why the training itself is so unstable/volatile even where it
eventually reaches good rounds).

**Not yet done:** (1) a robust (15+ episode) re-evaluation of seed3's round 50/59 checkpoints,
launched but not yet returned as of this write-up — the training-time numbers above use the
standard 5-episode screen this document has repeatedly found can understate/overstate a single
round's true performance (§33/§49/§56); (2) the symmetric no-federation comparison at this same
63-round budget (launched immediately after this section, see next section if present, or check
`results/no_federation_c1_4_extended_5seed.log`) — needed to know whether federation itself still
matters at this larger budget, extending §49/§50's 20-round-budget finding (no significant
difference) to the new budget point; (3) characterizing the actual budget-vs-performance curve
(more than 2 points) before trusting any extrapolation about how much more training would be needed
to fully close the true-holdout gap.

**Where this data lives:** same 5 run dirs as §45/§60 (`results/run_2026_08_18-*`,
`results/run_2026_08_19-00_14_20_889188`), extended in place via `--resume`; batch log
`results/pad_to_true_holdout_extended_5seed.log`.

## 62. First intervention actually targeted at the true-holdout generalization gap itself: added
    `max_pressure`'s exact input signal (outgoing-lane pressure/density) to the DQN's observation
    — it was structurally absent before, not just underused

**2026-08-28.** §61 separated two effects this document had conflated: training budget (mostly
fixes the in-distribution gap, §59) and cross-topology generalization (real, large, budget-
resistant on the true holdout, §60/§61). Every intervention tried in §32-§57 targeted symptoms of
training instability, not this. Before assuming this is a deep, unfixable architectural problem,
checked something concrete and falsifiable: **does the DQN's observation even contain the signal
`max_pressure` uses?**

**Confirmed via direct code reading, not assumption: no.** `TrafficSignal.get_pressure()`
(`sumo_rl/environment/traffic_signal.py:312`) computes `#veh on outgoing lanes − #veh on incoming
lanes`, using both `self.lanes` (incoming, controlled by the signal) AND `self.out_lanes`
(downstream, discovered from `getControlledLinks`). `SumoLaneExtractor.extract()`
(`environments/federated_env.py`, the only lane-feature source for the `--parallel` federated
training path — NOT `environments/common.py`, a separate/older code path used by
`local_training.py`/`centralized.py`/`evaluate.py`/etc., left untouched here, out of scope) only
ever read `ts.lanes` — incoming lanes. **Outgoing-lane information was never extracted anywhere in
the federated observation pipeline.** The DQN could not have learned to approximate `max_pressure`
even in principle; the required input didn't exist in its observation. Confirmed this isn't a
"redundant, would help a little" fix — it's a genuine hole, the same category of finding as this
project's real bugs (§24's `fixed_time`, §25's holdout fallback).

**Implementation** (`environments/federated_env.py`, all in the `--parallel`/`federated_env.py`
path only): extended `LaneExtractor.extract()`'s return signature from 4 values
(`lanes, phase, elapsed_green, yellow_time`) to 6 (`+ pressure, out_density`), computed in
`SumoLaneExtractor.extract()` via the existing (already-implemented, previously unused by this
pipeline) `TrafficSignal.get_pressure()`/`get_out_lanes_density()`. `pressure` reuses the exact
`clip(get_pressure()/10, -5, 5)` normalization §38's `pressure_norm` reward already established
empirically (std~12, range -57..+36 on this project's RESCO configs) — same scale, different
purpose (observation feature here, reward there). `out_density` is the mean of
`get_out_lanes_density()` (already `[0,1]`-clipped per lane). Both added as two new
`LaneEncoder.GLOBAL_FEATURES` entries, so `TopKEncoder.output_dim` (= `own_dim`) grows automatically
by 2 — confirmed empirically: **`own_dim` 115→117**. All three call sites that unpack
`extract()`'s tuple (`NeighborSummaryExtractor.summarize`, `_extract_cached`, `_build_obs`) updated
to match; the two call sites that don't need the new values use `*_` so future extensions of this
tuple won't require touching them again. Verified with a raw env probe (no training): fields are 0
at reset (no traffic yet), populate with real values after a few random-action steps (e.g.
pressure=0.8, out_density=0.15 after 30 ticks) — confirmed reading real SUMO state, not a stub.

**This is a genuine architecture change, not a resumable tweak — `own_dim` changing breaks
`load_state_dict` compatibility with every existing checkpoint in this document.** Every pilot from
here on trains fresh from round 0, no `--resume` from pre-existing runs.

**Pilot launched, matching §60/§61's exact protocol for a clean before/after comparison:**
`environments_c1_4`, `--pad_to_true_holdout`, `--dueling --n_step 3`, seed 3, 63 rounds (same seed
and budget as §60/§61's best-performing seed, `run_2026_08_18-19_46_23_818099`, best=-327.10) —
same everything except the two new observation features. Not yet complete as of this write-up.

**Correction, same day, 2026-08-28 17:11 — the first pilot attempt was confounded and its result
is invalid; killed and relaunched correctly.** The first launch command omitted `--lr_decay` and
`--min_lr`. Both default to values nobody in this document has ever actually used:
`--lr_decay` defaults to **1.0 (no decay at all)**, `--min_lr` defaults to `1e-6` — every other run
in this document, including the §60/§61 baseline this pilot exists to compare against, explicitly
passes `--lr_decay 0.97 --min_lr 1e-5`. So the first attempt trained for 54/63 rounds (before this
was caught) at a **constant, non-decaying 3e-4 learning rate**, an entirely different and
uncontrolled training dynamic, not an isolated test of the new observation features. Its
round-by-round numbers looked decisively worse than the §60/§61 baseline at the same round range
(rounds 49-54 averaged -6453 vs. the baseline's -651 at the same rounds, and the run's best round
anywhere in 54 rounds was -3866 vs. baseline's -327) — **but that comparison is invalid and was not
trusted as a finding about the pressure feature.** Killed the process (PID 900537) and relaunched
identically except with `--lr 3e-4 --lr_decay 0.97 --min_lr 1e-5` explicit, confirmed via the
new run's own logged arguments (`'lr_decay': 0.97, 'min_lr': 1e-05`) and `own_dim=117` (pressure
feature still present). New pilot run dir: `results/run_2026_08_28-17_11_26_1008135`. This is the
run whose result should actually be trusted; the killed one should not be cited.

**Where this data lives:** code change in `environments/federated_env.py` (committed); corrected
pilot run dir `results/run_2026_08_28-17_11_26_1008135`. The killed, invalid first attempt's
partial data (`results/run_2026_08_28-09_38_37_900537`, 54 rounds) is left on disk for the record
but should not be used for any comparison.

**Scope cut, same day: §60's no-federation-at-63-rounds batch (item 17b) descoped from 5 seeds to
3.** Seeds 1-3 were already ~65% done (round 41-42/63) and cheap to let finish; seeds 4-5 hadn't
started yet (still queued behind `MAX_CONCURRENT=3`). Given this batch answers a lower-priority,
largely-confirmatory question (§49/§50 already found no significant federation-vs-no-federation
difference at the original 20-round budget) compared to the pressure-feature pilot's more
decisive, still-open question, and seeds 4-5 would have cost another ~10+ hours from a standing
start, let seeds 1-3 run to completion but prevented 4-5 from ever starting (a watcher kills
either process the instant it would spawn, rather than touching the batch orchestrator's job
control and risking seeds 1-3). **This means item 17b lands as a 3-seed result, below this
document's own standing 5-seed rigor bar** — read accordingly, as directional not confirmatory,
consistent with how partial-seed results are already flagged elsewhere in this document.

## 63. Corrected pressure-feature pilot finished: worse than baseline on this seed, not better —
    single-seed, needs multi-seed replication before trusting the direction either way

**2026-08-28.** The corrected pilot (§62's fix, `results/run_2026_08_28-17_11_31_1008135`, proper
`--lr_decay 0.97 --min_lr 1e-5`, same seed 3/budget/protocol as §60/§61's baseline) finished all 63
rounds cleanly.

| metric | baseline (§60/§61, no pressure feature) | pressure-feature pilot |
|---|---:|---:|
| best round | -327.10 (round 50) | -3844.45 (round 50) |
| mean, rounds 21-63 | -2906.42 | -5115.78 |

**Worse on both measures, by a wide margin — not the hoped-for improvement.** Adding
`max_pressure`'s exact input signal (confirmed structurally absent, §62) did not help this seed;
it hurt.

**Read this with real caution, in both directions, before concluding anything:**
- This is a single seed. This document has hit the "promising/discouraging single-seed result
  doesn't replicate" pattern repeatedly in both directions (§11→§12, §30→§31, §46→§47) — the same
  standard that says "don't trust a good single-seed result" also says "don't trust a bad one."
- **A subtlety specific to this comparison, not present in this document's other single-seed
  redos: `own_dim` changed (115→117), so this isn't a perfectly matched pair even at the same
  nominal `--seed 3`.** A wider observation means more parameters in the input layer, which shifts
  every subsequent draw from the same seeded RNG stream (weight init beyond the input layer,
  replay sampling order, etc.) — so "same seed, different `own_dim`" is not a true ceteris-paribus
  A/B pair the way "same seed, same architecture, one flag changed" is elsewhere in this document.
  Some unknown fraction of this seed-3 comparison's gap could be an artifact of effectively landing
  on a different draw from the training-instability process this whole document has spent 50+
  sections characterizing, not the feature itself.
- Given how volatile this training setup already is at any fixed configuration (§60/§61's own
  extended run swung >900x within one seed), a single seed moving in the wrong direction is not
  strong evidence the hypothesis is wrong — but it is also not nothing, and should not be waved
  away just because it's inconvenient.

**Honest status: the pressure-feature hypothesis is not confirmed helpful, and this one data point
suggests it may not be — genuinely uncertain pending multi-seed replication, not a case of "just
needs more seeds to show the win."** Not yet decided/started: whether to spend further seeds on
this specific feature, or treat this as sufficient signal to deprioritize it in favor of the other
levers discussed (clustered federation, few-shot calibration, wider training roster) — a call for
the next session/decision point, not made unilaterally here.

**Where this data lives:** `results/run_2026_08_28-17_11_31_1008135/federated_history.json`.

## 64. No-federation-at-63-rounds batch finished (3 seeds, per the scope cut in §60's addendum):
    extends §49/§50's "federation doesn't matter" finding to the larger budget too — still no
    significant difference, if anything a (non-significant) lean the other way

**2026-08-29.** Seeds 1-3 (`environments_c1_4`, `--no_federation`, same 63-round/`--pad_to_true_
holdout` protocol as §60/§61, trained fresh not resumed per §60's `--resume` correctness note)
finished cleanly; seeds 4-5 were killed within seconds of starting, as planned, negligible compute
lost.

| | best-round (mean) | mean-reward, rounds 21-63 (mean) |
|---|---:|---:|
| federated, 5 seeds (§60/§61) | -2285.2 (std 1558.1) | -6013.2 (std 1640.9) |
| no-federation, 3 seeds (this section) | -3690.6 (std 650.8) | -7093.2 (std 304.8) |
| \|diff\|/SE | 1.78 | 1.43 |

**Neither clears this project's ≥2 significance bar — no statistically supportable difference
between federated and no-federation training at this extended budget, same conclusion as §49/§50
found at the original 20-round budget, now extended to 63 rounds.** If anything the raw numbers
lean toward no-federation being *worse* (not better) than federated here, opposite of any
"federation is the problem" story, though the gap isn't significant so this shouldn't be
over-read either. **Read with the caveat already flagged when this batch was scoped down: n=3, not
this document's standard n=5, so directional, not confirmatory** — but consistent directionally
with the now twice-replicated (§49/§50, this section) finding that federation itself is not a
meaningful driver of this project's core instability or generalization problems, at either budget
tested.

**Where this data lives:** `results/run_2026_08_28-09_17_39_894049` (seed1),
`results/run_2026_08_28-09_17_39_894045` (seed2), `results/run_2026_08_28-09_17_39_894048` (seed3);
batch log `results/no_federation_c1_4_extended_5seed.log`.

## 65. Real bug found and fixed before it could produce a meaningless result: `ClusteredFedAvgStrategy`
    has never actually clustered by genuine per-city differences — it silently degenerates to an
    arbitrary alphabetical split, because every client's live Q-head is always the same padded
    width by this project's own architecture design

**2026-08-29.** Preparing the "one more bounded shot" agreed with the user (clustered federation,
the cheapest remaining lever targeting the actual named cross-topology-generalization problem).
`ClusteredFedAvgStrategy.assign_clusters()` (`federated/aggregation_strategies.py`) is documented
as "cluster clients by `action_dim`" — reads `info.metadata.get("action_dim")`, falling back to
the live `head.4.bias` tensor shape if metadata doesn't have it. **`ClientRoundInfo.metadata` is
never populated anywhere in `federated/parallel_server.py` (the real `--parallel` training path)
— it's always the dataclass default, an empty dict** — so this always falls through to the
head-shape fallback. But **every client's live Q-head is always padded to the same shared global
`action_dim` before training even starts** (`ActionMaskPadder`, the core mechanism that lets one
Q-head serve every topology) — so the head-shape fallback sees identical widths for every city, in
every roster, unconditionally, by the fundamental design of this whole federated system, not
something specific to `--pad_to_true_holdout`. `cluster_cities`'s tie-break on equal values is
`(action_dim, name)` sorted — with all action_dims tied, this reduces to a pure alphabetical split.

**Caught empirically before trusting it:** manually verified `cluster_cities()` should split
`environments_c1_4_6` (arterial4x4/`city_1` action_dim 5, cologne3/`city_4` action_dim 4,
ingolstadt7/`city_6` action_dim 3) as `{city_6: 0, city_4: 0, city_1: 1}` (the two closer native
widths grouped, the outlier alone). A first smoke-test launch instead logged
`{'city_1': 0, 'city_4': 0, 'city_6': 1}` — alphabetical, not similarity-based. That mismatch is
what surfaced the bug, rather than assuming the smoke test's success meant the mechanism was
correct.

**This means the one prior `clustered_fedavg` result in this document (mentioned in passing
earlier, 7-city roster, 20-round budget, 5 seeds, mean -6494.5, best mean of every strategy tested
but |diff|/SE=0.85 vs. plain `fedavg`, not significant) was also measuring an arbitrary alphabetical
partition, not genuine similarity-based clustering** — the docstring's "cluster by action_dim"
claim was never actually true for any run in this document's history until the fix below. Worth
knowing if that number gets cited: it wasn't testing what its name implies.

**Fix** (`federated/parallel_server.py`): captured each city's own native `env.max_action_dim`
(from `build_federated_env(cfg)`, before `ActionMaskPadder` widens it) in `_client_worker`, threaded
it through the worker→server IPC queue (extended the result tuple from 8 to 9 fields) into
`ClientRoundInfo(metadata={"action_dim": native_action_dim}, ...)`. Verified with a second smoke
test: cluster assignment now correctly reads `{city_6: 0, city_4: 0, city_1: 1}`, matching the
manually-computed expectation exactly. **Only the `--parallel` path (`federated/parallel_server.py`)
was fixed — `federated/server.py` (the sequential path, not used for real training per this
project's own convention) has the identical gap and was left alone, out of scope, same reasoning
as leaving `environments/common.py` untouched in §62.**

**Pilots launched, now on genuinely-functional clustering:** `environments_c1_4_6` (3-city — the
2-city roster this session has otherwise used throughout cannot test this at all: with exactly 2
cities, `cluster_cities` always produces one city per cluster regardless of similarity, identical
to `--no_federation`), seed 3, 63 rounds, `--dueling --n_step 3 --lr_decay 0.97 --min_lr 1e-5
--pad_to_true_holdout`, matching this session's established protocol. Two runs: plain `fedavg`
(no extended-budget 3-city baseline exists yet — §45's only 3-city data point was a single-seed
20-round pilot) and `clustered_fedavg --n_clusters 2`. Both pending as of this write-up.

**Where this data lives:** code fix in `federated/parallel_server.py` (committed); pilot run dirs:
`results/run_2026_08_29-07_01_27_1193341` (plain `fedavg`),
`results/run_2026_08_29-07_01_27_1193340` (`clustered_fedavg`) — both launched 2026-08-29 07:01,
both targeting round 63, logs at `/home/deea/.claude/jobs/7f50f065/tmp/c146_fedavg_pilot.log` and
`.../c146_clustered_pilot.log` (job-local, not under version control — read the run dirs'
`federated_history.json` directly if this job's tmp dir is gone by the time this is read).

**Update, 2026-08-31: the plain `fedavg` baseline finished (2 days elapsed wall-clock, including
at least one host-sleep gap — training itself unaffected, same resilience as documented elsewhere
in this file).** Best round -4294.87 (round 39), mean(rounds 21-63) -6479.05, worst -10064.61.
This is the first extended-budget (63-round) 3-city true-holdout data point this document has —
for reference, §45's single-seed 20-round 3-city pilot got best -3545.41/mean -6111.3, so more
budget did **not** obviously help here the way it did on the 2-city roster (§60/§61) — a 3-city,
single-seed comparison, not yet something to read much into. `clustered_fedavg` still running as
of this update (round 34/63) — comparison pending.

**Final update, 2026-08-31: `clustered_fedavg` finished all 63 rounds — no real improvement over
plain `fedavg`, closing out this experiment per the decision rule agreed 2026-08-29.** Full-run
comparison (both runs, same 43-round eval cadence extended to 63):

| | best round | mean(rounds 21-63) | std(21-63) |
|---|---:|---:|---:|
| `fedavg` | -4294.87 (round 39) | -6479.05 | 1750.37 |
| `clustered_fedavg` | -4218.43 (round 30) | -6866.61 | 1229.18 |

Best-round: `clustered_fedavg` marginally ahead (+76.45, ~1.8%). Mean(21-63): `fedavg` marginally
ahead (clustered is -387.56 worse, ~6%). Both differences are small relative to either run's own
round-to-round std (1200-1750) — a wash, not a signal in either direction. **This is a single seed
on each side, so no `|diff|/SE` is even computable** (that statistic needs multiple seeds; a
single run's own across-round std is not a between-seed SE) — but the agreed rule was to treat
"no real improvement" as the stopping signal regardless, and a result this close, with no
consistent direction between the two headline metrics, does not clear that bar even informally.
**Per the 2026-08-29 STRATEGIC CONTEXT decision (CLAUDE.md RESUME HERE): this is the signal to
stop chasing reward-improving training/aggregation-time interventions for the cross-topology gap.**
Combined with the now-fully-exhausted list — federation strategy (§49/50/64, null), architecture
(§46/47, null under true holdout), extra pressure feature (§62/63, negative single-seed), reward
shaping (§44, inconclusive), and now genuine clustering (this section, null) — no training-time
lever tested anywhere in this document has closed the true-holdout generalization gap
characterized in §58-61. One further lever remains queued and is a different *category* of
intervention (test-time/few-shot adaptation rather than a training-time aggregation choice, so not
covered by the stopping rule above): fine-tuning a trained checkpoint on synthetic randomized
traffic on the holdout topology itself before evaluating on its real traffic (implemented,
smoke-tested, not yet run at real settings — see `diagnostics/finetune_on_holdout.py` and
`diagnostics/generate_random_routes.py`). If that also comes back null, the honest next step is
writing up the characterized-gap paper described in the STRATEGIC CONTEXT block rather than
testing further levers.

## 66. Fine-tune-on-holdout (the queued test-time-adaptation lever) shows a large improvement —
but "large improvement over zero-shot" and "closes the gap to baselines" are very different claims,
and only the first one is true here.

Ran `diagnostics/finetune_on_holdout.py` against the finished 3-city `fedavg` baseline's
`global_round_063.pth` checkpoint (§65/§66 above, `results/run_2026_08_29-07_01_27_1193341`):
5 rounds, `--local_episodes 2`, federated across 5 independent SUMO `randomTrips.py`-generated
route files on `city_5_holdout`'s own net (grid4x4) — never touching `grid4x4_1.rou.xml`, the real
route file the eval below is scored against — `--lr 5e-5` (deliberately gentler than the 3e-4 used
for training from scratch), `--seed 3`, `--eval_episodes 5`.

| round | eval_reward (real holdout traffic) |
|---:|---:|
| zero-shot (unmodified checkpoint) | -8668.31 |
| 1 | -1321.95 |
| 2 | -636.43 |
| 3 | -696.86 |
| 4 | -1691.45 |
| 5 (final) | **-413.96** |

Final round is a **~20.9x improvement over zero-shot** (-413.96 vs -8668.31), monotonic-ish with
one dip at round 4 (consistent with this document's standing round-to-round volatility, not a new
phenomenon). This is the single largest relative improvement any lever in this document has
produced from a fixed starting checkpoint.

**But scale matters, and this is where the caution comes in.** Pulled `fixed_time`/`max_pressure`
on the exact same evaluator (same holdout config, same `episodes=5`) for a genuine apples-to-apples
comparison, rather than trusting older numbers from a possibly-different eval configuration
elsewhere in this document: `fixed_time` mean_reward=-2.73, `max_pressure` mean_reward=-0.34. The
fine-tuned checkpoint's -413.96 is still **~152x worse than `fixed_time` and ~1218x worse than
`max_pressure`** — nowhere near baseline-competitive in absolute terms. What actually happened:
the gap to `max_pressure` shrank from ~25,500x (zero-shot) to ~1,200x (fine-tuned) — roughly a 21x
reduction in the size of the gap, which is substantial, but "closing 95% of an enormous log-scale
gap" still leaves three orders of magnitude on the table. Read this the same way §59-61 taught this
document to read training-budget improvements: real, worth having, not close to sufficient alone.

**Caveats, same standing pattern as every other single-run result in this document (§11→12,
§30→31, §46→47, §62→63):** single seed, single starting checkpoint, 5 eval episodes per round (not
this project's more rigorous 30-episode confirmatory check — worth re-running the winning round-5
weights through `diagnostics/reeval_checkpoint.py --pad_to_true_holdout --episodes 30` before
trusting this number further). Not yet tested: whether this generalizes to a DIFFERENT starting
checkpoint (e.g. the `clustered_fedavg` run's best round, or a completely different seed) or holds
up at multi-seed rigor.

**Where this leaves the queued plan:** this is not a null result, so the §65 contingency (train
from scratch on a wider/more diverse roster, queued in CLAUDE.md 2026-08-31) does not trigger yet.
Next concrete steps, in order: (1) a 30-episode confirmatory re-eval of the round-5 checkpoint
(`results/finetune_holdout_fedavg_c146_round063/global_round_005.pth`) to rule out the 5-episode
number being an optimistic screen (§33's standing lesson) — **done, see §67**; (2) if that holds
up, multi-seed replication of the fine-tune protocol itself before trusting the direction — **done,
see §68**; (3) only if this doesn't hold up at rigor does the wider-roster contingency become the
next thing to try — **did not trigger, see §67/§68**.

## 67. §66's step (1), the 30-episode confirmatory re-eval, is done — the fine-tuning benefit
holds up, more decisively than the 5-episode screen suggested, even though the raw magnitude
shrank (§33's "screens are optimistic" lesson, confirmed again).

Ran `diagnostics/reeval_checkpoint.py --base_dir environments_c1_4_6 --pad_to_true_holdout
--dueling --episodes 30` against both the zero-shot checkpoint
(`results/run_2026_08_29-07_01_27_1193341/global_round_063.pth`) and the fine-tuned round-5
checkpoint (`results/finetune_holdout_fedavg_c146_round063/global_round_005.pth`) from §66, same
real-holdout-traffic evaluator both times.

| | mean_reward | std_reward | min / max | mean Q-gap |
|---|---:|---:|---:|---:|
| zero-shot | -8664.73 | **0.00** | -8664.73 / -8664.73 | 1.59 |
| fine-tuned (round 5) | -1092.10 | 636.86 | -2624.82 / -3.49 | 0.03-0.15 |

Two things worth separating. **(a) The zero-shot checkpoint is a perfect, byte-identical
confident lock-in** — all 30 different SUMO seeds produced the exact same reward, the cleanest
instance of §34's mechanism anywhere in this document (previous confirmed cases still had a few
distinct values, e.g. §49's -9584.47/-9587.6 pair). **(b) The fine-tuned checkpoint is not
locked at all** — high variance, small Q-gaps an order of magnitude below zero-shot's — and even
its *worst* episode (-2624.82) beats zero-shot's constant value by 3.3x, so this isn't a
mean-driven result riding on a few lucky episodes; every single one of the 30 fine-tuned episodes
outperforms every one of zero-shot's. **(c) The magnitude did shrink under more rigorous eval**:
§66's 5-episode screen showed a 20.9x improvement (-413.96 vs -8668.31); the 30-episode number is
a 7.9x improvement (-1092.10 vs -8664.73) — real and large, just not as large as the optimistic
5-episode draw implied, exactly the pattern §33 first flagged and has recurred several times since
(§62→63, etc.).

Still far from baseline-competitive in absolute terms: `fixed_time`=-2.73, `max_pressure`=-0.34
(§66's numbers, same evaluator) — fine-tuned is ~400x off `fixed_time` and ~3200x off
`max_pressure`. Same reading as §59-61 and §66: real, worth having, not close to sufficient alone.

**Decision:** per the CLAUDE.md-recorded rule ("if the fine-tune-on-holdout test does NOT show a
real benefit, the next lever is training with wider roster"), this is a confirmed real benefit,
not a null — **the wider-roster-retrain contingency does NOT trigger.** Per §66's own next-steps
ordering, moving to step (2): multi-seed replication of the fine-tune protocol itself, launched
same session (seeds 3/7/11/17 against the same zero-shot starting checkpoint, `--rounds 5` each,
same settings as §66) — see the next section once that lands for whether the effect survives
multiple starting seeds or was itself a lucky single-seed draw (this document's standing
single-seed caution, §11→12/30→31/46→47/62→63, applies here too — this is real evidence of a
benefit, not yet proof it replicates).

## 68. Multi-seed replication (seeds 3/7/11/17) confirms the fine-tune-on-holdout benefit
decisively — this is now the strongest, most cleanly confirmed positive result anywhere in this
document, and does not fit the "single-seed story doesn't replicate" pattern seen everywhere else
(§11→12/30→31/46→47/62→63).

Same protocol as §66 (`--rounds 5 --local_episodes 2 --n_variants 5 --eval_episodes 5`, same
`fedavg` round_063 starting checkpoint, same 5 fixed randomized-traffic route files reused across
seeds), varying only `--seed`:

| seed | round 1 | round 2 | round 3 | round 4 | round 5 |
|---:|---:|---:|---:|---:|---:|
| 3 | -1321.95 | -636.43 | -696.86 | -1691.45 | -413.96 |
| 7 | -1674.97 | -1704.26 | -412.01 | -2203.05 | -707.31 |
| 11 | -1017.97 | -6.66 | -240.73 | -483.74 | -1458.29 |
| 17 | -2252.63 | -14.74 | -230.88 | -116.87 | -1240.25 |

Against zero-shot's §67-confirmed 30-episode value of -8664.73: best-of-5-rounds per seed gives
mean=-211.84, SE=116.14, **|diff|/SE=72.78**; the more conservative, selection-bias-free
round-5-only (final round, not cherry-picked) gives mean=-954.95, SE=239.57, **|diff|/SE=32.18**.
Both clear this project's ≥2 bar by more than an order of magnitude — nothing else in this document
comes close to this large a margin. Every single round of every one of the 4 seeds tested is at
least 3.9x better than zero-shot; several individual data points are 10-1000x better. This is not
a fragile, lucky-seed effect.

**Still true and worth restating: this closes a huge fraction of the gap without coming close to
being baseline-competitive.** Even the single best result across all 20 (4 seeds × 5 rounds) data
points (-6.66, seed 11 round 2) is still ~20x worse than `max_pressure` (-0.34, §66's number, same
evaluator) and ~2.4x worse than `fixed_time` (-2.73). The honest framing for a paper: a cheap,
robust, mechanistically-grounded (§67's lock-in-escape mechanism) test-time intervention that
reliably recovers most of the reward on offer without reaching rule-based-controller parity — a
real, well-replicated, citable finding on its own, not a "solved it" result.

**Decision, matching §67's: the wider-roster-retrain contingency (queued in CLAUDE.md 2026-08-31)
continues to NOT trigger** — this lever is confirmed working, not stalled.

**Next steps in progress (agreed 2026-09-01, prioritized as "dose-response on a fixed baseline
first, vary-the-starting-checkpoint second"):** characterizing the fine-tune-duration dose-response
curve — same `fedavg` round_063 checkpoint, same seed=3, `--rounds 7` in one run (the script evals
every round via `eval_every=1`, so one run captures rounds 1-7 directly, no need for 5 separate
short runs) — launched, in progress as of this writing
(`results/finetune_holdout_fedavg_c146_round063_dose7`). Deferred until that curve is in: (a)
whether the benefit holds starting from a *different* federated checkpoint (earlier/weaker, or the
`clustered_fedavg` run instead of `fedavg`); (b) whether regenerating the random traffic each round
(rather than the same 5 fixed variants held constant for the whole burst) helps further — only
worth the engineering cost (`ParallelFederatedServer` workers don't currently support swapping a
route file mid-run without a full env rebuild) if the dose-response curve shows signs of
overfitting to the fixed 5 patterns (a plateau or reversal at higher round counts would be that
signal).

## 69. Fine-tune-duration "dose-response" curve (4 seeds, 7 rounds each) — the benefit keeps
growing past round 5, two seeds get remarkably close to baseline at their peak, but the
underlying instability is not fixed by fine-tuning either: round 7 is not reliably better than
round 6.

**Important methodological caveat, discovered while checking this run — not a clean single-variable
dose-response curve.** `compute_eps_decay` sizes the exploration schedule from `--rounds`, so a
`--rounds 7` run spreads epsilon decay more slowly than a `--rounds 5` run — round 5 of a 7-round
run experienced a *different* (slower) exploration schedule than round 5 of the standalone 5-round
runs in §66/§68. Confirmed directly: this run's seed-3 rounds 1-5 (-2529.97, -164.57, -1176.60,
-411.08, -2185.30) do NOT match §66's original seed-3 5-round run (-1321.95, -636.43, -696.86,
-1691.45, -413.96) at all, despite identical checkpoint, seed, and route files. **So "round N of a
7-round run" and "round N of a 5-round run" are not directly comparable — this conflates fine-tune
duration with exploration pace.** The 4 seeds tested here (3/7/11/17) ARE directly comparable to
each other (same `--rounds 7`, same schedule), so within-this-batch comparisons are valid; a truly
clean duration-only dose-response curve would need separate standalone runs per duration, not yet
done.

Same protocol as §66/§68 otherwise (`--local_episodes 2 --n_variants 5 --eval_episodes 5`, same
`fedavg` round_063 checkpoint, same 5 fixed route files), `--rounds 7`, seeds 3/7/11/17:

| round | seed 3 | seed 7 | seed 11 | seed 17 | mean across seeds |
|---:|---:|---:|---:|---:|---:|
| 1 | -2529.97 | -1236.94 | -2243.80 | -2339.19 | -2087.47 |
| 2 | -164.57 | -283.56 | -212.29 | -494.91 | -288.83 |
| 3 | -1176.60 | -1495.40 | -705.43 | -292.28 | -917.43 |
| 4 | -411.08 | -940.85 | -53.58 | -1522.17 | -731.92 |
| 5 | -2185.30 | -5.61 | -244.66 | -149.08 | -646.16 |
| 6 | -223.08 | **-1.24** | -213.18 | -150.32 | **-146.96** |
| 7 | -235.82 | -1335.14 | **-4.31** | -534.76 | -527.51 |

**Round 6 has the best mean reward of any round in this batch (-146.96)** — noticeably better than
§66/§68's round-5 numbers, so the effect had clearly not plateaued by round 5. Against zero-shot's
30-episode-confirmed -8664.73: best-of-7-rounds per seed gives mean=-79.80, SE=44.59,
**|diff|/SE=192.54** (even more extreme than §68's 5-round version); the unbiased round-7-only
gives mean=-527.51, SE=290.28, **|diff|/SE=28.03**. Both far past this project's ≥2 bar.

**Two seeds reached genuinely near-baseline performance at their peak** — seed 7 round 6: -1.24
(vs. `max_pressure`'s -0.34, `fixed_time`'s -2.73 — within striking distance of both); seed 11
round 7: -4.31 (~12.7x off `max_pressure`, ~1.6x off `fixed_time`). These are by far the closest
any result anywhere in this document has come to rule-based-controller parity.

**But this is not stable, and that's the real finding here.** Seed 7 relapsed sharply the very
next round after its near-baseline peak: -1.24 (round 6) -> -1335.14 (round 7), a >1000x reversal
in one round. This is the exact confident-lock-in volatility signature documented throughout this
project (§32-34, §51-52's "a good policy is reachable by ordinary gradient steps, it just isn't
retained") — now observed *within* the fine-tune-on-holdout lever too, not just in from-scratch
federated training. Round-to-round mean also dips after round 6 (mean -527.51 at round 7 vs.
-146.96 at round 6), driven mostly by seed 7's relapse, not a clean monotonic curve.

**Framing for the paper, updated:** fine-tuning on synthetic random traffic is a real, robust,
multi-seed-confirmed way to substantially close (and at its peak, nearly eliminate) the
cross-topology gap — but it does not fix the underlying training instability characterized
elsewhere in this document. The honest story is "this lever can reach near-baseline performance,
demonstrating the gap is not fundamentally unclosable, but doesn't reliably stay there any better
than plain federated training does" — a nuance that strengthens rather than weakens the mechanism
narrative (§32-57), since it shows the instability is a property of the training dynamics, not
something fine-tuning-as-currently-implemented incidentally works around.

**Next steps, updated 2026-09-01:** (1) a clean single-duration-variable dose-response curve
(separate standalone runs at each duration, not one long run) if the exact shape still matters for
the paper; (2) checkpoint selection strategy — since round 7 isn't reliably better than round 6,
"best-round-so-far" (as this document already does for federated training) is probably the right
way to pick a fine-tuned checkpoint to report/deploy, not "final round"; (3) still deferred:
whether the benefit holds from a different starting checkpoint, and whether per-round traffic
regeneration helps (no new evidence of overfitting to the fixed 5 patterns from this batch, so
still not clearly worth the engineering cost yet).

## 70. THE CONTROL §66-69 WAS MISSING: a randomly-initialized network, fine-tuned identically,
matches or beats the federated-pretrained one. On this evidence the federated pre-training is
not what produces §66-69's headline improvement — read this section before citing §66-69 as
evidence for the foundation-model premise.

**Why this section exists.** §66-69 established a large, multi-seed-confirmed improvement from
fine-tuning a federated checkpoint on synthetic holdout-topology traffic. But none of those runs
could distinguish three explanations: **(a)** the federated pre-training provides a useful
starting point that fine-tuning adapts (the premise this whole project rests on); **(b)** the
starting point is irrelevant and "fine-tuning" is simply "training on the target city", which
would work as well from scratch; **(c)** a mix — pretraining helps reach a good result
faster/more reliably without being necessary. Added `--random_init` to
`diagnostics/finetune_on_holdout.py` to discriminate: it infers the architecture from the
checkpoint (so the control is *exactly* matched — same own_dim/neighbor_dim/action_dim/dueling/
head_fix) then discards the weights and starts from a fresh random init. Pretrained-vs-random
weights is the single variable.

**Protocol (both arms identical apart from starting weights):** starting checkpoint
`results/run_2026_08_29-07_01_27_1193341/global_round_039.pth` (the `fedavg` baseline's *best*
training round, not its final one — see the zero-shot table below for why that matters),
`--rounds 8 --phase1_rounds 4 --phase2_lr 1e-5 --local_episodes 2 --n_variants 5
--eval_episodes 5 --seed 3`, same 5 fixed randomized route files.

**Zero-shot, before any fine-tuning (5-episode eval, same evaluator):**

| starting point | zero-shot reward |
|---|---:|
| federated round 39 (best training round) | -4294.87 |
| **random init (untrained)** | **-7689.59** |
| federated round 63 (final training round) | -8668.31 |

**Two findings here, and the second is independently important.** First, pre-training *does* give
a real head start over random weights (-4294.87 vs -7689.59, ~1.8x) — so hypothesis (b) is not
true at the starting line. Second, and more damaging: **the federated model's FINAL checkpoint
(round 63) is worse on the true holdout than a randomly initialized network.** Training from round
39 to round 63 drove the model below random on the target city. That is a concrete, quantified
instance of the confident-lock-in thread (§32-34/§51-57), and it converges with §67's finding that
round 63's 30-episode eval had *exactly zero* variance across SUMO seeds — the model is not merely
suboptimal, it is confidently locked into behaviour worse than noise. It also independently
justifies the "best-round, not final-round" checkpoint-selection rule §69 arrived at.

**Fine-tuning curves (5-episode per-round screen):**

| arm | r1 | r2 | r3 | r4 | r5 | r6 | r7 | r8 | best | final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pretrained (r39) | -1016.68 | -862.91 | -426.58 | -2372.52 | -526.58 | **-275.38** | -1156.64 | -1338.06 | -275.38 (r6) | -1338.06 |
| random init | -876.39 | -282.84 | -581.94 | **-0.41** | -1060.33 | -1573.63 | -2661.61 | -1726.84 | -0.41 (r4) | -1726.84 |

**Matched 30-episode confirmatory re-eval of each arm's best checkpoint** (the 5-episode screen is
known to run optimistic — §33, re-confirmed here: the control's headline -0.41 became -406.85):

| arm | mean_reward | std | min / max |
|---|---:|---:|---:|
| pretrained r39 → fine-tune round 6 | -693.84 | 531.12 | -1853.50 / -1.25 |
| **random init → fine-tune round 4** | **-406.85** | 501.56 | -1375.79 / **-0.03** |

**The random-init control is 1.71x better than the federated-pretrained arm** at matched
30-episode rigor. Both arms have enormous within-checkpoint variance (std ~500 on means of
-400/-700; both have single episodes reaching essentially perfect play, -0.03 and -1.25, alongside
episodes near -1400/-1850) — these are not stable policies, they are policies that *sometimes*
find a near-optimal region.

**On statistical rigor, stated precisely because it matters for how far this can be pushed.**
Computing |diff|/SE from the 30 episodes gives 2.15, nominally past this project's ≥2 bar — **but
that is the wrong statistic for this claim and should not be quoted as if it settled the
question.** Those 30 episodes measure episode-to-episode (SUMO-seed) variance *within one fixed
checkpoint*; the claim "pre-training does/doesn't help" needs variance across *training* seeds,
which §69 showed is enormous (one seed swung -1.24 → -1335.14 in a single round). With one training
seed per arm, the dominant uncertainty is unmeasured. **Correct reading: directionally, random init
matches or beats federated pre-training at this budget; NOT established at this project's own
standard of rigor.** The decisive experiment — multi-seed replication of both arms — is not yet
run and is the single highest-value thing left in this thread.

**Also relevant: the two-phase LR schedule (this section's other change) did not work.** It was
added on the hypothesis that §69's large round-to-round swings meant the LR was too high to hold a
good region once found. Rounds 5-8 ran at 1e-5 (5x lower). Both arms nonetheless *degraded* through
phase 2 — the control monotonically (-1060 → -1573 → -2662 → -1727), the pretrained arm still
swinging ~4x — and both ended 5-6x worse than their own best round. **Two independent arms failing
to stabilize under a 5x LR cut is reasonable evidence the volatility is not a step-size problem**,
pushing the explanation back toward the confident-lock-in mechanism rather than optimizer
settings.

**What this does and does not overturn.** It does NOT retract §66-69: fine-tuning on
holdout-topology traffic really does produce a large improvement over the zero-shot federated
model, replicated across seeds. What it changes is the *interpretation* — that improvement is
evidence for "training on the target city's topology helps", not for "federated pre-training
transfers usefully." Given this project's premise is a shared foundation policy across topologies,
that distinction is central rather than incidental, and it is the honest headline: **at this
budget, on this holdout, the federated pre-training is not measurably the source of the benefit.**
For the paper this is a legitimate and publishable negative control — arguably a more interesting
contribution than the positive result it qualifies, and squarely in the same category as RESCO's
own "published methods underperform simple baselines" finding.

**Next steps, in priority order:** (1) **multi-seed replication of both arms** (3-5 seeds each,
same matched protocol) — the decisive experiment, converts this from directional to established
or refutes it; (2) if the control holds, re-examine whether *any* claim in this document depends
on federated pre-training contributing beyond a better starting point; (3) a fair-budget caveat
worth testing eventually — this compares arms at a *fixed* 8-round fine-tune budget, which is the
decision-relevant comparison given the lever's selling point is cheapness, but does not establish
what happens if the random-init arm is given substantially more training.

## 71. The roster-diversity hypothesis tested directly and comes back NULL: 14 topologically
diverse cities perform no better on the true holdout than 3. Together with §70 this closes off
"the training data isn't diverse enough" as the explanation.

**The hypothesis.** §70's random-init control found the federated pre-training wasn't transferring
anything useful. The most obvious benign explanation: every roster this project has trained on is
small and topologically narrow (2-7 cities, mostly uniform intersection shapes), so the model never
*practices* generalizing across genuinely different topologies during training — it only meets a
different one at holdout-eval time. If that were the constraint, a much wider and more varied
roster should help. This section tests exactly that.

**New tooling (`diagnostics/generate_grid_cities.py`, committed).** Generates synthetic cities by
`netgenerate`-ing a perfect NxM lattice, deleting a `--drop_fraction` of interior traffic-light
nodes plus every edge touching them, and rebuilding with `netconvert`
(`--keep-edges.components 1`, so a deletion that splits the lattice still yields one routable net).
Junctions around each hole become 3-way T-junctions and dead-ends, so one city contains a genuine
mix of 2-, 3- and 4-way intersections rather than netgenerate's uniform 4-way monoculture.

**Two measured facts encoded as defaults in that script, both of which would have silently
invalidated this experiment:** (1) SUMO's default `--tls.layout opposites` collapses *every*
junction to 2 actions regardless of its shape (measured: a 4x4 grid gives `{2: 16}`) — i.e. the
default would have produced an action-space monoculture even though the *geometry* was varied;
`incoming` makes phase count follow junction degree (3-way→3 actions, 4-way→4). (2) At
`--lanes 1`, netconvert declines to signalize the junctions at all (zero `tlLogic` elements).

**Roster built:** 8 generated cities (3x3/4x4/5x5/6x6, drop 0-30%), 116 intersections total,
action-count spread `{2-action: 8, 3-action: 42, 4-action: 66}`, with genuine *within-city* mixing
(e.g. `grid_4x4_drop20` = 1/5/7 intersections at 2/3/4 actions). `environments_wide/` combines
these with the 6 real RESCO training cities = **14 training cities**, roster action_dim spread
2/3/4/5 (holdout 8), vs. the 3-city comparison roster's 26 intersections. Verified before
launching, given §25's silent-fallback incident: `resolve_city_configs_and_dims` agrees on
(117, 3, 8) across all 14, and `make_holdout_evaluator` resolves to `city_5_holdout` with
`is_true_holdout=True` — a real holdout, not a compatibility fallback.

**Result.** Identical protocol/seed/budget to the 3-city `fedavg` baseline of §65
(`--dueling --n_step 3 --lr 3e-4 --lr_decay 0.97 --min_lr 1e-5 --pad_to_true_holdout --seed 3
--eval_every 1 --eval_episodes 5`). Run stopped by user request at round 58/63; all numbers below
use the **matched** rounds-21-58 window on both sides, n=38 each:

| | mean(21-58) | std | best round ever |
|---|---:|---:|---:|
| wide (14 cities) | -6304.85 | 1311.43 | **-3451.49** (round 41) |
| narrow (3 cities) | -6110.73 | 1488.81 | -4294.87 |

**Mean: a clean null — |diff|/SE = 0.60**, far below this project's ≥2 bar, with the narrow roster
nominally *ahead*. **Best-round: the wide roster wins** (-3451.49 vs -4294.87, ~20% better) — the
best true-holdout round anywhere in this document.

**How to read the split.** The best-round edge is a single round out of 58 in a run whose rewards
swing from -3451 to -9588. §51/§52 established precisely this pattern (good policies are
*reachable* by ordinary gradient steps but not *retained*), and §69 saw the same thing inside the
fine-tune lever. A better single peak is therefore weak evidence of a better basin; the mean is the
more robust statistic and it says nothing changed. Worth noting the wide run's best came at round
41 and its second-best stretch was rounds 50-52, i.e. late — so "wide roster needs more rounds" is
not fully excluded by stopping at 58, but 38 matched rounds showing no mean separation makes a
large late effect unlikely.

**Conclusion, and it is a substantive one.** Going from 3 → 14 cities (26 → 116 intersections,
uniform → genuinely mixed 2/3/4-way, action_dim spread 2-5) produced **no mean improvement in
cross-topology generalization**. A 30-city roster behaving differently when 14 behaves like 3 is
not a good bet. **Combined with §70's random-init control, two independent lines of evidence now
point the same way: the binding constraint is not the training data — not its quantity, not its
topological diversity — but the algorithm's failure to retain and transfer what it learns.**
That is a much sharper statement of the project's central negative result than §43-§61's
"generalization gap" framing, and it is the right one to build the paper's argument around.

**Caveats:** single seed (§69 showed seed-to-seed variation here is enormous, so this is
directional, not confirmatory — though note it would take a *large* seed effect to move a
|diff|/SE of 0.60 past 2); stopped at 58/63 rounds by user request, with matched windows used
throughout so no comparison is biased by the early stop; the generated cities are synthetic grids,
so this tests *topological* diversity, not real-world demand-pattern diversity.

**Data:** `results/run_2026_09_01-22_46_01_1690128` (wide, 58 rounds + per-round checkpoints),
`results/run_2026_08_29-07_01_27_1193341` (narrow 3-city baseline, full 63). Rosters:
`environments_wide/`, `environments_grid/`; nets under `sumo_rl/nets/generated/`.

## 72. Three candidate mechanisms for the §70/§71 transfer/retention problem, launched as small
    pilots in parallel, pre-registered here before results are known

**2026-09-04.** §70/§71 converged on a sharper diagnosis than "generalization gap": the algorithm
isn't retaining/transferring what it learns (random-init beat federated-pretrained at fine-tune
time, §70; 3→14 training cities didn't help, §71). Per the user's request, three concrete
mechanisms that could plausibly fix *that specific* problem are being piloted small/cheap, one
seed each, before committing to a bigger run on whichever survives. **Pre-registering the designs
and decision rule here, before any run has finished**, per this project's own standing discipline
(see the |diff|/SE ≥ 2 bar used everywhere else in this doc) — results get added once in.

**A. Does training with `--q_entropy_weight` (already implemented, §54-56) produce a checkpoint
that transfers *better* under fine-tuning than plain FedAvg, even though §55/§56 already showed it
doesn't improve raw federated reward?** Not previously tested — §54-56 only ever measured the
q_entropy-trained checkpoint's own federated-eval reward, never ran it through the §66-70
fine-tune-on-holdout pipeline. New training run: `environments_c1_4_6`, seed 3,
`--dueling --n_step 3 --pad_to_true_holdout --q_entropy_weight 0.05` (the value that survived
§55/§56), `--rounds 20` (matches an existing checkpoint round number so the comparison arm below
needs no rerun) — otherwise identical to the §70/§71 baseline run's config
(`results/run_2026_08_29-07_01_27_1193341`). Then fine-tune its round-20 checkpoint with the exact
§66-70 protocol (`diagnostics/finetune_on_holdout.py --rounds 8 --phase1_rounds 4 --phase2_lr 1e-5
--local_episodes 2 --n_variants 5 --seed 3`). Three-way comparison at matched round 20: this new
qew-pretrained arm vs. plain-fedavg-round-20 fine-tuned (new fine-tune run, reusing the *existing*
`global_round_020.pth` from the baseline run — no retrain needed) vs. random-init fine-tuned
(reusing §70's existing result directly — architecture is round-independent, so that arm doesn't
need to be re-run at round 20 specifically).

**B. Shrink-and-perturb (Ash & Adams 2020) before fine-tuning.** New `--shrink_alpha`/
`--perturb_std` flags added to `diagnostics/finetune_on_holdout.py` this session: right before the
fine-tune burst starts (NOT before the zero-shot eval, which stays comparable to every past
number), each pretrained weight tensor `W` becomes `shrink_alpha*W + perturb_std*std(W)*noise`.
Tests §70's actual anomaly directly — if pretrained-then-finetune loses to random-init-then-
finetune because the pretrained checkpoint has lost plasticity (locked into an overconfident state,
§32-34), partially shrinking+perturbing it toward a fresher init before fine-tuning should recover
some of random-init's advantage while keeping the pretrained features, landing somewhere between
the plain-pretrained arm (-693.84) and the random-init arm (-406.85) rather than at either extreme
(or beyond either, which would itself be informative). Pilot: `global_round_039.pth`
(the exact checkpoint §70 used), `shrink_alpha=0.5 perturb_std=0.1`, otherwise identical protocol
to §70 (`--rounds 8 --phase1_rounds 4 --phase2_lr 1e-5 --local_episodes 2 --n_variants 5 --seed 3`).

**C. `--fedavg_blend` (Reptile-style damped server update) — implemented since at least
2026-08-15, cited in the CLI help, never once tested anywhere in this document.**
`federated/parallel_server.py`/`server.py`: `agg_state = blend*agg_state + (1-blend)*prev_global`
each round, `blend=1.0` (default) an exact no-op. This is mechanically the "meta-learning" lever
discussed with the user — a damped step toward each round's aggregate optimizes the global model to
be a good *starting point for local adaptation* rather than a fixed policy good on average, which
matters more now that fine-tuning (§66-70) is the thing that actually gets deployed downstream.
Pilot: `environments_c1_4`, seed 3, `--dueling --n_step 3 --pad_to_true_holdout --rounds 20
--fedavg_blend 0.5`, otherwise identical to the existing seed-3 baseline
(`results/run_2026_08_18-19_46_23_818099`, §43/§46: best=-2855.95, mean=-6624.90) — no rerun needed
for the baseline side of this comparison.

**Decision rule (agreed pattern, same bar used throughout this doc):** each pilot is single-seed,
read as a lead not a result. Whichever of A/B/C shows a real lead on this cheap pilot goes to
multi-seed validation before any larger training commitment; a mechanism that doesn't clear even a
single-seed lead here is deprioritized without further seeds, consistent with how this document has
handled every other candidate lever (§37, §41, §54, §65).

**Status: all three finished 2026-09-04/05 — B and C are clean single-seed misses, A's real
comparison (the fine-tune step, not the raw pretrain reward) came back close to a wash.**

- **B (shrink-perturb, `shrink_alpha=0.5 perturb_std=0.1`):** best round -1985.37, final round
  -4922.88 — both worse than the zero-shot baseline it started from (-4294.87), and far worse than
  either of §70's existing arms (pretrained -693.84, random-init -406.85). Clean miss, deprioritized
  per the decision rule above.
- **C (`--fedavg_blend 0.5`, environments_c1_4, 20 rounds):** best -5414.22, mean -7507.08, vs. the
  existing seed-3 baseline's best -2855.95 / mean -6624.90 — worse on both measures, single seed.
  Clean miss, deprioritized.
- **A (q_entropy=0.05 pretrain on environments_c1_4_6, round-20 checkpoint, then the standard
  §66-70 fine-tune protocol):** the three-way comparison at matched round 20 — plain-FedAvg
  pretrained→fine-tuned: best -0.41, final -0.49; q_entropy=0.05 pretrained→fine-tuned: best -2.88,
  final -114.44; random-init→fine-tuned (§70, reused): -406.85. **Plain FedAvg remains the best
  pretraining choice at this checkpoint round, and both real-pretraining arms clearly beat
  random-init here** — note this does NOT reproduce §70's finding at round 39, where random-init
  won; round 20 vs. round 39 is itself a candidate explanation (round 39 may already be past the
  point where more federated training starts hurting retention, consistent with §70's own
  round-63-worse-than-random finding), not yet disentangled.

**Net effect on the standing question:** none of A/B/C reversed the §70/§71 diagnosis. Per the
agreed decision rule, this closes out B and C without further seeds; A's own next step (why does
round 20 disagree with round 39 on pretrained-vs-random) is a new, narrower open question, not
pursued further as of this writeup in favor of §73 below.

## 73. Algorithm swap (DQN → PPO / Munchausen-DQN): three short pilots, none beat DQN yet

**2026-09-04/05.** Direct response to the user's question "can we keep FedAvg but replace DQN with
something that works better for this task" (prompted by §70's retention-failure diagnosis and the
observation that DQN's `argmax(Q)` policy can collapse into the confident-lock-in failure mode,
§32-34/§51-57, in a way a stochastic policy structurally can't). FedAvg itself is untouched in all
of this — only the local agent/network changes.

**Implemented:** `agents/ppo.py` (on-policy actor-critic, clipped surrogate + GAE + entropy bonus,
reuses the existing attention trunk via new `policy_head`/`ac_value_head` outputs on
`NeighborAttentionQNetwork`) and `agents/munchausen_dqn.py` (off-policy — same replay buffer/
sample-efficiency as DQN, unlike PPO — Boltzmann policy over Q with an entropy-regularized soft-
Bellman target, Vieillard et al. 2020). Both match `DQNAgent`'s external interface exactly, so
`federated/client.py`/`FederatedServer` needed zero changes; a new `--algo {dqn,ppo,munchausen}`
flag selects the agent in both the sequential and `--parallel` paths. Two real pre-existing bugs
found and fixed along the way: `federated/server.py` and `federated/parallel_server.py` both
hardcoded `global_model.q.state_dict()`/`.q.parameters()` (DQNAgent-specific attribute access) for
checkpoint-saving and weight-norm logging, which would crash for any non-DQN agent — switched to
the already-existing agent-agnostic `state_dict()` interface. Also added `--d_model`/`--n_heads`
(previously hardcoded at 128/4) and `--munchausen_temp`/`--munchausen_alpha` as CLI flags.

**Results so far, all `environments_c1_4_6`, seed 3, true holdout:**

| config | rounds | best | mean |
|---|---:|---:|---:|
| DQN + q_entropy=0.05 (baseline, §72 pilot A) | 5 (of 20) | **-5933.60** | **-8016.66** |
| DQN + q_entropy=0.05 (same run, full budget) | 20 | -3288.73 | -6093.66 |
| PPO (default hyperparams) | 20 | -7273.83 | -9382.94 |
| Munchausen-DQN (default: temp=0.03, alpha=0.9, d_model=128) | 5 | -7198.59 | -8539.36 |
| Munchausen-DQN (d_model=512, n_heads=8 -- "big model" check) | 5 | -8417.92 | -9611.91 (got *worse* every round after round 1) |

**Reading:** neither alternative has beaten plain DQN yet, at either matched budget tested.
PPO's shortfall has a known, uncontrolled confound — it's on-policy (discards each round's
rollout after one use) while DQN reuses a persistent replay buffer, so at this project's standard
tiny `--local_episodes 2`, DQN gets far more gradient signal per round for reasons that have
nothing to do with which algorithm suits the task better; not yet tested with a larger episode
budget that would remove this confound. Munchausen-DQN has no such confound (same off-policy
replay-buffer training as DQN) and still lost at matched 5-round budget with default
hyperparameters — a real, if preliminary, negative data point. The "bigger model" variant is the
more interesting finding: capacity did not help and the run actively degraded round-over-round,
suggesting more parameters without more data/rounds to fit them may hurt at this tiny budget
rather than being neutral.

**Not yet a verdict on either algorithm** — only default/one-off hyperparameters have been tried
for Munchausen, and PPO hasn't been tested with a fairer (larger) episode budget. Per the user's
explicit steer (2026-09-05, "short training with different model and types of models" — prefer
breadth of many short trials over one long multi-seed replication), the immediate next step is a
broad overnight sweep of short (5-round) trials across Munchausen hyperparameters (temp, alpha,
dueling, n_step, d_model in {64,256}), a plain-DQN capacity check (d_model=256), the untested
`--dueling --n_step 3 --q_entropy_weight 0.05` combo, and one PPO run with `--local_episodes 8` to
directly test the on-policy sample-efficiency confound — see the batch launched immediately after
this section for the exact job list and results as they land. The higher-value but slower §70
multi-seed replication (random-init vs. pretrained across more seeds) remains queued but
deprioritized for tonight per that same steer.

**Overnight sweep, batch 1 (Munchausen temperature/alpha, 5 rounds each, environments_c1_4_6,
seed 3) — first real lead found:**

| config | best | mean |
|---|---:|---:|
| DQN+qew baseline (rounds 1-5, reused from above) | **-5933.60** | -8016.66 |
| Munchausen temp=0.1, alpha=0.9 | -7932.27 | -9127.86 |
| **Munchausen temp=0.01, alpha=0.9** | -6382.16 | **-7490.44** |
| Munchausen temp=0.03, alpha=0.5 | -8016.12 | -9097.92 |

`temp=0.01` (crisper/less-soft target than the paper-default 0.03 tried earlier) is the first
config in this entire algorithm-swap effort (this section, all of PPO and default-hyperparameter
Munchausen) to beat the DQN baseline on any measure — it wins on mean reward (-7490.44 vs
-8016.66) though still loses on best-round (-6382.16 vs -5933.60). Single trial, no seed
replication yet — read as a lead, not a result, same standing caution as everywhere else in this
document. Also observed directly in this batch: both temp=0.1 and alpha=0.5 showed the
confident-lock-in signature mid-run (std collapsing to 1.8-5.7 across rounds 1-3) then escaped it
by round 3-4 (std back up to 150-175) -- the same lock-in/escape pattern already documented at
length in §32-34/§51-53, now also reproduced under Munchausen-DQN, not just plain DQN.

**Batch 2 results — a real winner: `temp=0.01 + n_step=3` beats DQN+qew on BOTH measures:**

| config | best | mean |
|---|---:|---:|
| DQN+qew baseline | -5933.60 | -8016.66 |
| Munchausen temp=0.01 + dueling | -9738.03 | -9862.08 (locked the entire run, dud) |
| **Munchausen temp=0.01 + n_step=3** | **-5514.84** | **-6561.87** |
| Munchausen temp=0.005 (no n_step) | -6516.09 | -7286.82 |

`temp=0.01 + n_step=3` beats the baseline on both best-round and mean, and was still improving
every single round through round 5 (round-by-round: -9599.70, -6024.02, -5925.14, -5745.67,
-5514.84 — monotonically improving, no lock-in, no relapse) — the cleanest trajectory of any
config tried in this document's algorithm-swap effort. Dueling, by contrast, actively hurt this
combo: `temp=0.01 + dueling` locked immediately (std 24-33 every round) and never escaped.
Single trial, not yet replicated. **Launched next: the same config extended to the full 20-round
budget (fair comparison to DQN's own 20-round numbers, not just its 5-round ones), plus 2 more
seeds (7, 11) at 5 rounds for a quick robustness check before reading too much into one seed.**

**Batches 3-4 results — the seed-3 win does NOT replicate; at full budget even seed 3 is a wash,
not a win. This is the same "single-seed doesn't survive scrutiny" pattern this document has hit
repeatedly (§11→12, §30→31, §46→47), now hitting the algorithm-swap effort too.**

| seed | rounds | best | mean |
|---|---:|---:|---:|
| 3 (original) | 5 | -5514.84 | -6561.87 |
| 3, extended | 20 | -3592.65 | -6065.33 |
| 7 | 5 | -7879.46 | -8571.60 |
| 11 | 5 | -9550.65 (locked most of the run) | -10015.82 |
| 17 | 5 | -6529.73 (late escape, round 5 only) | -9302.95 |
| *(for reference)* DQN+qew, seed 3, 20 rounds | 20 | -3288.73 | -6093.66 |

**Seeds 7, 11, and 17 all failed to reproduce seed 3's clean, monotonic, early improvement** — 11
stayed confidently locked for 4 of 5 rounds, 17 only escaped on its very last round, 7 never
escaped at all. **And at the full 20-round budget, seed 3 itself stops looking like a win**: best
-3592.65 vs DQN+qew's -3288.73 (DQN slightly ahead), mean -6065.33 vs -6093.66 (a statistical
wash, not a real difference) — plus the same late-training regression pattern documented
throughout this project (peaked at round 9, degraded through round 20, ending at -8457.57).
**Reading: `temp=0.01 + n_step=3`'s batch-1/2 result was a favorable single-seed draw, not a real
property of the config.** Two more findings from the same batch, both useful negatives:
**n_step=3 alone, added to plain DQN+q_entropy without Munchausen, produces no change**
(best -5945.46, mean -8173.02, statistically indistinguishable from the -5933.60/-8016.66
baseline) — the apparent n_step boost was specific to the Munchausen+seed-3 combination, not a
general n_step effect. **PPO with a 4x larger episode budget (`--local_episodes 8`) partially
closes its own gap** (best -8795.28 vs -10190.73 at `--local_episodes 2`, matched 5 rounds) —
confirming the on-policy sample-inefficiency confound diagnosed earlier is real and at least
partially explains PPO's poor showing — but even with 4x the episodes PPO remains far behind
every DQN-family result at the same round count.

**Standing net result after one full night of algorithm-swap experimentation (PPO, Munchausen
default/temp-swept/architecture-combined, capacity checks): no tested alternative has produced a
seed-robust improvement over plain DQN+q_entropy.** The one lead that looked real (temp=0.01+
n_step=3) evaporated under both seed replication and extended budget. This is itself a
meaningful, if negative, result — worth treating with the same weight as this project's other
well-replicated negatives (§27/§65's aggregation-strategy sweep, §71's roster-diversity test)
rather than as "insufficiently explored."

**Batch 5 — a real 3-seed comparison (not single-seed anecdotes) and a capacity-axis check on
plain DQN itself. This reframes the whole night's "DQN+qew baseline" reference point.**

| algo | seed | best | mean |
|---|---:|---:|---:|
| DQN+qew | 3 | -5933.60 | -8016.66 |
| DQN+qew | 7 | -9141.15 | -9396.41 |
| DQN+qew | 11 | -9008.52 | -9463.45 |
| **DQN+qew, 3-seed average** | — | **-8027.76** | **-8958.84** |
| Munchausen-default | 3 | -7198.59 | -8539.36 |
| Munchausen-default | 7 | -7885.15 | -8806.43 |
| Munchausen-default | 11 | -8701.05 | -9394.84 |
| **Munchausen-default, 3-seed average** | — | **-7928.26** | **-8913.54** |

**The seed-3 DQN+qew number this entire section has been comparing everything against
(-5933.60/-8016.66) was itself a favorable single-seed outlier, not a representative baseline** —
seeds 7 and 11 both land around -9000 to -9500 on both measures, close to Munchausen-default's own
range. Averaged across 3 seeds, DQN+qew and Munchausen-default are statistically indistinguishable
(within ~100 points on both measures, dwarfed by the ~1800-point seed-to-seed spread on DQN's own
side) — **neither algorithm has a real edge over the other once the comparison is done fairly**.
This retroactively weakens every earlier single-seed comparison in this section that used seed 3's
DQN number as "the baseline to beat," including the original PPO/Munchausen-default results
reported above (§73's opening table) — they were being compared against an unusually good DQN
roll, not a typical one.

**Capacity-axis check on plain DQN+qew itself (seed 3), completing the picture started on
Munchausen (`d_model=512` failed) and PPO (untested):**

| d_model | best | mean |
|---|---:|---:|
| 64 | -10112.25 (locked the entire run, clean dud) | -10179.30 |
| **128 (project default)** | **-5933.60** | -8016.66 |
| 256 | -7524.11 | -8959.30 |

Both deviations from the existing default (128) made things worse on this seed — smaller
catastrophically (immediate, unbroken lock-in), larger moderately. Combined with Munchausen's
512-parameter failure earlier in this section, **every capacity variation tried across every
algorithm tonight (dqn, munchausen) underperformed the existing 128-width default** — a
consistent, if narrow (single-seed-per-point, capacity only tested on DQN at seed 3), signal that
this project's existing architecture size is not obviously undersized or oversized for this task.

**Overall verdict for the night's algorithm-swap campaign, revised in light of batch 5:** the
honest finding is not "DQN beats every alternative" — it's that **at this 5-round budget, and once
compared fairly across multiple seeds, DQN+q_entropy, Munchausen-DQN, and PPO (with a large enough
episode budget) all land in roughly the same performance range, with enormous seed-to-seed
variance dominating any single-seed "winner."** No architecture or capacity change tried
(dueling, n_step alone, d_model 64/256/512) moved any algorithm meaningfully off that range either.
This is consistent with — and adds algorithm-choice as a third axis to — this project's standing
central finding (§70/§71): the binding constraint is not which algorithm or how much capacity is
used, it's the shared training dynamic (confident lock-in, cross-topology generalization) that
appears to affect all of them similarly.

**Batch 6 (final for the night) — the same 3-seed comparison extended to the full 20-round
budget. This is the rigorous, statistically-grounded version of everything else in this
section, and it confirms the batch-5 verdict rather than overturning it:**

| algo | seed | best | mean(1-20) |
|---|---:|---:|---:|
| DQN+qew | 3 | -3288.73 | -6093.66 |
| DQN+qew | 7 | -6406.89 | -8147.82 |
| DQN+qew | 11 | -7752.10 | -9252.74 |
| **DQN+qew, 3-seed avg** | — | **-5815.91 (std 2289.6)** | **-7831.41 (std 1603.1)** |
| Munchausen-default | 3 | -6349.36 | -7862.28 |
| Munchausen-default | 7 | -6155.44 | -7817.16 |
| Munchausen-default | 11 | -6802.57 | -8609.05 |
| **Munchausen-default, 3-seed avg** | — | **-6435.79 (std 332.1)** | **-8096.16 (std 444.7)** |

**|diff|/SE = 0.46 (best-round), 0.28 (mean)** — both far below this project's own ≥2
significance bar, at the full 20-round budget, with real (if small, n=3) multi-seed grounding.
**DQN+q_entropy and Munchausen-DQN (default hyperparameters) are statistically indistinguishable
at this budget.** DQN's own average nominally leads on both measures, but the difference is
dwarfed by DQN's seed-to-seed spread.

**A genuinely interesting secondary finding, independent of the "no significant difference"
headline: Munchausen-DQN's seed-to-seed variance is roughly 5-7x smaller than DQN's** (best-round
std 332.1 vs 2289.6; mean std 444.7 vs 1603.1) — DQN got one great seed (3: best -3288.73) and two
much worse ones (7, 11: best -6407/-7752, a >2x spread within DQN's own three runs), while
Munchausen's three seeds all land within a tight -6155 to -6803 band. **Munchausen-DQN may trade a
slightly worse average for substantially more consistent, predictable performance across
training seeds** — not tested rigorously enough here to claim this confidently (n=3 per side), but
a concrete, specific hypothesis worth a dedicated multi-seed variance comparison in a future
session, distinct from the "which has the better mean" question this section has focused on.

**Overall verdict for this document's first algorithm-swap campaign, final for tonight:** no
algorithm change (PPO, Munchausen-DQN across several hyperparameter/architecture/capacity
variants) produced a statistically supportable improvement over plain DQN+q_entropy, at either a
5-round or 20-round budget, once compared fairly across multiple seeds rather than single
anecdotes. The practical recommendation following from this: **keep DQN+q_entropy as the standing
default** (no replacement earned its keep), but the Munchausen-DQN consistency observation above
is worth a dedicated follow-up given how much this whole document's instability narrative
(§32-34/§51-57) has been about variance and lock-in specifically, not just mean reward.

## 74. "Upgraded DQN" (BatchNorm1d + relu6/leaky_relu): tested, statistically tied with baseline —
    a third confirmation that network-internals tweaks don't touch this project's instability

**2026-09-05.** User request, following directly from §73's algorithm-swap campaign: keep DQN, but
modify the network itself — add BatchNorm1d and swap ReLU for relu6/leaky_relu — and name it
"Upgraded DQN". Implemented in `agents/networks.py` (`NeighborAttentionQNetwork` gains
`use_batchnorm`/`activation` params; a new `_FlattenBatchNorm1d` wraps `BatchNorm1d` so it accepts
both the `(B, C)` own-intersection tensors and `(B, K, C)` neighbor tensors uniformly) and wired
through as `--batchnorm`/`--activation {relu,relu6,leaky_relu}`, `--algo dqn` only. At the
defaults (`use_batchnorm=False, activation="relu"`) this is an exact behavioral no-op — verified.

**Literature context, checked before running anything:** BatchNorm is notably absent from the
DQN/Rainbow lineage (Hessel et al. 2018's "what actually works" combination is Double DQN +
prioritized replay + dueling + multi-step + distributional RL + NoisyNets — no BatchNorm). The
documented reason: RL's replay-buffer/policy-drifting data isn't i.i.d. the way BatchNorm's
fixed-input-distribution assumption expects, and single-observation inference (batch size 1)
forces a train/eval-mode split vision applications don't usually hit as sharply. LayerNorm has
fared better in RL for exactly this reason (DreamerV3, several SAC/TD3 implementations). Expectation
going in was calibrated toward "plausibly neutral-to-negative," not "should help."

**A real bug found and fixed before any training compute was spent on it**: nothing in this
codebase had ever called `.eval()`/`.train()` on the network — never needed to, since attention/
dueling/actor_critic heads are all mode-insensitive. `BatchNorm1d` is not: it raises on batch size
1 in train mode, and single-observation action selection (`_greedy_action_batch`, `q_values`,
`federated/evaluator.py`'s `model.act()`) happens on essentially every tick. Confirmed the crash
directly, then fixed it in `agents/dqn.py`: `self.q.eval()` before any inference-only forward
pass, `self.q.train()` at the start of `optimize()`, and `self.q_target` permanently in `eval()`
(never trained by backprop; Polyak averaging only touches `.parameters()`, not BatchNorm's
running-stat buffers, so `q_target`'s BN stats are hard-synced at each `load_state_dict()`/hard-
copy point rather than smoothly Polyak-averaged — a documented simplification, moot when
`use_batchnorm=False`). Verified via a synthetic single-intersection (batch-size-1-every-tick)
training loop before spending any real SUMO compute on it.

**Result (3 seeds — 3, 7, 11 — 5 rounds, `environments_c1_4_6`, true holdout, `q_entropy=0.05`,
identical protocol to §73's batch 5, `--batchnorm --activation leaky_relu`):**

| config | best (3-seed avg) | mean (3-seed avg) |
|---|---:|---:|
| DQN+q_entropy (§73 baseline) | -8027.76 (std 2289.6) | -8958.84 (std 1603.1) |
| Munchausen-DQN default (§73) | -7928.26 (std 332.1) | -8913.54 (std 444.7) |
| **Upgraded DQN (BatchNorm+LeakyReLU)** | **-7727.85 (std 1220.5)** | **-9159.10 (std 382.0)** |

**|diff|/SE = 0.24 (best-round), 0.38 (mean) against the DQN baseline** — both far below this
project's ≥2 bar. **Statistically tied, same conclusion as Munchausen-DQN.** BatchNorm+LeakyReLU
neither helped nor hurt in any supportable way.

**Directly on point for the literature question**: the confident-lock-in failure mode
(§32-34/§51-57) showed up under Upgraded DQN in one of its most extreme forms yet — seed 11 hit
**exactly zero variance for two consecutive rounds** (std=0.0000 both times, byte-identical reward
across all 5 eval episodes on both rounds 3 and 4) before finally escaping on round 5.
**BatchNorm did not prevent, reduce, or visibly delay this lock-in** — consistent with the
literature's skepticism that BatchNorm addresses RL-specific instability, and now a third
independent confirmation (after PPO and Munchausen-DQN in §73) that tweaking the network's
internals — algorithm, capacity, or now normalization/activation — doesn't touch this project's
central instability mechanism. Whatever's driving the confident lock-in appears to sit in the
training *dynamic* (off-policy bootstrapping against a non-stationary, federated-aggregated
target), not in anything fixable by changing what the network itself looks like.

**Recommendation, extending §73's:** no network-architecture change tested so far (dueling,
n_step, capacity 64/256/512, and now BatchNorm/activation) has earned a place ahead of the
existing plain-ReLU, no-batchnorm default. Keep it.

**CORRECTION, 2026-09-05, found while implementing §75 below:** the batchnorm runs above had an
uncontrolled confound. `NeighborAttentionQNetwork`'s `_mlp_block` inserts a `_FlattenBatchNorm1d`
module between every Linear and its activation when `use_batchnorm=True`, which shifts the plain
(non-dueling) head's appended output Linear from state-dict key `head.4.weight` to `head.6.weight`.
`federated/aggregation.py::head_key_names()` still hardcodes `"head.4.*"`, so **masked-head
aggregation silently found no matching key and fell back to plain full-state FedAvg for every
`--batchnorm` run above, while the DQN+q_entropy baseline it was compared against used real
masked-head aggregation.** Fixed in `federated/parallel_server.py`/`experiments/
federated_training.py`: `use_masked_head` (and the dueling head-key lookup) are now explicitly
forced off whenever `use_batchnorm=True`, matching the existing PPO precedent, so this is a
controlled, documented choice going forward rather than a silent accident. **Does this change
§74's conclusion?** Probably not by much, and the direction argues the null result understates
Upgraded DQN's case if anything: it was handicapped by silently losing whatever benefit masked-head
aggregation provides at this 3-city roster size (documented elsewhere in this file as shrinking
with roster size, `|diff|/SE` 3.42→0.71→0.23 going 2→3→7 cities, so plausibly small but not zero
here) — not re-run given the small expected effect size and this session's time budget, but flagged
so this comparison isn't cited as fully clean.

## 75. "Deeper DQN": more Linear layers in the own/neighbor feature encoders, launched as an
    autonomous multi-hour campaign (user handed over full run/stop authority for ~8h)

**2026-09-05.** Direct follow-up to §73/§74: with algorithm swaps (PPO, Munchausen-DQN) and
network-internals changes (BatchNorm, activation) both landing as statistical ties, the user asked
for the next axis — network **depth** (distinct from the capacity/width axis already tested via
`d_model` in §73's batch 5, which found 64/256/512 all worse than the default 128) — and handed
over autonomous run/stop/pivot authority for approximately 8 hours ("you are chief and in
command... I'm waiting for a promising result when i come back").

**Implementation:** `NeighborAttentionQNetwork` gains `encoder_depth: int = 2` (default reproduces
the original 2-Linear `own_encoder`/`neighbor_encoder` exactly), applied to `own_encoder`,
`neighbor_encoder`, and `pool_head` (the `head_fix=False` mean-pooling alternative) via the
existing `_mlp_block` helper. **Deliberately NOT applied to `self.head`'s own depth** — its
structure is depended on by masked-head aggregation's fixed `head.4.*` key lookup (exactly the
class of bug the §74 correction above just found for BatchNorm); deepening the encoders instead of
the head trunk gets a genuine "more layers" test without reintroducing that same confound. Wired
as `--encoder_depth`, `--algo dqn` only, through both training paths. Smoke-tested (synthetic
shapes + a real tiny `--parallel` run) before committing to real comparison compute.

**Result (3 seeds -- 3, 7, 11 -- 5 rounds, `environments_c1_4_6`, `q_entropy=0.05`, identical
protocol to §73/§74's comparisons): depth hurts, monotonically, same pattern already seen on the
width axis (§73 batch 5: `d_model` 64/256/512 all worse than the 128 default).**

| config | best (3-seed avg) | mean (3-seed avg) | |diff|/SE vs. depth=2 (best / mean) |
|---|---:|---:|---:|
| encoder_depth=2 (baseline, existing default) | -8027.76 (std 2289.6) | -8958.84 (std 1603.1) | — |
| encoder_depth=3 | -8156.41 (std 1311.3) | -9520.18 (std 212.3) | 0.10 / 1.15 |
| encoder_depth=4 | -9355.51 (std 948.4) | -9907.45 (std 383.7) | 1.12 / **1.82** |

`encoder_depth=4`'s mean comparison (1.82) is the closest any architecture change tested this
session has come to this project's ≥2 significance bar — still short of it, but the monotonic
trend (depth 2 > 3 > 4 on both measures) is clean and consistent with the width-axis finding.
**Working hypothesis: more parameters (whether via width or depth) need more gradient steps to
pay off than this project's tiny 5-round/2-episode screening budget provides** — directly
analogous to how DQN's own reward jumps dramatically between the 5-round screen and the 20-round
full budget (§73's own baseline: best -5933.60 at round 5 vs. -3288.73 at round 20, same seed).
**Testing this directly: `encoder_depth=3` (the gentler of the two, closer to baseline) extended
to the full 20-round budget, seeds 3 and 7, launched in parallel with the next investigation
branch below.**

## 76. A genuinely different architecture, not just deeper MLPs: stacked multi-layer neighbor
    attention

**2026-09-05, same autonomous session as §75.** §75's own result argues against "deeper MLP" as
the right kind of bigger model — capacity added as more Linear layers in the *feature encoders*
hurt monotonically, the same direction already seen for raw width (`d_model`). Per the user's own
framing ("maybe a bigger model with a different architecture"), the more principled next
experiment is adding capacity somewhere structurally different: **the neighbor-attention
mechanism itself currently does exactly one round of attention** (each intersection's own
embedding attends over its neighbors' embeddings once, then the result is concatenated and fed
through the head trunk). A genuinely different architecture — closer to how a real Transformer
block stacks — lets that own-embedding attend over neighbors **multiple times**, each round
refining the representation before the head trunk sees it, rather than adding depth to a part of
the network (the raw-feature encoders) that has no access to neighbor information at all until
after attention already happened once.

**Implementation:** `NeighborAttentionQNetwork` gains `n_attn_layers: int = 1` (default reproduces
the original single-attention-pass design exactly). Each intersection's own embedding does
`n_attn_layers` independent (separately-weighted, `nn.ModuleList`) rounds of attention over its
neighbors before the head trunk sees it; neighbor keys/values stay fixed across rounds, only the
query (a running own-representation) is iteratively refined -- simpler than a full stacked
Transformer encoder but a genuine capacity/architecture change, distinct from §75's encoder depth.
No masked-head-aggregation confound this time (verified directly: `head.4.*` keys untouched, since
only attention module structure changed, not `self.head`). Wired as `--n_attn_layers`, `--algo dqn`
only. Smoke-tested before real comparison compute.

**Result (3 seeds -- 3, 7, 11 -- 5 rounds, same protocol as §75): the FIRST architecture change all
session pointing in the right direction, not null/negative -- but not yet significant, and needs
more seeds before trusting it (this document's own standing lesson, most recently relearned in
§73's `temp=0.01+n_step=3` mirage).**

| config | best (3-seed avg) | mean (3-seed avg) | |diff|/SE vs. baseline (best / mean) |
|---|---:|---:|---:|
| baseline (n_attn_layers=1) | -8027.76 (std 2289.6) | -8958.84 (std 1603.1) | — |
| **n_attn_layers=2** | **-5961.51 (std 2761.7)** | **-7915.93 (std 1980.2)** | 1.08 / 0.84 |
| n_attn_layers=3 | -7866.58 (std 1237.9) | -9158.64 (std 778.1) | 0.13 / 0.31 (back to tied) |

`n_attn_layers=2` specifically (not "more attention is generally better" -- 3 layers lands back at
a wash) shows a real positive direction on both measures, driven partly by seed 11 hitting
**-2842.85** at round 3 -- the single best result of any short (5-round) pilot anywhere in this
session, across every algorithm and architecture tried. Still well short of the ≥2 significance
bar and the seed-to-seed spread is large (std 2761.7 on best-round, comparable to §73's own DQN
baseline spread). **3 more seeds (17, 21, 25) launched immediately to build toward a 6-seed sample
before treating this as more than a lead** -- this is exactly the seed-count and confidence level
(3 seeds, one dramatic escape) that §73's `temp=0.01+n_step=3` had before it evaporated on
replication, so the same caution applies here until more data comes in.

**Seed-expansion result (seeds 17, 21, 25 added -- 6 seeds total): the lead did NOT survive, exact
same pattern as §73's `temp=0.01+n_step=3` mirage.**

| n seeds | best (avg) | mean (avg) | |diff|/SE (best / mean) |
|---|---:|---:|---:|
| 3 (3, 7, 11) | -5961.51 | -7915.93 | 1.08 / 0.84 |
| **6 (3, 7, 11, 17, 21, 25)** | **-7551.43 (std 2492.8)** | **-8826.80 (std 1605.7)** | **0.33 / 0.16** |

Seeds 17/21/25 were all unremarkable (best -8597 to -9734) -- none came anywhere near seed 11's
-2842.85 escape. Adding them pulled the average almost all the way back to baseline (-8027.76
best / -8958.84 mean), collapsing |diff|/SE from a suggestive 1.08/0.84 down to a negligible
0.33/0.16. **`n_attn_layers=2` is not a real win -- the 3-seed result was one lucky seed, not a
property of the architecture.** This is now the THIRD time in this session/document that a
promising few-seed lead with one dramatic outlier evaporated on replication (temp=0.01+n_step=3,
§73; and now this) -- strong, repeated evidence that this project's per-seed variance is simply
too large for anything under ~5-6 seeds to be trustworthy, regardless of how clean the story looks.

**Combination screens (single-seed, seed 3) also both clean misses:**

| config | best | mean |
|---|---:|---:|
| baseline (for reference) | -5933.60 | -8016.66 |
| n_attn_layers=2 alone (seed 3) | -6944.15 | -8523.85 |
| n_attn_layers=2 + n_step=3 | -9137.53 | -9787.65 |
| n_attn_layers=2 + dueling | -9292.84 | -9952.57 |

Both combinations are worse than `n_attn_layers=2` alone on the same seed, let alone the baseline
-- neither `n_step=3` nor `dueling` rescues or compounds with the (already-nulled) attention-
stacking idea. No further seeds warranted per this document's standing decision rule (a config
that doesn't clear even a single-seed screen is deprioritized without replication).

**Combined verdict for the full architecture-search campaign (§73-76): PPO, Munchausen-DQN
(multiple hyperparameter/architecture combinations), BatchNorm+activation, network width
(d_model 64/256/512), network depth (encoder_depth 3/4, confirmed negative at both cheap and full
budget), stacked attention (n_attn_layers 2/3, including combinations with n_step/dueling) -- NONE
produced a seed-robust improvement over the existing DQN+q_entropy, d_model=128, depth=2,
single-attention-pass architecture.** Roughly 25+ training runs across this session. The honest,
well-supported conclusion: **the existing default architecture is already competitive with, or
better than, everything tried against it** -- this is not a failure to find the right tweak yet,
it is now a reasonably well-powered negative result in its own right (multiple independent axes:
algorithm, width, depth, attention structure, normalization, all tested, several with genuine
multi-seed rigor). Consistent with and extending §70/§71's own diagnosis: the project's binding
constraint (confident lock-in, cross-topology retention/transfer failure) does not appear to be
fixable by changing the network's size or structure -- it looks like a property of the training
*dynamic* itself (off-policy bootstrapping against a non-stationary, federated-aggregated target),
which no architecture variant tested here touches.

**Recommendation:** stop searching the architecture axis; it has had a fair, multi-pronged test.
If a future session wants to pursue the confident-lock-in mechanism further, the more promising
untested levers are in the training *procedure* (larger `--local_episodes` per round, curriculum/
warm-up schedules, or a training-time regularizer targeting Q-value confidence more directly than
`--q_entropy_weight` already does) rather than more network-architecture variants.

## §77. Pivoting to the training-procedure axis: `--local_episodes` (never varied in §73-76 --
    always 2). 3-seed screen launched immediately, per this session's own repeated lesson

**2026-09-05, same autonomous session.** Every run in §73-76 used `--local_episodes 2` throughout
-- more environment experience *per round* (as opposed to more rounds, already tested via §75's
20-round extension) is a genuinely untested axis. `--local_episodes 4` (double), baseline
architecture otherwise (`d_model=128, encoder_depth=2, n_attn_layers=1`, no batchnorm), seeds 3/7/11
launched together rather than screening on one seed first -- this session has now seen three
separate few-seed leads (one dramatic outlier each) evaporate on replication (`temp=0.01+n_step=3`
sec 73; `n_attn_layers=2` sec 76 twice), so going straight to 3 seeds is the responsible baseline
rigor here, not caution for its own sake.

**Result: also a null, and the direction (slightly worse on mean) is informative in its own
right.**

| config | best (3-seed avg) | mean (3-seed avg) | |diff|/SE |
|---|---:|---:|---:|
| baseline (`local_episodes=2`) | -8027.76 (std 2289.6) | -8958.84 (std 1603.1) | — |
| `local_episodes=4` | -8194.00 (std 766.2) | -9408.42 (std 277.8) | 0.15 / 0.90 |

Doubling the environment interaction per round (roughly 2x the compute per round, same 5-round
budget) did not help, and trended slightly worse on mean (not significant). **This rules out
"not enough environment experience per round" as the explanation**, the same way §75's full-
20-round extension ruled out "not enough total rounds" for `encoder_depth`. Note the much smaller
cross-seed std here (766.2/277.8 vs. baseline's 2289.6/1603.1) mirrors §76's Munchausen-DQN
observation (smaller variance, not-better mean) -- doubling local experience may be trading peak
performance for consistency, the same open, unconfirmed pattern noted there.

## Final summary for this autonomous session (§73-77): a comprehensively-tested, well-supported
    negative result across algorithm, architecture, and training-procedure axes

**Everything tried, in one place:**

| axis | variants tested | best result found |
|---|---|---|
| Algorithm | PPO, Munchausen-DQN (default + temp/alpha sweep + n_step/dueling combos) | statistically tied with DQN at best (§73) |
| Network width | `d_model` 64, 256, 512 | all worse than the 128 default (§73/§74) |
| Normalization/activation | BatchNorm1d + relu6/leaky_relu | statistically tied (§74) |
| Network depth | `encoder_depth` 3, 4, at both 5-round and 20-round budgets | confirmed worse at both budgets (§75) |
| Attention structure | `n_attn_layers` 2, 3, plus combos with n_step/dueling | briefly looked promising (3-seed), evaporated at 6 seeds (§76) |
| Training procedure | `local_episodes` 4 (double) | null, slightly worse on mean (§77) |

**Roughly 30+ training runs, several with genuine 3-6-seed multi-seed rigor, spanning ~8 hours of
autonomous operation. Not one variant produced a seed-robust improvement over the existing
DQN+q_entropy, `d_model=128`, `encoder_depth=2`, `n_attn_layers=1`, `local_episodes=2` default.**

**This session's own most valuable methodological finding, independent of any specific
architecture question:** three separate few-seed "leads" (`temp=0.01+n_step=3` in §73;
`n_attn_layers=2` twice over in §76) each looked like a real, clean win on 3 seeds, driven by
exactly one dramatic outlier seed, and each collapsed to a null once 3 more seeds were added. This
is now a robustly repeated pattern, not a fluke of any one lever -- **this project's per-seed
variance at this roster/budget is large enough that nothing under ~5-6 seeds should be trusted,
full stop**, regardless of how clean or dramatic a smaller sample looks.

**Standing recommendation:** stop searching architecture and this specific slice of the training-
procedure axis (episode count); both have now had a fair, multi-pronged, multi-seed test with a
consistent negative result. This is fully consistent with and extends §70/§71's own diagnosis --
the project's binding constraint (confident lock-in, cross-topology retention/transfer failure)
is not fixable by changing the network's algorithm, size, structure, or per-round data volume. It
looks like a property of the training *dynamic* itself. Untested directions that remain genuinely
open, in rough priority order: (1) a training-time regularizer that targets Q-value confidence
more directly than the already-tried-and-weak `--q_entropy_weight` (§54-56); (2) a curriculum/
warm-up schedule (e.g. gradually increasing exploration difficulty or topology diversity across
rounds, rather than a fixed roster from round 1); (3) revisiting whether the confident-lock-in
mechanism itself can be directly targeted at the optimizer level (e.g. an explicit Q-value
variance penalty, or periodic partial weight resets timed to when lock-in is detected rather than
on a fixed schedule, extending §41/§42's null result on a *fixed*-interval version of this idea).

## §75 closeout: `encoder_depth=3` extended to the full 20-round budget does NOT catch up --
    depth is a confirmed negative at both budgets, not an underbudgeted one

Testing whether depth's poor 5-round showing was a budget artifact (analogous to how DQN's own
best-round jumps from -5933.60 at 5 rounds to -3288.73 at 20 rounds, same seed) -- it is not.

| | seed 3, 20 rounds | seed 7, 20 rounds |
|---|---:|---:|
| DQN+qew baseline (depth=2) | best -3288.73 / mean -6093.66 | best -6406.89 / mean -8147.82 |
| **encoder_depth=3** | best **-6567.21** / mean **-9278.89** | best **-6892.88** / mean **-8190.92** |

Seed 3 is clearly worse at full budget, not just at the cheap screen (more than double the mean
gap of the baseline); seed 7 is roughly tied. **`encoder_depth` is now a confirmed negative at
both budgets tested** -- extra MLP depth in the feature encoders is a worse architecture for this
task at this scale, full stop, not merely a capacity increase that needed more data to pay off.
This closes out the depth axis. Sharpens the interpretation of §76's still-open `n_attn_layers=2`
lead: if it holds up on more seeds, the story becomes "capacity helps only when added to the part
of the network that sees neighbor information (attention), not when added to raw-feature encoding
depth" -- a genuinely informative distinction, not just "bigger is worse across the board."

## 78. Item 20 (replay-buffer reset on detected lock-in) implemented, verified, 3-seed comparison
    launched -- first of the six genuinely-different-paradigm directions queued after §73-77

**2026-09-05.** Per direct user request, six directions "as far away as possible" from the
algorithm/architecture axis just exhausted (§73-77) were queued in the "Open questions" list below
as items 20-25, to be implemented and validated in that order. This section covers item 20.

**Implementation:** `ReplayBuffer.clear()` + `DQNAgent.clear_replay()`/`MunchausenDQNAgent.
clear_replay()` (also drops in-flight n-step accumulator windows so a partial return can't span
the reset boundary). `ParallelFederatedServer` tracks whether the last round's eval `std_reward`
fell below a new `--lockin_reset_std_threshold` (reusing the exact std<50 screen this document has
used since §49/§50 to flag confident lock-in) and, if so, tells every worker to clear its replay
buffer before the next round via the existing per-round queue message. Tests a specific mechanistic
hypothesis never isolated before: a locked policy's own self-generated, increasingly homogeneous
transitions may be perpetuating the lock via TD-bootstrapping off stale data -- distinct from
`--epsilon_reset_every` (§41/§42, tested, null), which only resets exploration, not the data the
network is actually learning from. `--parallel` only (needs server->worker signaling), 0.0 default
is an exact no-op. Verified end-to-end against real SUMO with a deliberately high threshold (500,
to force triggering): confirmed detection, logging, and all 3 workers clearing on cue, every round,
no crashes, before spending real comparison compute.

**Result: null, same story as §73-77 -- a real, cleanly-tested mechanistic hypothesis, ruled out.**

| config | best (3-seed avg) | mean (3-seed avg) | |diff|/SE |
|---|---:|---:|---:|
| baseline (no reset) | -8027.76 (std 2289.6) | -8958.84 (std 1603.1) | — |
| `--lockin_reset_std_threshold 50` | -7670.36 (std 911.8) | -8689.24 (std 897.4) | 0.30 / 0.38 |

The mechanism triggered as designed (all 3 seeds hit the threshold on round 1, several times each
run -- confirmed directly in the logs) but clearing the replay buffer on detection did not
measurably change outcomes either way. **Rules out the specific hypothesis that a locked policy's
own self-generated, homogeneous transitions are what perpetuate the lock** -- if that were the
main driver, forcing fresh data should have shown a clear effect. Consistent with §51's much
earlier finding that confident lock-in is a secondary factor in the baseline gap, not the primary
one: fixing the lock-in mechanism (this item, and separately `--q_entropy_weight`, §54-56) keeps
not moving the headline number, because the lock-in was never the dominant cause. Item 20 closed
out; moving to item 21.

## 79. Item 21 (SWA-style checkpoint averaging/ensembling at eval time) -- the first genuinely
    promising, training-free result of the entire investigation

**Implementation:** `diagnostics/swa_reeval.py`. Loads N consecutive round checkpoints from a run,
evaluates each individually, then evaluates (a) a straight elementwise weight-average of all N
state dicts through one network (true SWA), and (b) a majority-vote ensemble of N independently-
loaded agents (ties broken by summed Q-value across members) -- against the SAME episode count and
evaluator, so the report is a direct, fair comparison, not just a number in isolation. Reuses
`infer_arch_from_checkpoint` (from `diagnostics/finetune_on_holdout.py`) so it doesn't need to be
told the architecture. **Found and fixed a real, previously-unnoticed regression while building
this**: §76's `attn`/`attn_norm` -> `attn_layers.0`/`attn_norms.0` rename silently broke loading
every checkpoint saved before that commit (a pure key-name issue, not a shape change) -- this
would have hit `--resume` and every other checkpoint-loading diagnostic script too, not just this
new one. Fixed with a `load_state_dict` shim on `NeighborAttentionQNetwork` that remaps the old
keys before delegating to the real load; verified against a synthetic old-style state dict, a
synthetic new-style one, and a real on-disk pre-fix checkpoint.

**First result (rounds 16-20 of the original §73 DQN+q_entropy baseline run, 10 episodes each):**

| | reward |
|---|---:|
| Individual checkpoints (rounds 16-20) | -6223, -4737, **-4229 (best)**, -5699, -6968 |
| Naive mean of the 5 individuals | -5571 |
| **SWA weight-average of all 5** | **-4263** |
| **Majority-vote ensemble of all 5** | **-4324** |

**Both combination methods land almost exactly at the single best individual checkpoint's
performance, without knowing in advance which round was best** -- the practical value proposition
of the whole idea, since in real deployment you can't pick the best round ahead of time. This is
the first result anywhere in this investigation (§32 onward) that looks like a genuine, actionable
win rather than noise. **Not yet confirmed**: single window (one specific 5-round stretch from one
run), only 10 episodes (this document's own convention treats 5-episode/10-episode screens as
optimistic -- §33 -- until re-confirmed at 30). Two follow-ups launched immediately: the same
window re-evaluated at 30 episodes (confirmatory rigor), and a second, independent window (rounds
16-20 of a *different* run -- `encoder_depth=3`, seed 7, §75's 20-round extension -- to test
whether the benefit generalizes across runs/seeds/architectures or was specific to this one
volatile stretch). Results to follow.

**Follow-up 1 (generalization window, `encoder_depth=3` seed 7, rounds 16-20, 10 episodes) is
in -- does NOT replicate, and actively reverses.** This window was far less volatile to begin with
(individual checkpoints -8452, -8490, -8490, -8609, -8925 -- a tight band, nothing like the first
window's -4229-to-6968 spread), so there was less for combination to smooth over. Result:

| | reward |
|---|---:|
| Individual checkpoints | -8452 (best), -8490, -8490, -8609, -8925 |
| Individual mean of means | -8593 |
| **SWA weight-average** | **-8546** (worse than best, roughly at the mean) |
| **Majority-vote ensemble** | **-8945** (worse than *every single individual checkpoint*, including the worst one) |

**Reading:** on a stable window, SWA lands near the mean (unsurprising -- nothing to rescue) and
the ensemble does actively worse than any individual member, not just failing to help. This is
the opposite of the first window's story, and directly matches this document's own recurring
pattern (§11->§12, §30->§31, §46->§47, and item 20/21's own §54 middle-value non-monotonicity):
a striking single-window result that does not hold on a second, independent window. The mechanism
read: combination helps when volatility is high and driven by transient bad rounds surrounding a
good one (window 1), and can hurt when checkpoints are already converged/stable and merely
differ by noise, since averaging/voting adds variance-from-disagreement without a lock-in episode
to cancel out. **Item 21 status: NOT confirmed as a general fix -- it is at best conditional on
being in a volatile stretch, which you can't identify in advance without already having the
per-round eval data that tells you which round was best anyway.** Still waiting on follow-up 2
(the 30-episode re-confirmation of the *original* window) to see whether even that first result
survives more episodes; if it does, the honest framing becomes "helps sometimes, on volatile
windows, no reliable way to know in advance" rather than a general eval-time fix -- a much weaker
claim than the first result suggested test-time-fine-tuning tier (§66-68) would deliver.

**Follow-up 2 (30-episode confirmatory re-eval of the ORIGINAL window) is in -- confirms the
original direction held at higher rigor, one of the few single-window leads in this document to
survive that jump:**

| | reward (30 episodes) |
|---|---:|
| Individual checkpoints (rounds 16-20) | -6083, -4651, **-4002 (best)**, -5715, -6849 |
| Mean of individuals | -5460 |
| **SWA weight-average** | **-4390** |
| **Majority-vote ensemble** | **-4464** |

Both combination methods again land within ~10-11% of the single best checkpoint, clearly ahead of
4/5 individual checkpoints and the naive mean -- unlike the 10-episode-to-30-episode pattern seen
elsewhere (§33's own "screens are optimistic" caution), this specific number did NOT shrink or
reverse going to 3x the episodes.

**Item 21 closeout, combining both follow-ups:** eval-time checkpoint combination is a real effect,
not noise -- but it is *conditional on volatility*, not a general-purpose fix. On the volatile
window (rounds 16-20 of the §73 baseline run, individual checkpoints spanning -4002 to -6849) it
reliably rescues near-best-checkpoint performance. On the stable window (rounds 16-20 of the
encoder_depth=3/seed-7 run, individual checkpoints spanning only -8452 to -8925) it does nothing
useful (SWA) or actively hurts (ensemble, worse than every individual member). **The practical
value proposition originally claimed -- "you get near-best performance without needing to know in
advance which round was best" -- does not actually hold**: telling a volatile window from a stable
one requires the same per-round eval sweep that would let you just pick the best round directly, so
this buys nothing a practitioner doesn't already have once they've done that sweep. **Verdict: a
real, mechanistically-sensible effect (averaging/voting cancels a transient bad round when
neighbors are good; adds noise-from-disagreement when neighbors are already converged and merely
differ by chance) but not a deployable mitigation as originally hoped. Item 21 closed.** Moving to
item 22 (potential-based reward shaping) per the agreed ordering.

## 80. Item 22 (potential-based reward shaping using `max_pressure`'s own formula) implemented,
    3-seed pilot launched

**2026-09-05/06.** Implementation: `TrafficSignal.get_pressure()` (#veh leaving - #veh
approaching, already existed for the standalone `pressure`/`pressure_norm` reward functions and
for §62/63's pressure-observation-feature pilot) is now also exposed per-tick as `{ts}_pressure`
in `sumo_rl/environment/env.py::_get_per_agent_info`. `RewardShapingWrapper`
(`environments/federated_env.py`) gained `potential_weight`/`potential_gamma`, implementing the
actual Ng, Harada & Russell (1999) potential-based form `F(s,a,s') = gamma*Phi(s') - Phi(s)` with
`Phi(s) = potential_weight * {ts}_pressure` -- **mathematically guaranteed not to change the
optimal policy**, for any weight or any Phi, unlike the ad hoc `--reward_shaping_wait_weight`/
`--reward_shaping_stopped_weight` tried once before (sec 44, inconclusive single pilot, no such
guarantee). This isolates a pure learning-*dynamics* effect (denser per-tick signal, correlated
with the exact quantity `max_pressure` itself greedily optimizes) from a different-optimal-policy
effect, which sec 44's ad hoc attempt could not do. New CLI flags: `--potential_shaping_weight`
(0.0 default, exact no-op), `--potential_shaping_gamma` (0.99 default, matching `DQNAgent`'s own
discount -- the invariance guarantee is exact only when these match).

**A real bug was found and fixed before it could contaminate the result, same pattern as sec 65's
clustering bug and sec 79's checkpoint-loading regression:** the initial `_potential_bonus`
implementation defaulted the "no previous tick" case to `phi_old = phi_new`, which gives
`gamma*phi_new - phi_new = phi_new*(gamma-1)` -- NOT zero unless gamma=1, silently injecting a
spurious non-zero bonus on the first tick of every single episode, self-reinforcing over the whole
training run. Caught immediately by a new unit test
(`test_potential_bonus_is_zero_on_first_tick_of_an_episode`) before any real compute was spent --
fixed by explicitly special-casing the missing-entry branch to return exactly `0.0` and only
compute the diff from the second tick onward. Four new tests added
(`tests/test_flag_wiring.py`), all passing, plus a real end-to-end SUMO smoke run (1 round, 3
cities, `--potential_shaping_weight 0.05`) confirming no crash and the config reaching the log as
expected before launching real comparison compute.

**Pilot launched:** 3 seeds (3/7/11) x 2 arms (baseline vs. `--potential_shaping_weight 0.1`), same
protocol as item 20/21's own baseline (`environments_c1_4_6`, `--rounds 5 --local_episodes 2
--pad_to_true_holdout --q_entropy_weight 0.05`, i.e. layered on top of §54's already-adopted
q-entropy improvement rather than plain vanilla FedAvg). `potential_shaping_weight=0.1` chosen so
`Phi(s)`'s typical magnitude (pressure is a small vehicle-count difference, single-to-low-double
digits per intersection) sits well inside the `reward_clip=10.0` window the shaped reward gets
clipped to before the agent ever sees it (sec 57's reward-clip-saturation caution) -- dense enough
to matter, not large enough to dominate or saturate the clip on its own. Results to follow.

**3-seed pilot result: borderline, one measure clears this project's bar and one doesn't --
extending to 6 seeds before drawing any conclusion, per this document's own standing rule.**

| | best-round (3-seed avg) | mean(5 rounds, 3-seed avg) |
|---|---:|---:|
| baseline (`q_entropy_weight=0.05` only) | -9180.0 (std 158.3) | -9515.7 (std 124.3) |
| `+ potential_shaping_weight=0.1` | -8939.8 (std 167.4) | -9285.3 (std 91.1) |
| \|diff\|/SE | 1.47 | **2.11** |

Potential shaping is ahead on both measures, and the mean-reward comparison nominally clears the
project's own |diff|/SE >= 2 bar for the first time on ANY item-2X lever so far (items 20/21 were
both clean nulls, |diff|/SE well under 1). But best-round does not clear it, and this document has
seen a 3-seed pass evaporate on more seeds more times than it has held (§11->§12, §30->§31,
§46->§47, §79's own window-2 reversal) -- a barely-over-2.0 result on one of two measures, at the
smallest seed count this document treats as informative at all, is exactly the profile that has
historically NOT replicated. **Not calling this a finding yet.** Extending to 6 seeds (3/7/11 +
17/21/25) on both arms before any conclusion, matching the rigor already applied to items 20/21.

**6-seed result is in -- CONFIRMED, both measures now clear the bar, and unlike the classic
few-seed-mirage pattern this isn't one outlier seed carrying the average:**

| | best-round (6-seed avg) | mean(5 rounds, 6-seed avg) |
|---|---:|---:|
| baseline | -9296.84 (std 436.97) | -9675.20 (std 333.64) |
| `+ potential_shaping_weight=0.1` | -8602.09 (std 431.33) | -9277.03 (std 126.75) |
| \|diff\|/SE | **2.53** | **2.49** |

Per-seed pairing (baseline -> potential, best-round): seed 3 -9390->-8886, seed 7 -9141->-9166
(the one seed where potential is marginally WORSE, by 0.3%), seed 11 -9009->-8767, seed 17
-10225->-8742, seed 21 -9019->-7972, seed 25 -8997->-8079. **5 of 6 seeds favor potential shaping on
both measures, the 6th (seed 7) is a near-exact tie, not a reversal** -- this is the closest this
document has come to a genuinely broad-based effect rather than one dramatic seed dragging an
average, the exact failure mode that sank the architecture-search leads (§46-47, §76) and this
same item's own §54 middle-value non-monotonicity.

**Item 22 CONFIRMED: potential-based reward shaping using `max_pressure`'s own pressure signal is
a real, replicated, modest improvement -- the first training-time lever anywhere in the item-2X
series (20-25) to clear this project's bar on both measures without single-seed-outlier
dependence.** Magnitude is real but not large: ~4% better mean reward, ~7.5% better best-round --
nowhere near closing the multi-order-of-magnitude gap to `fixed_time`/`max_pressure` (still
thousands of reward units off), but a genuine, mechanistically-motivated, cleanly-tested win where
every other training-time lever tried in this document (aggregation strategies, architecture,
extra features, ad hoc reward shaping, roster diversity, replay-buffer reset) came back null or
negative. Reasonable reading: since `Phi(s)` tracks exactly the signal `max_pressure` itself
greedily maximizes, this shaping term is effectively teaching the DQN a denser, better-aligned
per-tick learning signal without changing what the optimal policy actually is -- consistent with
this document's standing diagnosis (§70/§71) that the core problem is a learning-*dynamics*/
retention failure, not insufficient data or capacity, since a purely dynamics-side intervention
(denser, better-shaped gradient signal) is what moved the needle here. **Caveats:** only one weight
value (0.1) and one budget (5 rounds) tested so far; not yet checked at the extended (63-round)
budget where §58-61 showed budget itself matters a great deal, nor whether a different weight does
better/worse. Not urgent to chase further right now per the agreed item-20-25 ordering (moving to
item 23 next), but flagged as the strongest candidate for a follow-up validation pass once the
queue is worked through.

## 81. Item 23 (recurrent policy) implemented, verified end-to-end, pilot launched

**2026-09-06.** Every architecture tried in §73-76 (wider, deeper, more attention layers) was still
a purely reactive function of one tick's snapshot -- this item gives the shared network an actual
memory of recent ticks, a genuinely different axis (time, not capacity) from the whole architecture
campaign. Bigger build than items 20-22: touches the network, the agent's action-selection/replay/
optimize loop, AND the shared `federated/evaluator.py` (every prior result in this document runs
through that evaluator, so this needed real care).

**Design: "stored state" DRQN (Hausknecht & Stone 2015), not full R2D2-style sequence replay.**
`agents/networks.py::NeighborAttentionQNetwork` gained `recurrent=True` -- a `GRUCell` sits between
the existing own+neighbor feature fusion and `self.head`, same width in and out (`d_model*2`), so
`self.head`'s structure (and the `"head.4.weight"` key masked-head aggregation depends on by name,
§75/§76's own concern) is completely untouched. A new `forward_recurrent(obs, hidden)` method
returns `(q_values, new_hidden)`; the existing stateless `forward()` now raises loudly if called on
a `recurrent=True` network (and `forward_recurrent()` raises if called on a `recurrent=False` one)
-- silently defaulting to zero hidden state on every call would look like it works while quietly
discarding all temporal memory, so this project's standing "loud, not silent" convention
(`RewardShapingWrapper._extract_local_metric`, §10, §24) applies here too.

New `agents/recurrent_dqn.py::RecurrentDQNAgent` (subclasses `DQNAgent`, same interface as
`PPOAgent`/`MunchausenDQNAgent` so it plugs in as `--algo recurrent`). Each transition stores the
hidden state that was ACTUALLY live during rollout going into that tick (`h_in`) and its successor
(`h_out`) -- both captured once in `act_batch`, reused unmodified by both online and target networks
at train time. Simpler than replaying whole episode sequences with burn-in, at the cost of some
staleness (the online network at train time has different weights than whatever produced `h_out`
during rollout) -- an accepted, well-precedented DRQN tradeoff, not a full R2D2 implementation.
Scope cuts, deliberate: `n_step>1` raises `ValueError` (an n-step accumulator window's own
hidden-state bookkeeping across multiple ticks isn't implemented); the standalone diagnostic
scripts (`finetune_on_holdout.py`, `swa_reeval.py`) don't support this agent type yet, matching how
they also don't support `--algo ppo`/`munchausen`.

**A real interface gap was found and fixed before it could produce silently-wrong evaluation
numbers:** `federated/evaluator.py::_policy_action` calls `model.act(obs, explore=False)` once per
`ts_id` per tick with NO `ts_id` passed into `.act()` itself -- fine for every stateless agent, but
a recurrent agent needs to know WHICH intersection's hidden state to advance. Fixed by adding an
accepted-and-ignored `ts_id: Optional[str] = None` parameter to `DQNAgent.act()`/`q_values()`,
`PPOAgent.act()`, and `MunchausenDQNAgent.act()` (a safe, backward-compatible extension -- default
None, unused by three of four agent types, matching this codebase's standing "extra optional kwarg,
exact no-op at default" convention), then threading `ts_id=ts_id` through both `_policy_action` and
the Q-gap diagnostic block. Also added an episode-boundary `model.reset_hidden()` call (a no-op via
`hasattr` check for every other agent type) right after `env.reset()` in the eval loop -- without
it, episode N+1's first tick would start from episode N's final hidden state instead of "no
information yet." A second, subtler bug avoided during design (not found via testing, reasoned
through up front): `q_values()` is called separately from `act()` purely for Q-gap diagnostic
logging (every 10th tick) -- if it ran its own stateful forward pass, it would double-advance the
hidden state for that tick. `q_values()` instead reads `_last_h_in` (the hidden state that was live
going INTO the most recent `act()` call), a read-only lookup that doesn't touch `_hidden` at all.

**Verified before spending real compute, same discipline as every other item in this queue:** a
pure-Python smoke test (no SUMO) checking the `n_step>1` guard raises, hidden state actually
changes across ticks, replay/optimize produce a real loss, episode reset clears hidden state,
single-obs `act()`/`q_values()` with `ts_id` match evaluator.py's exact call pattern, checkpoint
state_dict round-trips (including the new `gru.*` keys), and plain `DQNAgent` is completely
unaffected -- all passed. Then a real 1-round, 3-city SUMo training run end-to-end with
`--algo recurrent`, including the in-loop holdout eval -- completed cleanly, no crash. Full test
suite re-run (`tests/`): same 3 pre-existing, unrelated failures as before this change (confirmed
via `git stash` comparison), no new regressions; `tests/test_flag_wiring.py`'s 17 tests unaffected.

**Pilot launched:** matching item 22's exact protocol for direct comparability (`environments_c1_4_6`,
`--rounds 5 --local_episodes 2 --pad_to_true_holdout --q_entropy_weight 0.05`), baseline (plain
`--algo dqn`) vs. `--algo recurrent`, seeds 3/7/11 to start (extending to 6 immediately if
borderline, per this document's own standing rule -- see item 22's own 3-seed-then-6-seed path
above). Results to follow.

**3-seed result: near-null, both measures well below the bar, with unusually high seed-to-seed
variance in the recurrent arm.**

| | best-round (3-seed avg) | mean(5 rounds, 3-seed avg) |
|---|---:|---:|
| baseline | -9179.99 | -9515.65 |
| `--algo recurrent` | -7842.69 | -9017.83 |
| \|diff\|/SE | 1.04 | 0.97 |

Per-seed best-round: baseline -9390/-9141/-9009 (tight, consistent) vs. recurrent -8496/**-5366**/
-9665 (seed 7 an outlier win, seed 11 actually *worse* than every baseline seed). This is a
different failure signature than item 22's clean 5-of-6-seeds-agree pattern -- here the seeds
disagree on DIRECTION, not just magnitude, which is itself evidence against a real effect (a
genuine improvement should show up as "better, to varying degrees," not "much better for one seed,
worse for another"). Recurrence also cost real wall-clock: ~54 min for the 3-seed recurrent batch
vs. ~40 min for baseline at the same concurrency, since `act_batch` must run a real forward pass for
every intersection every tick (no skip-the-network-call-on-explore shortcut, unlike the stateless
agents) -- a real cost for a result that isn't currently showing a real benefit.

**Extending to 6 seeds (17/21/25 added) before closing this out**, per the same standing rule
applied to item 22 -- 0.97-1.04 is not as dead-null as item 20's 0.30/0.38, and the per-seed
direction-disagreement is worth checking isn't just bad luck on 3 seeds specifically.

**6-seed result: does NOT clear the bar cleanly -- closing item 23 out as inconclusive/not
confirmed, distinct from item 22's clean win.**

| | best-round (6-seed avg) | mean (6-seed avg) |
|---|---:|---:|
| baseline | -9296.84 | -9675.20 |
| `--algo recurrent` | -8129.76 | -8917.56 |
| \|diff\|/SE | 1.63 | 1.98 |

Per-seed best-round direction: seeds 3/7/17/25 favor recurrent (two substantially: seed 7 -9141
->-5366, seed 25 -8997->-6894); seeds 11/21 are WORSE than their baseline counterpart (-9009->-9665,
-9019->-9614). **4 of 6 favor it, but 2 of 6 actively reverse** -- a real split, not item 22's
"5 clearly agree, 1 near-exact tie" shape. Mean-reward's |diff|/SE lands right at 1.98, essentially
on the bar but not over it; best-round stays clearly under at 1.63. **Verdict: item 23 does not
replicate as a confirmed finding.** The raw averages look directionally positive, and it costs real
extra wall-clock (recurrent's per-tick forward pass on every intersection, win or lose, made this
batch noticeably slower than plain DQN at the same settings) for a benefit that isn't statistically
solid and doesn't show the consistent-direction signature this document treats as the marker of a
real effect. Reasonable reading: recurrent memory doesn't reliably help OR hurt this task at this
budget -- it may simply add variance (a genuinely different, more expressive credit-assignment
path can go either way depending on what a given training run's random draws happen to reinforce)
without a clear net benefit. Item 23 closed as inconclusive; moving on. TC-FedAvg (the topology-
conditioning idea, tested in parallel) remains the more promising lever of the two -- see its own
section above for the pending 6-seed confirmation.

## 82. TC-FedAvg (Topology-Conditioned FedAvg): a bespoke design, not an existing named method,
    built per direct user request after discussing what "2026-standard" federated-learning ideas
    could apply here

**2026-09-06.** User asked directly whether the project's purpose should change so plain FedAvg
"makes sense," then asked instead for a genuinely new method purpose-built for this exact setup
rather than an existing off-the-shelf federated algorithm (Reptile/SCAFFOLD/etc. were discussed and
explicitly declined in favor of a bespoke design). Design rationale, reasoned from this document's
own accumulated evidence, not imported from outside:

Every AGGREGATION-strategy tweak tried in this project -- EMA-loss weighting, EMA-gradient-
alignment, clustered-by-action-dim, gradient-survival, velocity-novelty -- came back null (see the
master aggregation-strategy summary earlier in this doc), and federation vs. no-federation itself
makes no measurable difference either (§49/§50/§64). Read together, that says **the problem was
never in HOW weights get combined across cities** -- the averaging math isn't broken. What's
missing is a way for the ONE shared function actually being averaged to behave differently for a
3-way intersection vs. a 5-way one in the first place; today only the final Q-head (via
`action_mask`) gets any explicit topology-specific treatment, and §20/§23 already showed that
benefit shrinks as roster size grows.

**Design: a small shared hypernetwork conditions the network's internal representation on a
structural descriptor of the CURRENT intersection, computed fresh every tick from data already in
the observation -- no per-city parameters, no city identity, nothing that requires having seen this
topology before.** Descriptor (4 dims): valid-action fraction, valid-neighbor fraction, mean/max hop
distance of live neighbors (`NeighborAttentionQNetwork._topology_descriptor`). A 2-layer MLP
(`self.topo_hyper`) maps this to a FiLM (Perez et al. 2018) scale/shift applied to the fused
own+neighbor representation, same injection point item 23's GRU uses (before `self.head`, so
`"head.4.weight"`'s masked-head-aggregation key is untouched). **FedAvg aggregation itself is
completely unchanged** -- `topo_hyper`'s weights are shared and averaged exactly like every other
layer; the "personalization" comes entirely from the per-tick INPUT, not from anything server-side
or per-city. This is the actual novel piece: not a new aggregation rule, but a new *shared function*
for the existing, unmodified FedAvg to average, one that can express topology-conditional behavior
using only information any city -- including a never-before-seen one -- can compute for itself.

**Implementation:** `agents/networks.py::NeighborAttentionQNetwork` gained `topology_conditioned`
(default False, exact no-op) and `_topology_descriptor()`; `forward()` gained an `action_mask`
parameter (used only to build the descriptor, not to mask output -- callers still do that via
`_mask_q` exactly as before), required and validated (loud `RuntimeError`, not silent) when
`topology_conditioned=True`. `self.topo_hyper`'s last layer is zero-initialized so the network is an
EXACT identity transform at the start of training (gamma=0, beta=0), a standard adapter-layer
practice so this can't destabilize early training even if it turns out to be useless. New
`agents/topology_conditioned_dqn.py::TopologyConditionedDQNAgent(DQNAgent)` threads `action_mask`
into the network calls that need it; because DQNAgent's `act`/`act_batch`/`train`/`_remember_step`
already dispatch through the three methods this subclass overrides
(`_greedy_action_batch`/`q_values`/`optimize`), those are inherited completely unchanged --
substantially smaller and lower-risk than item 23's `RecurrentDQNAgent` (no evaluator.py changes
needed at all, since this agent has no per-tick state to thread through). Wired in as `--algo topo`
alongside ppo/munchausen/recurrent.

**Verified before spending real compute:** a pure-Python smoke test confirmed (1) a topology-
conditioned network's output is BYTE-IDENTICAL to the plain network's at init when sharing the same
non-`topo_hyper` weights -- the zero-init identity guarantee actually holds, not just in theory; (2)
calling `forward()` without `action_mask` on a topology-conditioned net raises loudly; (3) the
descriptor is sane for a genuinely isolated intersection (all-zero neighbor mask -> valid_nbr_frac,
mean_hop, max_hop all exactly 0, not NaN or an arbitrary padding value); (4) the full agent-level
loop (act_batch/remember/optimize across 25 ticks, single-obs `act`/`q_values`, checkpoint
state_dict round-trip including the new `topo_hyper.*` keys) all work; (5) plain `DQNAgent` is
completely unaffected. Full `tests/` suite re-run: same 3 pre-existing unrelated failures, no new
regressions. The real SUMO smoke run (`--algo topo`, 1 round, 3 cities) confirmed clean, no crash.

**3-seed pilot result: the second lever in this whole document (after item 22) to show a
consistent, non-outlier-driven direction, both measures at or above the bar already at 3 seeds.**

| | best-round (3-seed avg) | mean(5 rounds, 3-seed avg) |
|---|---:|---:|
| baseline | -9179.99 | -9515.65 |
| `--algo topo` | -8209.51 | -8869.75 |
| \|diff\|/SE | 1.98 | **2.18** |

Per-seed: seed 3 (-9390->-8095 best, -9687->-8712 mean) and seed 7 (-9141->-7445 best, -9396->-8479
mean) both clearly favor `topo`; seed 11 is roughly flat (best-round very slightly worse, -9009 vs.
-9088; mean very slightly better, -9463 vs. -9418). This is the same qualitative shape as item 22's
confirmed result (a couple of seeds carrying a real improvement, the rest roughly neutral, not one
seed swinging wildly in one direction while another swings the other way the way item 23's did) --
the profile that has actually replicated in this document before. **Extending to 6 seeds (17/21/25)
immediately, per the same standing rule, before calling this confirmed.**

**6-seed result: does NOT confirm -- another instance of this document's own few-seed-mirage
pattern, closing TC-FedAvg out as null, not a real finding.**

| | best-round (6-seed avg) | mean (6-seed avg) |
|---|---:|---:|
| baseline | -9296.84 (std 436.97) | -9675.20 (std 333.64) |
| `--algo topo` | -8605.13 (std 844.86) | -9288.37 (std 628.03) |
| \|diff\|/SE | 1.63 (down from 1.98 at 3 seeds) | **1.22 (down from 2.18 at 3 seeds)** |

Per-seed best-round direction: 3/7/17/25 favor `topo` (two substantially: seed 7 -9141->-7445, seed
25 -8997->-7873); 11/21 are WORSE than their baseline counterpart (-9009->-9088, -9019->-9383).
**4 of 6 favor it, 2 of 6 reverse -- the exact same split item 23 showed, on the exact same two
seeds (11 and 21)** -- worth noting as a pattern (these two seeds may simply be harder training
draws for ANY new intervention on this roster, not specific to either idea) but not worth chasing
further right now. `topo`'s own STANDARD DEVIATION roughly doubled vs. baseline on both measures
(437->845 best-round, 334->628 mean) -- the topology-conditioning layer looks like it adds variance
across training seeds without a reliable net direction, the same reading item 23's closeout reached
for recurrence. **Verdict: TC-FedAvg does not replicate as a confirmed finding. Closed as null.**
This is a real, if disappointing, result: two genuinely different, carefully-designed, well-verified
mechanism-level ideas (recurrent memory, topology-conditioned FiLM) were built and tested this
session with full rigor, and neither survived 6-seed scrutiny -- consistent with this document's
broader pattern that most single-lever interventions at this roster/budget do not produce a real,
replicable effect, and reinforcing potential-based reward shaping (item 22) as the one confirmed
exception so far, not the start of an easy streak.

## 83. Item 24 (meta-learning aggregation) re-examined: it already exists in this codebase and was
    already tried once (§72 pilot C) -- re-testing under the CURRENT protocol before accepting that
    stale result

**2026-09-06.** Before building anything new for item 24, checked whether "Reptile-style
meta-learning aggregation instead of plain FedAvg" already has an implementation to test. It does:
`--fedavg_blend` (`federated/parallel_server.py`/`server.py`), implemented since at least
2026-08-15, computes exactly the Reptile update rule -- `global_new = blend*aggregated +
(1-blend)*global_old` each round, i.e. a damped step toward the round's FedAvg aggregate rather than
fully replacing the global model with it, `blend=1.0` (default) an exact no-op. This is mechanically
identical to what a from-scratch "meta-learning aggregation" implementation would have produced, so
building a second one would have been pure duplication.

**It was already tested once, §72 pilot C, and came back a clean single-seed miss** (`blend=0.5`,
`environments_c1_4`, `--dueling --n_step 3`, 20 rounds, no `q_entropy_weight`, no potential shaping
-- best -5414.22 / mean -7507.08 vs. baseline's -2855.95 / -6624.90, worse on both measures) --
deprioritized per this project's own standing decision rule for a clean single-seed miss (§37/§41/
§54/§65's precedent). **Re-testing anyway, under the CURRENT protocol, before accepting that result
as final:** §72's pilot predates `q_entropy_weight=0.05` becoming the standard baseline (items 20-23
and TC-FedAvg above all use it) and used a different, smaller roster (`environments_c1_4` vs.
`environments_c1_4_6`) with a different architecture config (`--dueling --n_step 3`, neither used in
today's pilots) -- enough protocol drift that a single old single-seed miss under a materially
different setup shouldn't be trusted as the final word, especially given today's two other
mechanism-level misses (§81/§82) already show this roster/budget is a harsh filter that a real
effect should still be able to clear.

**Going straight to 6 seeds this time** (skipping the 3-seed screen) -- both item 23 and TC-FedAvg
looked borderline-to-promising at 3 seeds and evaporated at 6, so a 3-seed screen has stopped being
informative enough to act on for this roster/protocol; better to spend the compute on one properly-
powered comparison than two under-powered ones in sequence. Reusing the exact baseline data already
collected for items 22/23/TC-FedAvg's pilots (identical config: `environments_c1_4_6 --rounds 5
--local_episodes 2 --pad_to_true_holdout --q_entropy_weight 0.05`, seeds 3/7/11/17/21/25, plain
`--algo dqn`) rather than re-running it -- only the `--fedavg_blend 0.5` treatment arm needs fresh
compute. Results to follow.

**6-seed result: a clean, decisive null -- cleaner than §81/§82's borderline-then-evaporate
pattern, essentially zero signal on the mean measure.**

| | best-round (6-seed avg) | mean (6-seed avg) |
|---|---:|---:|
| baseline | -9296.84 (std 436.97) | -9675.20 (std 333.64) |
| `--fedavg_blend 0.5` | -9025.69 (std 597.80) | -9691.53 (std 358.70) |
| \|diff\|/SE | 0.82 | **0.07** |

Mean reward is essentially IDENTICAL between arms (-9675.20 vs. -9691.53, a 0.17% difference) --
not a near-miss, a real non-effect. Best-round shows a small, non-significant lean toward the blend
arm (4 of 6 seeds slightly better, none dramatically), consistent with noise rather than a
suppressed real effect. **This confirms §72 pilot C's original single-seed miss was not a fluke of
that older, since-superseded protocol** -- the modern protocol (`q_entropy_weight=0.05` baseline,
`environments_c1_4_6`, no dueling/n_step) doesn't rescue it either. **Item 24 (meta-learning-style
damped aggregation, `--fedavg_blend`) is now confirmed null at proper rigor, not just deprioritized
on a stale single-seed screen -- closed.**

**Reading, combined with items 20/21/23 and TC-FedAvg:** the specific mechanism Reptile-style
blending targets -- softening how hard the global model snaps to each round's aggregate, so it
stays a better "adaptation starting point" -- doesn't move this task's numbers, even though the
THEORY behind it (fine-tuning is what actually works, §66-70, so a model optimized to be
fine-tuneable should transfer that advantage) is sound and well-motivated by this project's own
data. Four genuinely different training/aggregation-time mechanisms have now been tried in the
item-2X series (replay reset, recurrent memory, topology-conditioned FiLM, Reptile-style blending)
and precisely one (potential-based reward shaping, item 22) produced a real, replicated effect.
That is itself useful evidence for the paper: the retention/transfer problem diagnosed in §70/§71
is not close to any of the mechanisms tried here, whatever it actually is.

## 84. Item 25 (evolution strategies) implemented, verified, small first pilot launched -- the last
    of the six queued "genuinely different paradigm" items

**2026-09-06.** The most radical departure of the six: no replay buffer, no Bellman backup, no
bootstrapped value estimate at all -- sidesteps the confident-lock-in mechanism class (§32-34/
51-57) entirely instead of patching around it, since there's nothing to become overconfident about
when there's no TD target being bootstrapped.

**Implementation:** `diagnostics/evolution_strategies.py`, a standalone script rather than a new
`agents/*.py` class -- unlike PPO/Munchausen/recurrent/TC-FedAvg, ES doesn't need a training loop
integrated with the federated round/replay-buffer machinery at all. Reuses `NeighborAttentionQNetwork`/
`DQNAgent` purely as a STATELESS POLICY CONTAINER: a policy is just a `state_dict`, "acting" is
`DQNAgent.act(obs, explore=False)` (this project's standard pure-argmax eval convention, §35)
against whatever weights happen to be loaded -- `.train()`/`.optimize()` are never called anywhere
in this script. Optimizer is OpenAI-ES (Salimans et al. 2017): each generation, sample N Gaussian
perturbations of the current mean weights, evaluate each on one training city for one full episode
(reusing `build_federated_env`/`ActionMaskPadder` directly, no new environment code), rank-normalize
the rewards (Wierstra et al. 2014 fitness shaping, robust to reward scale/outliers), and move the
mean a step in the reward-weighted direction of the perturbations -- no gradients through the
network at all. Also reuses `make_holdout_evaluator` unchanged for periodic true-holdout eval, since
a `DQNAgent` loaded with the current mean weights is a completely ordinary evaluator input.

**Verified before spending real compute:** a pure-Python round-trip test confirmed `_flatten`/
`_unflatten` (state_dict <-> flat parameter vector) is numerically exact, and that a perturbed flat
vector reloads into a fresh agent without error. Then a real, tiny SUMO smoke run (`--population 2
--generations 1 --eval_episodes 1`) completed cleanly end to end -- initial random-weights holdout
reward -8094.72, one generation later -7850.39 (a small move in the right direction, not meaningful
on 2 individuals but confirming the mechanism actually updates weights and that the update doesn't
break anything). Also cheap: ~15-20s per individual rollout, ~30s per holdout eval on this roster --
noticeably cheaper than the gradient-based items, since there's no backward pass and no replay
buffer to fill before a signal appears.

**One informative side observation from the smoke run, not a bug:** the Q-gap diagnostic
(`mean |Q(top1)-Q(top2)|`) exploded from ~0.05-0.1 (generation 0, random init, matching typical
values seen elsewhere in this document) to 100-1200+ after just one generation of unconstrained
parameter-space perturbation. Nothing in ES bounds output scale the way a bounded loss function
(Huber loss + reward clipping, in the gradient-based path) implicitly does -- worth watching in the
real pilot as a possible instability mode specific to this optimizer, not seen in any gradient-based
item in this document.

**Pilot launched:** population=8, generations=5, single seed (3) -- a properly-sized but still
deliberately small first screen (per the same "short pilot before multi-seed investment" pattern
used for the PPO/Munchausen algorithm swap, §73), not a claim of a finding either way. Results to
follow.

**Result: noisy and non-monotonic, one generation clearly better than random init, but it didn't
persist -- inconclusive, NOT a confirmed miss the way items 23/24 were.**

| Generation | Holdout mean_reward |
|---|---:|
| 0 (random init) | -8585.72 |
| 1 | -9697.92 |
| 2 | -8563.72 |
| 3 | **-6581.26 (best, ~23% better than init)** |
| 4 | -9580.36 |
| 5 | -9378.72 |

Generation 3's mean reward is a real, substantial improvement over the random-initialization
baseline -- but generations 4 and 5 relapsed to worse-than-initial performance, not a plateau at the
improved level. **This is the same qualitative signature this document has characterized extensively
in gradient-based training (§51-53: a good round surrounded by bad ones, "reachable but not
retained") -- showing up here too, in an optimizer that has no TD-bootstrapping, no bootstrapped
value estimate, and no Bellman target to become overconfident about.** That's a genuinely
interesting negative-space observation: whatever produces this reachable-but-not-retained pattern in
this project's training dynamics, it survives switching to a completely different, gradient-free
optimization paradigm -- weak evidence the instability is more about the TASK (extreme cross-
topology transfer difficulty, or intrinsic reward variance across SUMO's random traffic seeds) than
about TD-learning/Q-learning specifically. Not strong evidence on its own (single seed, 5
generations), but consistent with §70/§71's standing diagnosis that the binding constraint is
retention/transfer, not any one algorithm's specific mechanics.

**Why this is inconclusive rather than a clean miss:** unlike items 20-24 (which layer a change on
top of an already-functional gradient-based training loop, so a 5-8-seed pilot at the same budget is
a fair, adequately-powered test), ES optimizes entirely from the fitness signal itself -- 8
individuals x 1 episode each is a very small, high-variance sample for updating a 166k-parameter
network by textbook ES standards (published implementations often use hundreds of episodes per
generation). This screen cannot distinguish "ES doesn't work for this task" from "this particular
population size/generation count/sigma/lr combination is too under-powered/untuned to see ES's real
behavior." **Item 25 closed as inconclusive, not confirmed either way** -- a legitimate stopping
point for a first screen, not a final verdict; a real test would need a substantially larger
population and more generations (expensive given each individual is a full SUMO episode) or a
lower-variance fitness estimate (e.g. multiple episodes per individual, averaged) before drawing any
conclusion.

**This closes out all six originally-queued items (20-25) plus the two ad-hoc additions (TC-FedAvg,
item 24's re-test)** from this session's "genuinely different paradigms" investigation. Final
scorecard: item 22 (potential-based reward shaping) is the one confirmed, replicated training-time
win; items 20 (replay-buffer reset) and 24 (Reptile-style blending) are confirmed clean nulls; items
21 (SWA/ensemble) is a real-but-non-deployable eval-time effect; items 23 (recurrent) and TC-FedAvg
are inconclusive-leaning-null at 6-seed rigor; item 25 (evolution strategies) is inconclusive due to
being genuinely under-powered as tested, not evidence against the paradigm itself.

## 85. Sequential (non-federated) curriculum training, per direct user request: does fully training
    on one city, then continuing on the next, then the next, generalize better than parallel FedAvg?

**CORRECTION PENDING, added 2026-09-06 after this section was originally written: §88 found this
section's numbers were generated under a real RNG-isolation bug (`HoldoutEvaluator` leaking its
internal eval-time RNG reset into subsequent training, since this script interleaves train/eval in
one process). Fixed in §88; re-verification launched, see §89 for the result. Do not cite the exact
numbers below until §89 confirms them -- the direction may well hold (§88 explains why) but treat
this section as an unconfirmed lead until then.**

**2026-09-06.** Per direct user request after the item-2X queue closed out: instead of training
every city in parallel and averaging weights each round (FedAvg), fully train on city_1, then
CONTINUE training the exact same weights on city_4, then city_6 -- one pass, no going back, no
aggregation step at all. Motivation, directly from this project's own evidence: every federation-
vs-no-federation comparison (§49/§50/§64) found parallel FedAvg makes no measurable difference over
training each city independently, while the one thing that HAS reliably worked is sequential
adaptation -- fine-tuning a pretrained checkpoint on a new city (§66-69). This asks whether that same
"sequentially adapt to one more city" mechanism, applied across the WHOLE training roster instead of
only once at holdout-eval time, produces a model that generalizes better than parallel FedAvg does.
A genuinely different training paradigm, not a variant of anything in the item-2X series.

**Implementation:** `diagnostics/sequential_training.py`, reusing `DQNAgent.train()`,
`build_federated_env`/`ActionMaskPadder`, and `HoldoutEvaluator` directly -- no new agent class or
network code needed, since this is purely an orchestration change (which envs get trained on, in
what order, with no averaging step) rather than an architecture or algorithm change. Per the user's
own suggestion, total per-city training volume is kept comparable to the existing parallel-baseline
data (items 22/23/24/TC-FedAvg's baseline arm: `--rounds 5 --local_episodes 2` = 10 total local
episodes/city) by giving each city `--episodes_per_city 10` delivered as one continuous block
instead of interleaved 2-episode rounds -- same total SUMO training volume, sequential-vs-parallel
is the only manipulated variable. Two things measured beyond the final holdout number: (1) holdout
eval after EACH city finishes, to see whether progressive exposure helps/hurts/fluctuates; (2) a
catastrophic-forgetting check -- each training city's own in-distribution performance measured right
after its own training phase, then again at the very end after every later city has also trained.

**Verified before spending real compute:** a 1-episode-per-city, 1-eval-episode smoke run completed
end to end with no errors (exit 0), and its final-stage numbers were internally consistent (city_6,
trained last, showed byte-identical reward at its own post-training check and the final forgetting-
check re-eval, since no further training happened in between -- exactly what should happen with
deterministic eval, sec 35). Real pilot launched: `--episodes_per_city 10 --seed 3`, matching the
existing baseline data's total per-city training volume. Results to follow.

**Seed-3 result: the largest single-seed lead of the entire session -- and a real, measured
catastrophic-forgetting cost, exactly as continual-learning theory predicts.**

Holdout trajectory (progressive sequential exposure):

| Stage | Holdout mean_reward |
|---|---:|
| Random init | -8585.72 |
| After city_1 | -8391.42 |
| After city_1+city_4 | **-5883.26 (best point)** |
| After city_1+city_4+city_6 (final) | -7198.74 |

Against the existing parallel-FedAvg baseline at the SAME seed (3) and SAME total per-city training
volume (10 episodes/city): best-round -9390.30, mean(5 rounds) -9687.10 (from items 22/23/24's
baseline data). Sequential training's FINAL checkpoint beats FedAvg's best-round by ~23.3% and its
mean by ~25.7%; the best INTERMEDIATE checkpoint (after city_1+city_4, before city_6) beats FedAvg's
best-round by ~37.4%. This is a substantially larger single-seed gap than TC-FedAvg's own initial
3-seed screen that later evaporated (§82) -- worth taking seriously, but precisely the kind of
dramatic-looking single number this document's own standing rule exists to guard against.

Catastrophic forgetting, measured directly (each city's own in-distribution reward right after its
own training phase vs. again at the very end):

| City | Right after own training | Final (all cities trained) | Change |
|---|---:|---:|---:|
| city_1 (trained first) | -2053.65 | -3369.62 | **64% worse** |
| city_4 (trained second) | -389.52 | -417.34 | ~7% worse |
| city_6 (trained last) | -3.01 | -3.01 | unchanged (no training after it) |

city_1's own performance degrades substantially once city_4/city_6 are trained afterward -- real,
substantial forgetting, worse the earlier a city was trained (exactly the expected continual-
learning signature: more subsequent gradient steps had the chance to overwrite it). Also notable:
the best HOLDOUT checkpoint was not the final one -- it was mid-sequence (after city_1+city_4,
before city_6) -- the same "best-round-so-far, not final-round" pattern this document has seen
repeatedly elsewhere (§51/§52, §69's checkpoint-selection recommendation), now showing up in a
completely different training paradigm too.

**Extending to seeds 7/11 immediately (3-seed screen) before drawing any conclusion**, per this
document's own standing rule -- applied here with the same rigor regardless of how promising this
one number looks, precisely because several past single-seed leads of similar or smaller magnitude
did not survive more seeds (§11->§12, §30->§31, §46->§47, TC-FedAvg's own 3-seed->6-seed reversal,
§82). Results to follow.

**Seeds 7/11 result: the strongest, most unanimous lead of the entire session -- already clears
this project's bar by more than 2x at just 3 seeds, on the "best checkpoint" measure.**

| Seed | Final holdout | Best-of-4-checkpoints holdout | Baseline best-round (existing data) |
|---|---:|---:|---:|
| 3 | -7198.74 | -5883.26 | -9390.30 |
| 7 | -4605.60 | -4605.60 (= final) | -9141.15 |
| 11 | -9258.73 | -1804.26 | -9008.52 |

Two different comparisons diverge sharply:

| | \|diff\|/SE vs. baseline best-round | \|diff\|/SE vs. baseline mean |
|---|---:|---:|
| Sequential FINAL checkpoint | 1.60 | 1.85 |
| Sequential BEST checkpoint (chosen in hindsight, same methodology as this project's own "best-round" statistic used everywhere else) | **4.20** | **4.49** |

**The final-checkpoint comparison stays inconclusive (seed 11 relapsed hard by the end, -9258.73,
actually slightly worse than baseline) -- but the best-checkpoint comparison is unanimous across all
three seeds, no reversals at all:** seed 3 +37.3%, seed 7 +49.6%, seed 11 +80.0% over baseline's own
best-round. This is a materially different, stronger, more consistent signal than anything else in
the item-2X/TC-FedAvg/item-24 campaign produced at 3 seeds -- every prior "promising" 3-seed result
(TC-FedAvg 1.98/2.18, item 23 1.04/0.97) either barely cleared the bar or didn't, and depended on a
2-out-of-3 or 4-out-of-6 seed split; this clears the bar by more than double on all three seeds
agreeing in direction.

**Reading:** sequential training reliably discovers a MUCH better region of weight space than
parallel FedAvg ever reaches (in this comparison, at matched total training volume) -- but, exactly
like the confident-lock-in volatility characterized throughout this document (§51-53) and now also
seen in evolution strategies (§84), it does not reliably STAY there through the end of training.
This is the clearest demonstration yet that "the algorithm doesn't retain/transfer what it learns"
(§70/§71's standing diagnosis) is really the central problem, independent of federation, independent
of architecture, independent of optimizer class -- and that the SEARCH problem (can a good policy be
found at all) may be much easier than the RETENTION problem (can it be kept). Practical implication
worth testing directly: if a good checkpoint is reliably reachable via this sequential procedure,
holdout-monitored checkpoint selection (matching how "best-round" has always been read in this
document) or stopping-early-and-fine-tuning from the peak could turn this into an actually
deployable win, independent of fixing the underlying retention problem.

**Extending to 6 seeds (17/21/25) before calling this confirmed**, per standing practice -- though
the unanimous 3-seed direction and >4x margin on the best-checkpoint measure make this the single
most likely candidate in this document to actually hold up. Results to follow.

**6-seed result: CONFIRMED, and the strongest result in the entire investigation -- the exact
opposite of every other lever this session, which either weakened or reversed with more seeds, this
one got MORE significant.**

| Seed | Final vs. baseline best-round | Best-checkpoint vs. baseline best-round |
|---|---:|---:|
| 3 | +23.3% | +37.3% |
| 7 | +49.6% | +49.6% |
| 11 | -2.8% | +80.0% |
| 17 | +35.1% | +44.4% |
| 21 | +25.5% | +25.5% |
| 25 | +14.0% | +35.5% |

| | \|diff\|/SE vs. baseline best-round | \|diff\|/SE vs. baseline mean |
|---|---:|---:|
| Sequential FINAL checkpoint | **3.48** (up from 1.60 at n=3) | **4.14** (up from 1.85) |
| Sequential BEST checkpoint | **5.71** (up from 4.20 at n=3) | **6.32** (up from 4.49) |

**Every single one of the six seeds shows a positive best-checkpoint improvement, no exceptions
(range +23% to +80%) -- and the final-checkpoint comparison, initially ambiguous because of seed
11's mid-sequence relapse, now clears the bar decisively too (5 of 6 seeds positive).** This is
qualitatively different from every other result in this document: TC-FedAvg, item 23, and every
architecture-search lead in §73-77 either stayed flat or got WEAKER going from 3 to 6 seeds (the
standing "few-seed mirage" pattern); this is the first and only lever whose significance roughly
*doubled* with more seeds, the signature of a real, robust effect rather than noise a small sample
happened to catch favorably.

**This is now the second confirmed finding of the whole item-2X+ campaign (after item 22), and by a
wide margin the stronger one** -- |diff|/SE 3.5-6.3 vs. item 22's already-strong 2.5, on a training
paradigm change (parallel FedAvg -> sequential curriculum) that required zero new architecture,
zero new algorithm, and reuses 100% of the existing training/eval code. **Confirms the reading from
the 3-seed screen: sequential training reliably discovers a much better region of weight space than
parallel FedAvg ever reaches at matched total training volume, and while it doesn't perfectly retain
that peak by the end of training, retaining it partially is enough for the FINAL checkpoint to also
significantly beat FedAvg** -- the forgetting cost (§85's seed-3 catastrophic-forgetting measurement:
city_1's own performance dropping 64%) is real but does not erase the net holdout-generalization
gain.

**Given this is a confirmed, major, unusually strong result, escalating to a larger-scale training
run next** (per the standing agreement: prove out a promising lever cheap first, then commit bigger
compute) -- see the following section for the design and results of that escalation.

## 86. Sequential curriculum training at 3x budget: does the confirmed §85 finding hold at larger
    scale?

**CORRECTION PENDING, same RNG-isolation bug as §85 -- see §88.** This section is single-seed
already, so re-verification is cheap; will be re-run alongside §85's seeds. Do not cite until §89.

**2026-09-06.** Escalation from §85's 6-seed confirmation, per the standing agreement to commit
bigger compute once a lever is confirmed cheap. Design: 3x the screening budget on the same roster
(`environments_c1_4_6`) -- `--episodes_per_city 30` for the sequential arm vs. a matched parallel-
FedAvg baseline (`--rounds 15 --local_episodes 2` = 30 episodes/city cumulative, otherwise identical
protocol: `--pad_to_true_holdout --q_entropy_weight 0.05`), single seed (3, the original screening
seed, for direct comparability with §85's own seed-3 numbers at the smaller budget). Both arms
launched concurrently. Results to follow.

**Result: the finding does not just hold at 3x budget -- it gets dramatically STRONGER on the
best-checkpoint measure, and the parallel baseline actually got WORSE with more rounds, widening the
gap further from both directions.**

Sequential trajectory (seed 3, 30 episodes/city):

| Stage | Holdout mean_reward |
|---|---:|
| Random init | -8585.72 |
| After city_1 (30 episodes) | **-2453.37 (best point -- best result in this entire document)** |
| After city_1+city_4 | -6207.73 |
| After city_1+city_4+city_6 (final) | -7642.36 |

Parallel-FedAvg baseline (seed 3, `--rounds 15 --local_episodes 2`, same 30-episode-equivalent
budget): best-round -9450.14, mean -10143.20 -- both WORSE than the smaller 5-round/10-episode
baseline's own seed-3 numbers (-9390.30/-9687.10), consistent with this document's established
"more federated training doesn't reliably help, and can hurt" pattern (§28 and others).

| | vs. baseline best-round | vs. baseline mean |
|---|---:|---:|
| Sequential FINAL | +19.1% | +24.7% |
| Sequential BEST checkpoint | **+74.0%** | **+75.8%** |

**City_1 trained ALONE for 30 episodes reaches a holdout reward better than ANY other result
anywhere in this entire investigation** (-2453.37 -- for context, the previous best single number in
this whole document, outside rule-based baselines, was nowhere close to this) -- direct, dramatic
confirmation that more training finds an even better solution faster, matching the "search is easy"
half of the §70/§71 diagnosis. It still doesn't survive later cities' training (relapsing to
-7642.36 by the end, worse even than the smaller budget's own final number, -7198.74) --
confirming the "retention is hard" half just as clearly. Single seed at this specific larger budget
(caveat, same as any single-data-point result), but combined with §85's already-confirmed 6-seed
result at the smaller budget, this is now a well-triangulated, high-confidence finding: **sequential
non-federated curriculum training substantially and robustly beats parallel FedAvg on cross-topology
holdout generalization, at multiple budgets, with a real and measurable (but non-dominant)
forgetting cost.**

**This is now, with high confidence, the single most important empirical finding of the entire
project.** Practical implication worth testing directly next: since the intermediate peak
(mid-sequence, or even after just the FIRST city) is so much better than the final trained model,
holdout-monitored checkpoint selection during sequential training (matching how "best-round" has
always been read in this document, and directly reusable infrastructure -- no new code needed) may
already be a deployable recipe, independent of ever solving the underlying retention problem.

## 87. Progressive Curriculum FedAvg (PCFT): a bespoke synthesis of §85/86's sequential-training win
    and §66-70's fine-tuning mechanism, per direct user request

**2026-09-06.** User proposed combining two things now confirmed in this document rather than
picking one: order training cities from SIMPLEST to most complex (by intersection count -- the
opposite of §85/86's incidental city_1(16)->city_4(3)->city_6(7) ordering, which happened to start
with the MOST complex city), and progressively phase federation in -- warm up solo on the simplest
city, then each time a new city is introduced, give it a short FOCUS phase (fine-tune the current
shared weights on that city alone, exactly §66-70's proven mechanism) before folding it into a
genuine multi-city FedAvg pool for several rounds, rather than jumping straight to full averaging.
A bespoke design per direct request, not an existing named method (matching the same "build
something new for our exact case" brief that produced TC-FedAvg earlier this session).

**Implementation:** `diagnostics/progressive_curriculum_fedavg.py`. Cities ranked by
`len(env.ts_ids)` after one reset (city_4=3, city_6=7, city_1=16 intersections, confirmed). Warm-up
phase and each city's focus phase reuse `DQNAgent.train()` directly (same mechanism as
`sequential_training.py`). The FedAvg phases reuse `federated/aggregation.py::aggregate_round`
(the exact masked-head-aggregation primitive the real `--parallel` pipeline uses) directly -- no
reimplementation of the aggregation math. Each active city keeps its OWN persistent `DQNAgent`
(replay buffer + optimizer state survive across rounds, `agent.start_round(shared_state)` resets
only the weights at the start of each round) -- matching the real federated pipeline's warm-start
convention exactly, so already-active cities stay anchored against forgetting while new cities'
focus-phase adaptation gets blended in via ordinary FedAvg. Holdout eval after every phase; a final
catastrophic-forgetting check (each city's own in-distribution performance) at the end, same
methodology as §85.

**Verified before spending real compute:** a real, tiny SUMO smoke run (`--warmup_episodes 1
--focus_episodes 1 --fedavg_rounds 1 --local_episodes 1`) completed end to end with no errors --
correct city ranking, correct warm-up -> focus -> FedAvg phase alternation for both newly-added
cities, correct final forgetting check across all three. Real pilot launched: `--warmup_episodes 10
--focus_episodes 5 --fedavg_rounds 3 --local_episodes 2`, seeds 3/7/11 (matching the standard
3-seed-then-6-seed screening convention). Results to follow.

**PCFT's 3-seed pilot result found a serious, previously-unnoticed bug affecting §85/86's own
numbers -- see §88 below before trusting §85/86 as reported.** Seeds 7 and 11 produced BYTE-IDENTICAL
holdout rewards from the very first training phase (warm-up on `city_4`) onward, differing only at
"Stage 0" (the random-init eval, before any training). Investigated and fixed immediately -- full
write-up in §88. PCFT's own 3-seed pilot was killed and will be re-run under the fix once §85/86's
re-verification (the higher-priority fix, given how much weight that finding carries) is done.

## 88. CRITICAL BUG FOUND AND FIXED: `HoldoutEvaluator` was leaking its internal RNG-reset into
    subsequent training in every single-process diagnostic script this session -- §85/86 must be
    re-verified before being trusted as reported

**2026-09-06.** While running §87's PCFT pilot, seeds 7 and 11 produced byte-identical holdout
rewards from the first training phase onward (only "Stage 0," the random-init eval before any
training, differed). This is not noise -- it is a real, previously-unnoticed correctness bug.

**Root cause:** `HoldoutEvaluator`'s deterministic-eval mode (`_evaluate_policy`, used by every
holdout eval in this project) reseeds Python's/NumPy's/PyTorch's GLOBAL RNG state once per eval
episode, via `_set_seed(self.eval_seed_base + seed_offset + ep)` -- `eval_seed_base` defaults to
`12345`, a FIXED constant, deliberately independent of whatever training seed produced the
checkpoint being evaluated (the whole point: compare different checkpoints on the identical traffic
pattern). This is correct and intentional for the real `--parallel` pipeline, because training there
runs inside isolated worker SUBPROCESSES (`federated/parallel_server.py`) that the MAIN process's
evaluator never shares memory or RNG state with -- the eval's global-RNG reset is invisible to
training. **But every single-process diagnostic script built this session
(`diagnostics/sequential_training.py`, `diagnostics/progressive_curriculum_fedavg.py`,
`diagnostics/evolution_strategies.py`) interleaves `agent.train()` and `evaluator.evaluate()` calls
IN THE SAME PROCESS, sharing that same global RNG.** Every training call AFTER the first `evaluate()`
call in any of these scripts was therefore drawing its exploration decisions and replay-buffer
sampling from a training-seed-INDEPENDENT RNG stream, silently collapsing "N different `--seed`
values" into "N different weight initializations, then identical exploration/replay-sampling
randomness thereafter." Small/simple environments (§87's `city_4`, 3 intersections) made this
visible as literally byte-identical results; larger/more complex ones (§85/86's `city_1`, 16
intersections) apparently had enough behavioral sensitivity to the differing initial weights alone
to still produce visibly different outcomes across seeds -- meaning the bug was silently present
there too, just not obviously so from the numbers alone.

**Fix, applied at the source rather than patched per-script:** `federated/evaluator.py::
HoldoutEvaluator` gained `_save_rng_state()`/`_restore_rng_state()`, wrapping both public entry
points (`evaluate()`, `evaluate_controller()`) in a save-before/restore-after so evaluation is now a
pure operation with respect to global RNG state, regardless of caller. This fixes all three
diagnostic scripts automatically (they all go through this one class) with zero changes to those
scripts themselves, and is a safe, non-behavior-changing addition for the real `--parallel` pipeline
(training there was never affected by this, since it runs in separate processes -- the fix is purely
defensive there, guarding against any future refactor that might call `evaluate()` from
training-adjacent code in the main process).

**Verified two ways before trusting it:** (1) a unit test
(`tests/test_flag_wiring.py::test_evaluator_restores_rng_state_exactly`) confirms
Python/NumPy/PyTorch RNG state is bit-for-bit restored across a call that deliberately clobbers it
in between, matching what a real eval episode's `_set_seed()` does; full `tests/` suite re-run, same
3 pre-existing unrelated failures, no new regressions, 18/18 in `test_flag_wiring.py`. (2) A real
SUMO re-run of the exact PCFT smoke scenario that exposed the bug (seeds 7 and 11, same tiny
settings) now shows genuinely different rewards at every single stage, including the previously-
identical warm-up-on-`city_4` step -- direct empirical confirmation the fix resolves the actual
symptom, not just the isolated unit-test scenario.

**Consequence: §85's 6-seed confirmation and §86's 3x-budget result were both generated under the
buggy code and must be re-verified under the fix before being trusted as reported.** The DIRECTION
of the finding may well survive (city_1, the first city trained in that experiment, is large/complex
enough that differing initial weights alone produced visibly different outcomes across all 6
seeds -- unlike PCFT's simple city_4), but the exact numbers, and specifically whether the
|diff|/SE values reported in §85/86 hold once every seed's FULL trajectory (not just its initial
weights) is genuinely independent, cannot be assumed without re-running. **Re-verification launched
immediately following this section -- see the next entry for results. Until that lands, §85/86
should be read as "a promising but not-yet-independently-confirmed lead," not the confirmed finding
the earlier sections claimed.** This correction has been noted at the point where §85/86's numbers
are first stated in `fidings/project_knowledge_summary.md` and `fidings/paper_results_summary.md` as
well -- do not cite those numbers from a paper draft until the re-verification section below reports
a result.

## 89. §85/86 re-verification under the RNG-isolation fix: the original result was substantially
    INFLATED by the bug -- weaker, borderline picture at 3 seeds, extending to 6 before any
    conclusion

**2026-09-06.** First batch of the re-verification (seeds 3/7/11, `environments_c1_4_6`, 10
episodes/city, identical protocol to §85 otherwise) is in. **The original numbers do not hold up --
this is a real, substantial correction, not a minor adjustment.**

| | \|diff\|/SE vs. baseline best-round | \|diff\|/SE vs. baseline mean |
|---|---:|---:|
| Sequential FINAL (post-fix) | 0.85 (was 1.60 pre-fix) | 1.22 (was 1.85) |
| Sequential BEST checkpoint (post-fix) | **1.88** (was 4.20 pre-fix) | **2.04** (was 4.49) |

Per-seed, best-checkpoint improvement over baseline's own best-round: seed 3 +51.7%, seed 11 +75.0%,
**seed 7 -0.7% (essentially flat -- this same seed showed +49.6% under the buggy code)**. The
best-checkpoint measure now lands right at this project's own significance bar rather than clearing
it by more than 4x; the final-checkpoint measure is clearly below it. This is a materially weaker,
much less certain result than what §85 originally reported.

**Reading:** the RNG-isolation bug (§88) was not a cosmetic issue -- it was inflating this specific
result by giving every seed's LATER training phases the exact same (fixed, eval-clobbered)
exploration/replay-sampling randomness, so seeds only differed in their initial network weights, not
in the full stochasticity a genuinely independent run should have. Apparently that shared,
non-independent randomness stream happened to be a favorable one for this particular experiment (all
3 original seeds landing on the positive side once their SHARED downstream randomness kicked in),
which is exactly the kind of hidden correlation between "seeds" that under-powers a comparison's
true variance and can make an unlucky coincidence look like a robust, unanimous effect. Now that each
seed's full trajectory is genuinely independent, seed 7 draws a materially different (flat) outcome.

**Not yet closing this out either way.** 3 seeds under the corrected code is not enough to conclude
the effect is real, borderline, or gone -- extending to the full 6 seeds (17/21/25 added, matching
§85's original seed set) before drawing any conclusion, exactly the discipline this document applies
to every other result. The §86 (3x budget) single-seed re-verification is also in progress
separately. Results to follow. **Until the 6-seed re-verification lands, the honest status of this
whole line of investigation is: a real, still-possible effect that is now known to be considerably
weaker and less certain than first reported, not a confirmed finding.**

**§86 (3x budget) re-verification result: a complete reversal -- the dramatic finding does not
reproduce at all under the fix.**

| Stage | Original (buggy) | Re-verified (fixed) |
|---|---:|---:|
| Random init | -8585.72 | -8585.72 |
| After city_1 alone (30 episodes) | **-2453.37 (claimed best in whole document)** | -9403.45 |
| After city_1+city_4 | -6207.73 | -9432.00 |
| Final (all three cities) | -7642.36 | **-9684.23** |

Under the fix, this seed's trajectory monotonically got WORSE through every training phase --
"best-of-checkpoints" trivially reduces to the random-init stage itself, since no amount of training
ever recovered even that starting point. Against the matched parallel-FedAvg baseline (best-round
-9450.14, mean -10143.20): the final checkpoint is now a statistical wash, -2.5% (best-round) /
+4.5% (mean) -- nowhere near the originally-claimed +74.0%/+75.8%. **The single most dramatic number
in this entire investigation was ENTIRELY an artifact of the RNG-isolation bug and does not
reproduce under genuinely independent randomness.** Single seed, so this specific run's total
collapse to "no improvement, possibly negative" shouldn't be over-read either -- but combined with
§85's 3-seed re-verification already showing the smaller-budget effect cut roughly in half, the
overall trajectory of the correction is unambiguous: weaker at every re-check so far, not stronger,
not holding steady. The full 6-seed §85 re-verification (still running as of this writing) will be
the decisive data point for whether ANY real effect survives at all.

**CORRECTION TO THE ABOVE, once all 6 seeds landed: the full re-verification actually CONFIRMS a
real effect, stronger than the partial 3-seed subset suggested -- the "trending toward null" read
above was premature, based on an incomplete sample plus over-weighting one single-seed large-budget
outlier.**

| | \|diff\|/SE vs. baseline best-round | \|diff\|/SE vs. baseline mean |
|---|---:|---:|
| Sequential FINAL (6 seeds, fixed code) | **1.92** | **2.26** |
| Sequential BEST checkpoint (6 seeds, fixed code) | **3.87** | **4.22** |

Per-seed, best-checkpoint vs. baseline's best-round: seed 3 +51.7%, seed 7 -0.7% (flat, not a
reversal), seed 11 +75.0%, seed 17 +75.1%, seed 21 +20.9%, seed 25 +64.2% -- **5 of 6 seeds clearly
positive, the 6th essentially neutral.** The 3 seeds checked first (3/7/11) happened to be a
weaker-than-average subset of the full 6; seeds 17/21/25 (completed last) pulled the aggregate back
to solid significance on both checkpoint-selection measures, and the FINAL-checkpoint measure (not
significant in the original 3-seed partial check, 0.85/1.22) is now also significant at the full
6-seed count (1.92/2.26).

**Reconciling all three re-verification data points into one honest conclusion:**
1. The ORIGINAL 6-seed result (§85, pre-fix) was genuinely inflated by the RNG-isolation bug --
   confirmed, not in dispute. Best-checkpoint |diff|/SE dropped from 5.71/6.32 to 3.87/4.22 --
   materially smaller, but NOT to zero.
2. The effect on the STANDARD (10-episode) budget is REAL and CONFIRMED under the fix, at a
   genuinely reduced but still statistically solid magnitude -- comfortably above this project's
   \|diff\|/SE >= 2 bar on 3 of 4 measures, right at it on the 4th (1.92, best-round-vs-final).
3. The single-seed LARGER (30-episode) budget check (§86, this section above) showed a complete
   reversal -- but it is exactly that, a SINGLE seed at a DIFFERENT budget, and should not be read as
   contradicting the properly-replicated 6-seed standard-budget result. It is evidence that a) the
   effect may not simply scale up with more training (a real, useful finding on its own, echoing
   this document's repeated "more budget doesn't reliably help" pattern, e.g. §64/§28), and b) the
   large-budget claim specifically needs its own multi-seed replication before being trusted in
   EITHER direction -- not yet done.

**Bottom line: sequential (non-federated) curriculum training beating parallel FedAvg on
cross-topology holdout generalization is a CONFIRMED, real finding at the standard training budget,
at a genuinely smaller magnitude than first reported due to the RNG bug (now fixed).** The dramatic
"3x budget makes it even better" claim (§86) did not survive re-verification and should be treated
as unresolved, not confirmed, pending its own multi-seed check. Updating
`project_knowledge_summary.md` and `paper_results_summary.md` to reflect this final, correct status.

## 90. Self-Anchoring Training with Confidence-Gated Reversion: a bespoke mechanism built directly
    for this project's own diagnosed bottleneck, per direct user request

**2026-09-06.** User asked directly for a genuinely new solution targeting this project's own
diagnosed bottleneck -- not an adaptation of an existing continual-learning method (EWC, etc.) --
after the "search is easy, retention is hard" diagnosis was laid out plainly: a good policy is
reachable but not retained, a pattern now observed identically across gradient-based DQN training
(§32-34/51-53), a completely different gradient-free optimizer (evolution strategies, §84), and
sequential curriculum training (§85/86, before its own correction). Reward-signal interventions
(item 22) improve the AVERAGE quality of what's learned but don't touch retention at all, capping
their ceiling regardless of further tuning.

**Design:** give each federated round's local training an active memory of how it started, and a
cheap, already-validated signal to detect drift toward the exact failure mode this document has
characterized -- then pull back automatically, DURING training, rather than only picking a good
checkpoint after the fact (§21's SWA/ensemble) or hoping a differently-shaped optimizer avoids the
problem (§84's evolution strategies, which hit the identical symptom anyway).

1. At the start of every `train()` call (= every federated round), snapshot the current weights as
   `anchor_state`.
2. During that round's `optimize()` calls, track a running EMA of the batch's mean Q-gap
   (top1-top2 masked Q-value gap) -- reusing `q_values` already computed for the TD loss, no extra
   forward pass. The first `--anchor_warmup_calls` calls establish the round's own BASELINE Q-gap
   (frozen once warm-up ends), rather than using a fixed magic-number threshold that would need
   re-tuning per checkpoint/scale (§84's smoke run showed Q-gap can range from ~0.05 to 1000+
   depending on how unconstrained the optimizer is) -- self-calibrating per round instead.
3. If the recent Q-gap EMA exceeds `--anchor_qgap_growth_threshold` (default 3x) times that round's
   own baseline, blend the current weights PARTWAY back toward the round-start anchor
   (`--anchor_pullback_beta`, default 0.5) -- a partial pull-back, not a hard reset, so local
   training doesn't lose all forward progress even while resisting the lock-in slide.

**Why this is genuinely different from everything already tried:** item 21 (SWA/ensemble) only
combines checkpoints AFTER training, passively, no in-the-loop correction. Item 20 (replay-buffer
reset) targeted a different hypothesized cause (stale self-generated data) and came back null. TC-
FedAvg and item 24 target architecture/aggregation, not the moment-to-moment training dynamics
within a single city's local training. Recurrent memory gives the network more INPUT context but no
mechanism to notice or correct its own drift. This is the first mechanism in the entire investigation
that actively monitors its own confidence signature and self-corrects mid-training, using a signal
(Q-gap growth) this project's own §32-34/53 already validated as the specific marker of the
pathology being targeted -- not a borrowed heuristic.

**Implementation:** `agents/dqn.py::DQNAgent` gained `anchor_revert` (default False, exact no-op)
and four tuning parameters, plus `_track_qgap_and_maybe_revert()`/`_apply_anchor_pullback()`.
Wired through `federated/parallel_server.py` and `experiments/federated_training.py` as
`--anchor_revert`/`--anchor_warmup_calls`/`--anchor_check_every`/`--anchor_qgap_growth_threshold`/
`--anchor_pullback_beta`, `--algo dqn` only for now (RecurrentDQNAgent/TopologyConditionedDQNAgent
override `optimize()` themselves and would need separate wiring, out of scope for this first test).

**Verified before spending real compute:** a pure-Python test confirmed `train()` correctly
establishes and stores an anchor, the pullback math is exactly correct (beta=0.5 toward a
zero-vector anchor exactly halves the weights), and `anchor_revert=False` remains a true no-op.
Then a real SUMO smoke run (`--rounds 1`, deliberately aggressive `--anchor_qgap_growth_threshold
1.5`, matching how item 20's own smoke test used a deliberately-easy-to-trigger threshold) confirmed
the mechanism fires repeatedly and logs correctly across all three cities, no crashes. Full `tests/`
suite re-run: same 3 pre-existing unrelated failures, no new regressions.

**Pilot launched** at the DEFAULT (moderate) threshold, matching item 22/23/24's exact protocol for
direct comparability (`environments_c1_4_6 --rounds 5 --local_episodes 2 --pad_to_true_holdout
--q_entropy_weight 0.05`), seeds 3/7/11 -- a first, deliberately small screen per the user's own
request to check whether it's worth a larger commitment before doing so. Results to follow.

**Result: genuinely mixed, not a clean win -- but informative about calibration, not a rejection of
the idea.**

| Seed | Pullback triggers this run | Best-round vs. baseline | Mean vs. baseline |
|---|---:|---:|---:|
| 3 | **0** (never engaged) | 0.0% (byte-identical to baseline) | 0.0% |
| 7 | 4 | **+18.3%** | +6.3% |
| 11 | 3 | -1.6% | -5.6% |

Aggregate: |diff|/SE = 0.83 (best-round), 0.06 (mean) -- essentially null at 3 seeds, driven by
seed 3 never triggering the mechanism at all (a true no-op run, giving zero information either way,
not a confirmed miss) and the two seeds that DID trigger disagreeing in direction. **Reading: the
default `--anchor_qgap_growth_threshold=3.0` is calibrated too conservatively to reliably engage --
1 of 3 seeds' Q-gap growth never crossed 3x its own round-start baseline at all during 5 rounds.**
This isn't evidence against the underlying idea (a good policy is reachable but not retained, and
Q-gap growth is a validated marker of drift toward that) -- it's evidence the specific threshold
chosen for this first pilot doesn't fire often enough to be tested fairly. Per the user's own
framing (test small, then either scale up or improve first): **not yet worth a larger commitment as-
is; improving the threshold sensitivity is the right next step before spending more compute**, not
concluding the mechanism doesn't work from an undersampled trigger rate. A lower growth threshold
(more sensitive, e.g. 2.0x) is the natural next pilot -- launching next.

**More sensitive threshold (2.0x) result: now engages reliably in all 3 seeds, still directionally
promising but not yet significant.**

| Seed | Pullback triggers | Best-round vs. baseline | Mean vs. baseline |
|---|---:|---:|---:|
| 3 | 14 | +7.0% | +4.0% |
| 7 | 27 | **+36.7%** | +11.4% |
| 11 | 27 | -4.7% | -6.1% |

Aggregate: |diff|/SE = 1.07 (best-round), 0.58 (mean) -- still below the bar, but the calibration
issue is resolved (the mechanism now fires 14-27 times per run instead of 0-4) and 2 of 3 seeds are
clearly positive. **Seed 11 is notable: it is the SAME seed that showed the negative/reversing
result for both TC-FedAvg (§82) and recurrent policy (§81)** -- three independent, unrelated
mechanisms all found seed 11 to be their worst performer, suggestive that this particular training
draw is just a harder starting point for this roster generally, not specific evidence against any
one of these interventions. Given system load was severe during this run (see below), and given
this is genuinely promising-but-unresolved at 3 seeds (matching the profile that has gone both ways
elsewhere in this document), extending to 6 seeds is the right next step once compute is available
again -- not yet done as of this writing, holding off due to heavy concurrent system load from the
§85/86 re-verification batch still running.

**Full 6-seed result (seeds 17/21/25 added, once system load cleared): directionally positive but
does NOT clear the significance bar -- inconclusive, same honest treatment as item 23/TC-FedAvg.**

| | \|diff\|/SE best-round | \|diff\|/SE mean |
|---|---:|---:|
| 6 seeds, 2.0x threshold | **1.53** | **0.90** |

Per-seed: seed 3 +7.0%/+4.0%, seed 7 +36.7%/+11.4%, seed 11 -4.7%/-6.1%, seed 17 +10.0%/+7.0%, seed
21 +12.5%/+2.0%, seed 25 -2.6%/-2.9%. **4 of 6 seeds positive** (one strong outlier at seed 7,
+36.7%), 2 mildly negative (seeds 11 and 25). Seed 11 negative yet again -- now the fourth different
mechanism this session (TC-FedAvg, recurrent policy, and both anchor-revert thresholds) where this
specific seed underperforms, strengthening the read that it's a generically hard training draw for
this roster rather than evidence against any of these interventions individually.

**Verdict: Self-Anchoring Training with Confidence-Gated Reversion is closed as inconclusive, not
confirmed.** The idea is well-motivated (built directly from this project's own validated Q-gap/
lock-in evidence, not a borrowed heuristic) and the calibration fix (moving from the too-conservative
default to a threshold that actually engages) was a real, necessary correction -- but even properly
calibrated and engaging reliably (10-27 triggers per run across all 6 seeds), the aggregate effect
doesn't reach this project's own bar. A majority-positive, non-significant result at 6 seeds is
exactly the profile this document treats as "a real, plausible direction that didn't pan out to
significance," not as either a confirmed win or a clean miss -- consistent with how items 23 and
TC-FedAvg were closed out. Not pursuing further tuning (e.g. a third threshold value) without a
different reason to believe the next value would behave qualitatively differently -- matches this
project's standing discipline against endless post-hoc hyperparameter search on an already-tested
idea.

## 91. Four candidate "significant improvement" ideas, per direct user request after §90's anchor-
    revert closed out inconclusive: pre-registering the plan before results are known

**2026-09-07.** User asked directly what could SIGNIFICANTLY improve on what's been found so far
(not just another modest lever), explicitly ruling out re-litigating what's already been tried.
Four candidates proposed, each targeting the confident-lock-in/retention bottleneck via a mechanism
genuinely different from everything tried tonight, to be tested in whatever order with the same
discipline (implement, verify, small pilot, decide, log, move on) while unsupervised:

1. **True ensemble of independently-trained models at deployment** -- different from item 21
   (§79/SWA-ensemble), which combined temporally-adjacent checkpoints from ONE training run
   (highly correlated, only conditionally helpful). Majority-voting genuinely independent seeds'
   final checkpoints is a stronger form of ensembling (decorrelated errors). Cheapest to test --
   reuses checkpoints already on disk from tonight's item 22/23/24/TC-FedAvg baseline runs (6
   independently-trained seeds, same architecture/protocol), no new training needed.
2. **Conservative Q-Learning (CQL), discrete form** -- an established offline-RL technique that
   directly penalizes Q-value overestimation (logsumexp over valid actions minus the taken action's
   Q-value), unlike `--q_entropy_weight` (penalizes ANY peaked distribution, including confidence in
   the CORRECT action). Targets confident lock-in from the loss-function level rather than a
   post-hoc correction (unlike §90's anchor-revert).
3. **Distributional RL (QR-DQN-style)** -- learn a distribution over returns per action instead of a
   scalar Q-value. Structurally resists the exact failure mode (collapsing to an overconfident point
   estimate) rather than correcting for it after the fact.
4. **Proper meta-learning aggregation (real MAML)** -- item 24 tested `--fedavg_blend`, a crude
   single-hyperparameter proxy for "optimize for fine-tuneability," and it came back null (§83).
   Actual MAML computes gradients through the fine-tuning process itself, directly optimizing the
   shared initialization for the one thing proven to work here (fine-tuning, §66-70) -- a more
   principled version of an idea only weakly tested so far. Highest implementation complexity
   (second-order gradients), attempted last if time/energy permits.

**Order chosen: 1 (ensemble) -> 2 (CQL) -> 3 (distributional RL) -> 4 (MAML)**, roughly cheapest/
fastest-signal first. Item 1 launched using existing checkpoints (no training needed, 30-episode
confirmatory rigor directly since no new compute is being spent). Item 2 implemented
(`agents/dqn.py`'s `cql_weight` flag, verified via unit test + real SUMO smoke run, see the commit
history) and its 3-seed pilot (`--cql_weight 0.1`, matching the standard `environments_c1_4_6`
protocol) launched. Item 3 (QR-DQN, `agents/networks.py`'s `distributional`/`n_quantiles` +
`agents/qrdqn.py::QRDQNAgent`) also implemented and verified (pure-Python mechanics test + real SUMO
smoke run, both clean) -- its own pilot held back briefly since the system was oversubscribed
(load ~22 on 12 cores) from items 1/2 already running concurrently; launching once load clears.
Results to follow for all three.

**CQL (item 2) 3-seed result: the strongest, most unanimous first screen since item 22 and
sequential training -- both measures already clear the bar, no exceptions across seeds.**

| | \|diff\|/SE best-round | \|diff\|/SE mean |
|---|---:|---:|
| `--cql_weight 0.1`, 3 seeds | **2.35** | **2.80** |

Per-seed: seed 3 +13.9%/+5.3%, seed 7 +2.4%/+2.5%, seed 11 +16.8%/+8.2% -- **all three positive, no
reversals.** This is the same qualitative shape as item 22's and sequential training's own confirmed
results (a majority/unanimous positive direction, not one outlier seed dragging the average) rather
than TC-FedAvg/recurrent's pattern (mixed directions). Extending to 6 seeds (17/21/25) immediately
before calling this confirmed, per standing discipline -- launched, results to follow.

**6-seed result: weakens substantially -- another few-seed mirage, NOT confirmed.**

| | \|diff\|/SE best-round | \|diff\|/SE mean |
|---|---:|---:|
| 3 seeds | 2.35 | 2.80 |
| **6 seeds** | **1.05** | **1.14** |

Per-seed: seed 3 +13.9%/+5.3%, seed 7 +2.4%/+2.5%, seed 11 +16.8%/+8.2%, seed 17 +10.0%/+7.9%,
**seed 21 -14.4%/-4.1% (a hard reversal)**, seed 25 +0.2%/-0.9% (essentially flat). 4 of 6 positive,
but this is now the same "mixed, not confirmed" profile as anchor-revert (§90) and TC-FedAvg (§82),
not the unanimous-direction pattern that actually held up for item 22 and sequential training. The
initial 3-seed screen's unanimity (all 3 positive, no exceptions) turned out to be, in hindsight, an
unrepresentative sample rather than a signal of unusual robustness -- a useful reminder that even a
CLEAN 3-seed screen with no internal disagreement is not sufficient on its own; this document's
6-seed-before-confirming discipline exists precisely to catch cases like this. **CQL (item 2 of §91)
closed as not confirmed at the tested weight (0.1).** Not pursuing further weight tuning without a
specific reason to expect a different value to behave qualitatively differently, matching this
project's standing discipline against endless post-hoc hyperparameter search.

**Item 3 (QR-DQN) pilot launched, seeds 3/7/11.** Note: QR-DQN does not support
`--q_entropy_weight` (deliberately out of scope, see `agents/qrdqn.py`'s docstring -- a
distributional analogue of that regularizer is a separate design question), so comparing it against
tonight's standard `q_entropy_weight=0.05` baseline data would confound "distributional RL" with
"no q-entropy regularization." Launched a MATCHED plain-`--algo dqn` baseline (same 3 seeds, same
protocol, `q_entropy_weight` at its CLI default of 0.0) alongside it for a clean, single-variable
comparison. Results to follow for both.

**Item 3 (QR-DQN) 3-seed result: negative, not just unconfirmed -- majority of seeds underperform
the matched baseline on both measures, and the aggregate direction itself points the wrong way.**

| | \|diff\|/SE best-round | \|diff\|/SE mean |
|---|---:|---:|
| QR-DQN (`--algo qrdqn`) vs. matched no-q_entropy baseline, 3 seeds | 1.69 | 1.13 |

Per-seed: seed 3 -12.5%/-5.2%, seed 7 -20.6%/-9.0%, seed 11 -1.1%/+2.1% -- **2 of 3 seeds worse on
both measures**, the third essentially flat. Unlike CQL's item (which at least had a clean, unanimous
3-seed screen before weakening at 6), this pilot never produced a positive signal to begin with --
the diff is negative (QR-DQN underperforming) on both aggregate measures, and neither clears the
project's \|diff\|/SE >= 2 bar in either direction. Per standing discipline (extend to 6 seeds only
when a pilot shows a promising, majority-positive direction), **this does not warrant 6-seed
escalation** -- there is no positive trend to confirm. **Item 3 (QR-DQN) closed as a negative
result at 3 seeds**, distinct from CQL/TC-FedAvg/anchor-revert's "promising-then-null" pattern: this
one simply didn't show promise from the start. A plausible mechanistic read (not verified further,
noted for completeness): the quantile-regression loss is a harder optimization target than scalar
TD error at this project's per-city sample budget (2 local episodes/round, 5 rounds) -- the
structural resistance to overconfident point estimates may need more gradient steps to pay off than
this project's standard cheap-pilot budget provides, but testing that would be a new, separate
experiment (a QR-DQN budget curve), not a re-run of this one. Run dirs: QR-DQN
`results/run_2026_09_07-03_39_01_748750` (s3), `results/run_2026_09_07-03_39_01_748747` (s7),
`results/run_2026_09_07-04_20_38_758259` (s11); matched baseline
`results/run_2026_09_07-03_39_27_749157` (s3), `results/run_2026_09_07-03_39_27_749156` (s7),
`results/run_2026_09_07-04_18_44_757790` (s11).

**Three of four §91 candidates now resolved: ensemble (pending its own eval's completion), CQL
(closed not-confirmed), QR-DQN (closed negative). Proceeding to item 4 (proper MAML meta-learning
aggregation), the highest-complexity candidate, per the pre-registered order and the user's standing
autonomous-work grant.**

**Item 4 (proper MAML) implemented, 2026-09-07: `federated/maml.py` +
`diagnostics/maml_fedavg.py`.** Genuinely second-order, NOT a repeat of item 24's Reptile-style
`--fedavg_blend` (already closed null, §83): uses `torch.func.functional_call` to run each city's
k inner adaptation steps as a hand-rolled, fully differentiable SGD loop (`create_graph=True`), then
backprops a query-batch loss through that whole chain back to the ORIGINAL (pre-adaptation) global
parameters -- that gradient, sample-count-weighted across cities, IS the meta-gradient, applied as
one Adam step on the shared network. This replaces FedAvg's "average client state dicts" step
entirely rather than reweighting it. Verified two ways before spending any real training compute:
(1) two new unit tests in `tests/test_flag_wiring.py` (`test_maml_inner_adapt_reduces_support_loss`,
`test_maml_meta_gradient_differs_from_reptile_delta`) using a tiny synthetic network and fabricated
batches, both passing -- the second specifically checks the real MAML gradient is NOT numerically
identical (cosine similarity) to the naive first-order Reptile delta, guarding against silently
re-testing item 24 under a new name if `create_graph=True` were somehow not actually keeping the
inner loop differentiable; (2) a real-SUMO smoke test (`environments_c1_4_6`, 2 rounds, 1 collect
episode/round, seed 3) launched to confirm the driver script runs end to end without crashing.
Full test suite (20/20) still green. Smoke-test and pilot results to follow.

**Smoke test result: clean, exit 0, no crash.** 2 rounds, `environments_c1_4_6`, seed 3, 1 collect
episode/round, 2 inner steps: all 3 cities contributed a meta-gradient both rounds
(`cities_updated=3`), query loss finite and moving (0.4967 -> 0.5276), holdout reward moved
round-to-round (-8536.70 random-init -> -8647.76 -> -8443.35, single eval episode so not
informative about direction yet, just confirms the mechanism runs end to end without erroring).
**Real pilot launch deliberately held**, not because of any implementation concern -- the machine is
still running the §87 PCFT re-verification (3 processes) and the item-1 independent-ensemble eval
(1 process) from earlier tonight, load average steady around 21 on this 12-core box. Launching 3
more concurrent processes on top of that would slow every already-hours-deep job further for no
good reason; queued to launch once one of those frees capacity.

**Update: PCFT re-verification checked and is NOT close to done (still mid-flight, not stalled)** --
all 3 seeds have finished their first focus+3-fedavg-round phase (city_4 warm-up -> focus on city_6
-> 3 FedAvg rounds across [city_4, city_6]) and just started the SECOND phase (focus on city_1, the
roster's biggest city at 16 intersections, followed by another 3 FedAvg rounds across all three
cities) -- a whole additional multi-round phase remains, likely another 1-2+ hours given city_1's
size. The independent-ensemble eval's log is still just its startup warnings after ~10 hours of
climbing CPU time (not stuck -- CPU time keeps growing -- just fully stdout-buffered until the
process exits or a buffer threshold is hit); at this roster's observed ~7 min/eval-episode pace,
evaluating 6 checkpoints + SWA-average + majority-vote-ensemble at 30 episodes each (~240
episode-evals total) plausibly needs most of a day. Neither is freeing capacity soon. Since load
had eased somewhat (15.5-17 vs. the earlier 21) and RAM headroom is ample (17GB free), launched ONE
MAML pilot seed now (seed 3, `results/pilot_maml_logs/maml_s3.log`) rather than all 3 at once, to
get a real comparable data point without doubling contention on top of two already many-hours-deep
jobs -- seeds 7/11 queued for whenever more capacity frees (either job finishing, or seed 3
finishing and freeing its own slot).

**MAML pilot seed 3, 3 of 5 rounds in: a clean, unambiguous negative trend, ending in a full
confident lock-in.** Round 0 (random init): -8585.72. Round 1: -8676.93. Round 2: -9544.67. Round 3:
**-10150.91, std=0.00** -- the exact byte-identical-across-episodes confident-lock-in signature
characterized in §32-34, now reached by round 3 of a brand-new mechanism. Every single round has
been WORSE than the one before it, including worse than random init from round 1 onward -- not a
noisy or mixed signal, a monotonic decline. **Deliberately NOT launching seeds 7/11 to chase this
further before letting seed 3 finish its remaining 2 rounds**, unlike CQL's case (which had a
genuinely promising, unanimous 3-seed screen worth extending) -- this is closer to QR-DQN's
"never showed promise to begin with" pattern, except visible even more clearly at a single seed,
given each additional seed costs several hours of wall-clock at this roster's eval pace. A
plausible mechanistic read, not yet verified further: differentiating through several inner SGD
steps (`create_graph=True`) means the meta-gradient's scale/direction depends on second-order
curvature information that a plain single-step DQN update never has to reason about -- if that
curvature estimate is noisy this early in training (few samples, still-random features), the
meta-gradient step could easily be a worse update than the ordinary first-order one FedAvg's local
training already uses, compounding round over round exactly as observed. Final verdict pending
rounds 4/5, but already trending toward closing this as a negative result without further seeds.

**Round 4 confirms full, stable lock-in: -10150.91, std=0.00 -- byte-identical to round 3's
number.** Not just "the same failure mode recurring," the exact same reward value twice in a row --
the policy stopped changing in any way that matters to the holdout eval between rounds 3 and 4.
Combined with the strictly monotonic decline through rounds 0-3, this is now about as clean a
negative result as this document produces. Per this session's standing discipline (extend to more
seeds only on a promising trend), **NOT launching seeds 7/11** -- there is nothing promising to
confirm, and each additional seed costs several more hours at this roster's eval pace. Letting round
5 finish for a complete record, then closing item 4 (proper MAML) as a negative/null result at the
implementation and single-seed-pilot level, same treatment as QR-DQN (item 3).

**Round 5 confirms: -10150.91, std=0.00 -- identical to rounds 3 and 4, three rounds running.**
Final trajectory across all 5 rounds: random-init -8585.72 -> R1 -8676.93 -> R2 -9544.67 -> R3
-10150.91 (std=0.00) -> R4 -10150.91 (std=0.00) -> R5 -10150.91 (std=0.00). Monotonic decline into a
fully stable confident lock-in that then never moves again -- the meta-gradient step didn't just
occasionally land badly, it converged the policy to a fixed degenerate point and kept reproducing
the identical update from there for two additional rounds. **Item 4 (proper MAML) CLOSED as a
negative result at n=1 seed**, matching QR-DQN's treatment (item 3) -- no positive trend anywhere in
this seed's trajectory to justify the multi-hour cost of replicating on seeds 7/11. Unlike QR-DQN
(never showed promise at all), MAML actively made things worse than random init from round 1 onward
and then locked -- if anything a cleaner negative signal, not requiring more seeds to interpret.

**A `/simplify` cleanup pass over items 2-4's implementation code (CQL/QR-DQN/MAML + the RNG-fix
evaluator changes) found and fixed a real correctness bug in the exact MAML training loop above,**
independent of and not affecting the negative verdict already reached. `diagnostics/maml_fedavg.py`
weighted each city's meta-gradient contribution by `args.batch_size` -- a constant, identical for
every city every round -- despite a code comment explicitly claiming "sample-count weighting, same
convention as plain FedAvg." Real FedAvg (`federated/aggregation.py`) weights each client by its
actual produced data volume, which genuinely varies here (`city_1`, 16 intersections, produces far
more transitions per episode than `city_4`'s 3). This silently degenerated into an unweighted
average across contributing cities regardless of how much real data each one contributed. **Fixed**:
now weights by `len(buf)`, each city's real accumulated transition count, and the hand-rolled
gradient accumulation was replaced with a direct call to `federated/aggregation.py::weighted_average`
(already generic over any list of same-shaped tensor dicts, not state-dict-specific) instead of a
parallel reimplementation. Two smaller fixes from the same pass: a redundant per-city clone of
`global_state`/`target_state` (identical across every city within a round, since neither changes
until the round's single `meta_optimizer.step()` at the end) was hoisted to once per round; and a
repeated `algo not in ("ppo", "qrdqn") and not use_batchnorm` boolean condition, spelled out twice in
`federated/parallel_server.py` (once for `self.head_fix`, once for the `head_key_names()` call), was
deduplicated into one local variable. All four fixes verified via the full test suite (23/23 at the
time) plus a real-SUMO smoke re-run of `maml_fedavg.py` confirming clean end-to-end behavior after
the change. Deliberately NOT touched in the same pass (flagged, not fixed): `agents/qrdqn.py`'s
`optimize()` and `federated/maml.py`'s `_q_loss_functional()` both duplicate significant chunks of
`agents/dqn.py::DQNAgent.optimize()`'s shared plumbing (batch collation, FedProx term, grad-clip/
target-sync) -- real, valid simplification targets, but deliberately deferred rather than refactored
mid-session, since that would mean editing the exact shared core training method every other live
and historical experiment in this codebase depends on, for a maintainability-only payoff with no
correctness upside. Commits: `b98cf7f` (the fix), `a458b0d` and earlier (the code this was found in).

**Interim PCFT re-verification data point, read with real caution: seed 3's post-focus-on-city_1
number is striking (-2108.94), but seeds 7/11 show nothing like it at the same pipeline stage.**
After the focus phase on `city_1` (the last, biggest city to be phased in) but BEFORE the final
3-round FedAvg pool across all three cities: seed 3 reaches mean_reward=-2108.94 (std 168.92) --
roughly 4-5x better than anything else in this entire re-verification run so far (every other
number recorded, this seed and both others, is in the -6400 to -9930 range). Seeds 7 and 11 at the
exact same pipeline stage: -9551.04 and -9932.87 respectively -- ordinary, unremarkable numbers,
no sign of anything similar. **This is the same "one outlier seed, others unremarkable" shape this
document has flagged as a red flag many times before (§11->§12, §30->§31, §46->§47, and structurally
identical to §51/§52's single "escape round" checkpoint)** -- not, on its own, evidence of anything
about PCFT as a mechanism. Two reasons for extra caution here specifically: (1) this is BEFORE the
final FedAvg phase, not the run's actual endpoint -- §51/§52 showed good checkpoints found by
ordinary gradient steps are frequently NOT retained through subsequent training, so seed 3 sliding
back toward the -9000s over the next 3 FedAvg rounds would be unsurprising, not a contradiction;
(2) even if it holds, n=1-of-3 is not a basis for any claim, "revolutionary" or otherwise. Recording
this now, before the final numbers are in, specifically so this document's own final verdict can be
checked against this interim read rather than only against hindsight. Full 3-seed final comparison
still pending -- the run has not yet finished.

**Update: the predicted relapse happened.** Seed 3's first FedAvg round with all 3 cities pooled
(`['city_4','city_6','city_1']`) landed at -4793.17 -- more than 2x worse than the -2108.94
pre-pooling number, moving back toward this run's typical range, exactly the "reachable, not
retained" pattern §51/§52 already characterized. Seed 7 stayed flat-bad (-9551.04 -> -9729.73);
seed 11 improved some but is still deep in bad territory (-9932.87 -> -7391.74). Two more FedAvg
rounds remain in this final phase before the run's actual endpoint -- not calling this closed yet,
but the interim outlier is already fading as predicted, reinforcing rather than overturning this
document's standing read that a good-looking checkpoint reached mid-training here is not a reliable
signal of what the FINAL model will look like.

**Update, round 2/3 of the final phase: seed 3's relapse continues (-4793.17 -> -6207.33), now most
of the way back to this run's typical range.** Seed 7 ticked up slightly (-9729.73 -> -8169.70,
still bad); seed 11 relapsed hard (-7391.74 -> -9912.18, essentially back to floor). One round left
(3/3) plus the final forgetting check before this run is done. Trajectory so far across all three
seeds: whatever caused seed 3's brief -2108.94 spike did not survive being pooled back into
multi-city FedAvg, consistent with every other "good checkpoint isn't retained" finding in this
document (§28, §51/§52, §69/§70). Nothing in this run looks headed toward a "revolutionary" verdict
-- final numbers to follow once round 3/3 and the forgetting check land.

**CORRECTION, final round 3/3: the predicted continued relapse did NOT happen -- all three seeds
recovered and PCFT's final number beats the standard fedavg baseline's best-EVER round, unanimously,
clearing this project's significance bar.** Final holdout numbers (round 3/3, all 3 cities pooled):
seed 3 -3649.15 (up from round 2's -6207.33), seed 7 -7050.03 (up from -8169.70), seed 11 -7720.92
(up from -9912.18) -- every seed improved in its last round rather than continuing to slide, the
opposite of what the round-1/round-2 trend predicted. Compared against the standard
`environments_c1_4_6` `fedavg` baseline's own 6-seed data (`baseline_best`/`baseline_mean` from this
session's CQL/QR-DQN/MAML comparisons):

| measure | \|diff\|/SE | direction |
|---|---:|---|
| PCFT final round vs. baseline best-ever round | **2.40** | PCFT better, all 3 seeds (+14% to +61%) |
| PCFT best-ever round (across its whole curriculum) vs. baseline best-ever round | **3.03** | PCFT better, all 3 seeds (+18% to +78%) |
| PCFT mean (across its whole curriculum) vs. baseline mean | **2.39** | PCFT better, all 3 seeds (+3% to +25%) |

**All three measures clear this project's |diff|/SE >= 2 bar, unanimously, no seed disagreeing on
direction.** This is a real, first-time-this-session result for PCFT as a mechanism.

**Read with EXACTLY the caution this document has now learned to apply to a clean 3-seed screen --
CQL (§91) was JUST as unanimous and clean at 3 seeds (2.35/2.80) and evaporated to 1.05/1.14 at 6.**
Two additional reasons for caution specific to PCFT: (1) **budget confound** -- PCFT's total
training volume (10 warm-up + 2x(5 focus + 3x2 fedavg-round local episodes) = ~32 city-episode-
equivalents spread across an uneven curriculum) is not a clean apples-to-apples match against the
baseline's uniform 5-round x 2-local-episode design, and PCFT explicitly embeds §66-70's
already-confirmed focus/fine-tune mechanism at every new-city step -- so this result may be
re-confirming that fine-tuning helps (already known) rather than proving anything new about
curriculum ORDERING specifically; (2) **within-run volatility remains enormous** -- seed 3 alone
swung from -9827.82 to -2108.94 to -3649.15 across its last three logged evals, a >4x range, the
same "reachable, not retained, and not stably reproducible round-to-round" instability this document
has characterized throughout (§32-34/§51-57) -- the specific "final" number is where this particular
round BUDGET happened to land, not evidence the run has settled anywhere durable.

**Per this session's own standing discipline (a promising 3-seed screen is extended to 6 before
being trusted, no exceptions after tonight's CQL lesson): launching seeds 17/21/25 once the current
3 seeds' processes actually exit** (all three are finishing their final forgetting-check phase now),
**before this can be called anything more than a lead.** Not declaring this "revolutionary" and not
closing it out either -- correctly bucketed as "promising, unconfirmed," identical treatment to
every other 3-seed screen tonight regardless of how the numbers look at this stage.

**6-seed result: CONFIRMED -- unlike CQL and TC-FedAvg, this one held up and got STRONGER, not
weaker, going from 3 to 6 seeds.** Seeds 17/21/25 final holdout numbers: -9158.86, -5693.49,
-9332.96 respectively (vs. their own baselines -10225.42/-9018.52/-8997.15 best-ever). Full 6-seed
comparison:

| measure | 3-seed \|diff\|/SE | 6-seed \|diff\|/SE |
|---|---:|---:|
| PCFT final round vs. baseline best-ever round | 2.40 | **2.42** |
| PCFT best-ever round vs. baseline best-ever round | 3.03 | **3.42** |
| PCFT mean vs. baseline mean | 2.39 | **2.70** |

All three measures still clear the bar; 5 of 6 seeds positive on every single measure (per-seed %:
seed3 +61.1/+77.5/+24.9, seed7 +22.9/+57.2/+14.7, seed11 +14.3/+17.9/+2.8, seed17 +10.4/+13.1/+7.5,
seed21 +36.9/+36.9/+9.3, seed25 -3.7/+24.5/+3.4 -- final/best/mean % respectively). The lone
exception (seed25's final-round measure, -3.7%) is mild and doesn't undermine the other two measures
for that same seed. **This makes PCFT the third confirmed training-time/curriculum result of the
whole investigation, alongside item 22 (reward shaping, ~2.5) and sequential training (1.9-4.2) --
and by two of three measures (best-ever, mean) it is now the STRONGEST of the three.** The budget/
fine-tuning-confound caveat above still stands unresolved (an ablation isolating curriculum ordering
from the embedded per-city focus/fine-tune steps has not been run) and the enormous within-run
volatility caveat still stands too -- neither is retracted by this confirmation, both remain open
threads for anyone building on this result. No process errors across any of the 6 seeds. Raw logs:
`results/pilot_pcft_logs/pcft_reverify_s{3,7,11,17,21,25}.log`.

**§91 item 1 (true ensemble of independently-trained seeds) result: finished after ~13 hours,
partially usable, and exposed a real bug.** `diagnostics/swa_reeval.py` evaluated the 6 independent
seeds' final `run_2026_09_06-*` checkpoints (the same seeds used throughout tonight's §91 baseline
comparisons) three ways against the true holdout, 30 episodes each: individual checkpoints
(-9532.00, -9256.11, -9676.57, -10247.97, -10089.56, -9240.70 -- mean of means -9673.82, best
individual -9240.70), SWA weight-average of all 6 (**-9068.94**, beating every individual
checkpoint's own mean -- a small but real-looking effect from combining independently-trained
models via weight averaging, distinct from item 21's same-run temporally-adjacent-checkpoint SWA),
and majority-vote ensemble (**crashed on all 30 episodes**). Root cause: `HoldoutEvaluator` always
calls every policy's `.act(obs, explore=False, ts_id=ts_id)` (needed by recurrent agents to track
per-intersection hidden state), but `EnsemblePolicy.act()` in `swa_reeval.py` never accepted
`ts_id` at all -- a straightforward, if long-undiscovered, signature mismatch. This cascaded into a
second, independent bug: `federated/evaluator.py::HoldoutEvaluator.evaluate()`'s all-episodes-failed
fallback return dict was missing `std_reward` and several other keys the normal result dict always
has, so `swa_reeval.py`'s own `print(f"...{result['std_reward']:.2f}")` crashed with a confusing
`KeyError` instead of surfacing the real (already-logged) per-episode failure clearly. **Both fixed**
(`EnsemblePolicy.act()` now accepts and forwards `ts_id`; the fallback dict now carries the same key
shape as the normal one, just zeroed/empty) and verified via the existing test suite (no new
dedicated test added -- the fix is a straightforward signature/shape correction, not new behavior
needing its own coverage). **The majority-vote result itself still needs a re-run under the fix** --
not yet done as of this writeup. Commit: `c73644c`.

## 92. Bounded Q-head and slow-trunk/fast-head learning-rate split: two architecture-level ideas
    targeting the confident-lock-in RETENTION mechanism directly, per direct user request

**2026-09-07.** Following a user-led discussion of why fine-tuning (§66-70) works so much better
than every training/aggregation-time lever tried (it sidesteps the zero-shot generalization
requirement entirely by using real target-city data) and why architecture-level attempts at
compositional topology features (the base network's own_obs/neighbor_obs/mask scheme, TC-FedAvg's
FiLM conditioning, §71's wider training roster) have all failed to produce a network that RETAINS
whatever it learns (§51/§52's "reachable but not retained" pattern) -- two new architecture changes
were proposed, implemented, and dummy-trained specifically targeting retention rather than
representation capacity, in a live back-and-forth with the user rather than an unsupervised
overnight stretch.

**1. `--bounded_q`/`--q_bound_scale`** (`agents/networks.py`): caps the Q-head's cross-action
SPREAD (the exact top1-top2 gap the confident-lock-in mechanism, §32-34, is measured by) via a
`tanh` squash relative to that state's own mean Q -- a hard architectural ceiling, unlike
`--q_entropy_weight`/`--cql_weight` (both loss-level preferences that leave the network fully able
to represent an arbitrarily large gap and only discourage it on average, which a single
confidently-locked round can still evade). Absolute Q magnitude is untouched, only the spread.
Verified via 3 unit tests (`tests/test_flag_wiring.py`): caps the gap even under deliberately
adversarial preactivations (weights x1000), preserves the mean-Q term exactly, and is a byte-exact
no-op at the default. A 1-round smoke test ran clean through the real `--parallel` pipeline before
any real compute was spent.

**Real 3-seed pilot result (`q_bound_scale=5.0`, matching the standard `environments_c1_4_6`
protocol exactly -- no `--dueling`, `--q_entropy_weight 0.05`, seeds 3/7/11): a clean null.**

| measure | \|diff\|/SE | per-seed % (3/7/11) |
|---|---:|---|
| best-ever round vs. baseline best | 0.22 | -1.0% / +2.1% / -2.5% |
| mean vs. baseline mean | 0.07 | +1.1% / +0.6% / -2.0% |

Both measures are indistinguishable from noise -- not better, not worse. Notably, seeds 7 and 11
showed a clean, monotonically improving trend with no lock-in signature through round 4, but seed 11
relapsed hard on the final round (-9230.65 -> -9845.92), undoing that trend and landing the whole
pilot at a flat null rather than anything resembling a win. **Closed as a null result at 3 seeds** --
no promising direction to justify 6-seed escalation, same treatment as QR-DQN.

**2. `--trunk_lr_scale`** (`agents/dqn.py`): splits the optimizer into two parameter groups --
the "trunk" (own/neighbor encoders, attention, hop embedding -- everything upstream of the Q-head
that builds the shared representation) gets a slower learning rate than the head, so a
representation built one round isn't fully overwritten by the next city's gradients before it can
consolidate. Deliberately implemented as a differential-LR split rather than a full LoRA-style
adapter module -- cheaper to build and test first; a real adapter would be the natural next step if
this showed promise. Verified via 2 unit tests (trunk moves measurably less than the head under a
real optimizer step; `trunk_lr_scale=1.0` produces the exact same single-param-group optimizer as
before this flag existed) plus a clean 1-round smoke test.

**Real 3-seed pilot result (`trunk_lr_scale=0.1`, i.e. the trunk learns 10x slower than the head,
same protocol as above): a real NEGATIVE result, unanimous across all 3 seeds.**

| measure | \|diff\|/SE | per-seed % (3/7/11) |
|---|---:|---|
| best-ever round vs. baseline best | **2.15** | -0.3% / -5.2% / **-13.3%** |
| mean vs. baseline mean | **1.99** | -0.5% / -3.4% / **-8.3%** |

Both measures are already brushing this project's significance bar -- in the WRONG direction, with
every single seed worse than baseline, no exceptions. Seed 11 in particular never trained
meaningfully at all: locked in the -10200 to -10315 range for all 5 rounds with no improvement from
round 1 onward. **Plausible mechanistic read:** at 10x slowdown, the trunk (still random-init at the
start of training) can't adapt fast enough to build even a basic usable representation before the
head is already trying to read values off it -- a starvation effect, not the intended "protect an
already-good representation" effect, since there's no good representation yet this early for the
mechanism to protect. **Closed as a negative result at 3 seeds** -- no positive trend to chase, and
the direction is clean and unanimous enough that this doesn't need 6-seed confirmation to interpret,
same treatment as QR-DQN and proper MAML.

**Both ideas closed within one live-conversation session (implement -> unit-test -> smoke-test ->
3-seed pilot -> decision), continuing this project's now well-established base rate: most new
levers, including carefully-motivated architecture-level ones aimed squarely at the diagnosed
mechanism, come back null or negative. Per direct user instruction, moving on to the next idea
rather than tuning `q_bound_scale`/`trunk_lr_scale` further without a specific reason to expect a
qualitatively different result from a different value.**

**3. `--lora_adapter`/`--lora_rank`** (`agents/networks.py`), tried immediately after per direct
user request: rather than restricting the trunk's own learning (`--trunk_lr_scale`'s approach, which
just came back negative -- plausibly because a still-random trunk early in training gets starved of
the updates it needs), this ADDS a small zero-initialized low-rank residual correction (down-project
to `--lora_rank`, up-project back) onto the combined own+neighbor features, right before the Q-head
-- pure extra capacity, with the trunk's own learning rate completely untouched. Zero-init on the
up-projection makes this an exact identity at construction (matching `topology_conditioned`'s own
zero-init-adapter convention), so it can't destabilize early training the way an arbitrarily
initialized residual branch could.

Verified via 2 unit tests before spending real compute: `lora_adapter=True` at construction is
numerically identical to `lora_adapter=False` (confirms the zero-init is actually zero and actually
applied); after 2 optimizer steps, both `lora_down` and `lora_up` have real, nonzero gradients. The
second test caught a genuine, expected subtlety along the way, not a bug: on the very FIRST
optimizer step, `lora_down` receives EXACTLY zero gradient (verified directly), because the chain
rule for `d(output)/d(lora_down)` is multiplied by `lora_up`'s all-zero weight matrix at that point
-- only `lora_up` gets a real gradient on step 1 (its output participates directly in the loss);
once `lora_up` moves off zero, `lora_down` starts receiving real gradient too, from step 2 onward.
This is the standard, textbook LoRA cold-start behavior, not an implementation defect -- the test
was corrected to check after 2 steps rather than asserting both move after a single step.

**The first real-SUMO `--parallel` smoke test caught an actual pre-existing wiring bug, not just
confirmed the mechanism.** `experiments/federated_training.py`'s `--parallel` branch builds a
`global_model` template (used only to construct the round-0 broadcast state) via a `_make_agent(...)`
call that was missing several newer flags entirely -- `cql_weight`, `anchor_revert`/its sub-flags,
`bounded_q`/`q_bound_scale`, `trunk_lr_scale`, and now `lora_adapter`/`lora_rank`. This had been a
silent, harmless gap for every one of those flags EXCEPT this one, because none of the others change
the network's actual PARAMETER SET -- `lora_adapter` is the first of them to add new learnable
tensors (`lora_down.weight`, `lora_up.weight`), so building that template without it produces a
state_dict missing those two keys, and every worker's `load_state_dict(strict=True)` on round 1
crashed with `Missing key(s): lora_down.weight, lora_up.weight`. Fixed by threading the full flag
set through that one call site (not just the two `lora_*` flags -- since this is exactly the
"flag/attribute silently doesn't reach where it needs to" bug class `tests/test_flag_wiring.py`
exists to catch, per its own docstring, the other flags were threaded through too while already
there, removing the latent gap for good rather than patching only today's symptom). Re-ran the
smoke test clean after the fix; full suite 27/27 passing throughout.

**Real 3-seed pilot result (`lora_rank=8`, same standard `environments_c1_4_6` protocol: no
`--dueling`, `--q_entropy_weight 0.05`, seeds 3/7/11): another clean null, same category as
`--bounded_q`.**

| measure | \|diff\|/SE | per-seed % (3/7/11) |
|---|---:|---|
| best-ever round vs. baseline best | 0.38 | -0.0% / -3.1% / **+8.2%** |
| mean vs. baseline mean | 0.28 | +1.1% / -1.6% / +1.5% |

Seed 11 hit a genuine standout round-3 number (-8269.51, the single best round of this pilot) but
didn't hold it -- relapsed back to ~-9300 by round 5, the same "reachable, not retained" shape as
everywhere else in this document. No seed shows a consistently better or worse trajectory than
baseline across the run; the aggregate nets out flat in both directions. **Closed as a null result
at 3 seeds** -- no promising trend to justify 6-seed escalation, third architecture-level idea
closed the same session it was proposed.

**Running tally, all three architecture-level retention ideas tried this session:** `--bounded_q`
(null, 0.22/0.07), `--trunk_lr_scale` (negative, 2.15/1.99), `--lora_adapter` (null, 0.38/0.28).
None moved the needle in either direction strongly enough to warrant further investment. Consistent
with this entire document's dominant finding: the confident-lock-in/retention mechanism has proven
resistant to every lever tried against it directly -- loss-level (`--q_entropy_weight`, `--cql_weight`,
distributional RL), post-hoc (self-anchoring), and now architectural (bounded spread, slow trunk,
added low-rank capacity) -- while the one thing that reliably helps (fine-tuning on real target-city
data, §66-70) works by sidestepping the zero-shot requirement entirely rather than fixing it.

## 93. §91 item 1's majority-vote ensemble, re-run under the `ts_id` fix: it BEATS all six
    individual checkpoints AND the SWA average -- the first eval-time lever here that is both
    real and deployable (single measurement, needs replication)

**2026-09-08.** §91 item 1 (independent-seed ensembling) finished after ~13 hours with two of its
three arms usable: individual checkpoints and the SWA weight-average (**-9068.94**, beating every
individual's own mean) landed, while the **majority-vote ensemble crashed on all 30 episodes** on a
signature mismatch (`EnsemblePolicy.act()` never accepted the `ts_id` kwarg `HoldoutEvaluator`
always passes), cascading into a second bug in the evaluator's all-episodes-failed fallback dict.
Both were fixed in `c73644c`, but **the majority-vote number itself was never re-measured** -- it
has sat open since 2026-09-07 as the one cheap, already-paid-for result still missing.

**Problem hit first: the original run's checkpoint set was not recoverable from the record.**
`results/pilot_ensemble_indep_seeds.log` logs only basenames (`global_round_005.pth` x6, since
`swa_reeval.py` prints `os.path.basename`), the invoking command was never written down anywhere,
and 43 different `run_2026_09_06-*` runs on `environments_c1_4_6` carry a `global_round_005.pth`.
**Process lesson, worth fixing: `swa_reeval.py` should log full checkpoint paths, and any
diagnostic launched by hand should have its exact command recorded in this document at launch
time** -- otherwise a re-run cannot be guaranteed to be a re-run.

**How the set was recovered and verified.** Selected the six runs that form a coherent §91 baseline
(one per seed 3/7/11/17/21/25, all `environments_c1_4_6`, `q_entropy_weight=0.05`,
`potential_shaping_weight=0.0`, `cql_weight=0.0`, `dueling=False`, `n_step=1`,
`pad_to_true_holdout=True`, 5 rounds; launch batches `02_01_01` = seeds 3/7/11 and `00_32_33` =
seeds 17/21/25), then ran a **1-episode smoke test** whose individual-checkpoint arm doubles as an
identity check against §91's recorded 30-episode numbers:

| seed | §91 recorded (30 ep) | smoke test (1 ep) | delta |
|---|---:|---:|---:|
| 3  | -9532.00 | -9467.35 | +0.7% |
| 7  | -9256.11 | -9359.63 | -1.1% |
| 11 | -9676.57 | -9754.08 | -0.8% |
| 17 | -10247.97 | -10271.26 | -0.2% |
| 21 | -10089.56 | -10156.12 | -0.7% |
| 25 | -9240.70 | -9315.06 | -0.8% |

Same ordering, every value within ~1%. **This is strong evidence the correct six checkpoints were
recovered**, so the re-run's numbers are directly comparable to §91's recorded individual and SWA
values rather than being a separate experiment. (The residual differences are the expected
1-episode-vs-30-episode sampling gap, not a different model set -- a wrong set would not preserve
the ordering across six values spanning only ~1000 reward.)

**The `ts_id` fix is confirmed working:** the smoke test's ensemble arm completed normally where
every previous attempt raised. At 1 episode it scored **-8346.20, better than all six individuals**
(-9315.06 to -10271.26). **Read that as nothing more than "it runs"** -- n=1 episode, std=0.00 by
construction, and this document's standing pattern (§33, and §79's own volatile-vs-stable-window
reversal) is that short screens run optimistic. It is not a result.

**Launched for the real measurement:** `--episodes 30 --mode both` on the six verified checkpoints
(`results/ensemble_indep_seeds_rerun_2026_09_08.log`). Exact command, recorded here because the
original's was not (`swa_reeval.py` now prints full paths + argv itself, commit `7a36106`):

```bash
python diagnostics/swa_reeval.py \
  results/run_2026_09_06-02_01_01_410833/global_round_005.pth \  # seed 3
  results/run_2026_09_06-02_01_01_410836/global_round_005.pth \  # seed 7
  results/run_2026_09_06-02_01_01_410837/global_round_005.pth \  # seed 11
  results/run_2026_09_06-00_32_33_392699/global_round_005.pth \  # seed 17
  results/run_2026_09_06-00_32_33_392695/global_round_005.pth \  # seed 21
  results/run_2026_09_06-00_32_33_392698/global_round_005.pth \  # seed 25
  --base_dir environments_c1_4_6 --pad_to_true_holdout --episodes 30 --mode both
```
 `--mode both` rather than `ensemble` alone
costs one extra evaluation and buys an **independent replication of the -9068.94 SWA number**,
which is currently a single unreplicated measurement carrying the whole "combining independently-
trained models helps" claim. Took **2h28m** (05:33-08:01), not the ~13-16h expected from the
original's pace -- that run's 13 hours included 30 crash-and-retry episode cycles on the broken
ensemble arm.

### Result

**The individual and SWA arms reproduced EXACTLY -- to the cent, including their std values.**

| arm | this run | §91 recorded | episode-level std |
|---|---:|---:|---:|
| seed 3 | -9532.00 | -9532.00 | 54.93 |
| seed 7 | -9256.11 | -9256.11 | 131.67 |
| seed 11 | -9676.57 | -9676.57 | 101.11 |
| seed 17 | -10247.97 | -10247.97 | 23.79 |
| seed 21 | -10089.56 | -10089.56 | 204.08 |
| seed 25 | -9240.70 | -9240.70 | 79.64 |
| *individual mean* | *-9673.82* | *-9673.82* | |
| SWA weight-average | **-9068.94** | **-9068.94** | 40.49 |
| **majority-vote ensemble** | **-8507.91** | *(crashed)* | **422.02** |

Exact reproduction settles two things beyond argument: the six checkpoints are definitively the
original set (not merely a ~1%-similar one, as the smoke test could only suggest), and **the
evaluation is fully deterministic given `eval_sumo_seed`** -- so the new ensemble number was
measured under conditions identical to the numbers it is compared against, with zero eval-protocol
drift between the two runs. That is a cleaner comparison basis than most in this document.

**The majority-vote ensemble wins on every comparison available:**

| comparison | delta | relative |
|---|---:|---:|
| vs. best individual (-9240.70) | +732.79 | **+7.93%** |
| vs. SWA (-9068.94) | +561.03 | **+6.19%** |
| vs. individual mean (-9673.82) | +1165.91 | **+12.05%** |

It beats **6 of 6** individual members, not a subset -- so unlike the architecture-search leads of
§73-77 this cannot be one outlier member carrying a mean.

### Statistics, stated carefully -- the §70 trap applies here too

Computing |diff|/SE from the 30 episodes gives **9.35** vs. the best individual and **7.25** vs.
SWA. **Do not quote those as if they settled the general question.** As in §70, that statistic
measures episode-to-episode (SUMO-seed) variance *within fixed policies*; it is the right statistic
for "on this holdout traffic, is this specific ensemble better than this specific checkpoint" (a
legitimate deployment question, and the answer is a decisive yes) but the wrong one for "does
ensembling independently-trained seeds help in general." That claim needs **multiple disjoint
groups of seeds**, and this is n=1 ensemble built from n=1 group of six. **Verdict: a strong,
mechanistically coherent single measurement -- NOT confirmed at this project's multi-seed bar.**

### Mechanism: the ensemble is measurably NOT locked, and that is the point

Episode-level std, which this document has used since §33/§49 as a lock-in indicator (lower =
more locked, byte-identical rewards across different SUMO seeds being the extreme):

- individual members: 23.79 - 204.08 (seed 17's 23.79 is a partial-lock signature)
- SWA weight-average: **40.49** -- near the locked end, and notably *lower* than most of its own
  inputs. Averaging weights appears to preserve, even concentrate, the locked behaviour.
- majority-vote ensemble: **422.02** -- 2.1x higher than any individual member

**The ensemble responds to traffic conditions where its members do not.** This is exactly the
mechanism §79 hypothesized for it (a minority of confidently-locked members cannot dominate a
majority vote, with the confirmed lock-in rate ~6-7%, §50) and is the first direct measurement
supporting it. It also explains why the two combination methods diverge so sharply despite using
identical inputs: weight-space averaging blends the locked members *in*, vote-space combination
outvotes them.

### Why this is deployable where §79's version was not

§79 closed same-run, temporally-adjacent checkpoint combination as "real but not deployable": its
benefit was conditional on the window being volatile, and telling a volatile window from a stable
one in advance needs the same per-round eval sweep that would let you just pick the best round
directly. **That objection does not transfer.** Here there is no window and no hindsight selection
-- you train N seeds independently (which this project does anyway, for exactly the multi-seed
rigor it insists on) and vote. The cost is real but ordinary: N forward passes per intersection per
tick at inference, no extra training. It also *reuses compute already spent* -- every multi-seed
experiment in this document has been throwing away five of its six trained models.

### Scope: this does not change the project's headline

-8507.91 is still **~25,000x worse than `max_pressure`'s -0.34** and ~3,100x worse than
`fixed_time`'s -2.73. The ensemble improves a catastrophically bad policy by 8-12%; it does not
approach rule-based control. Its interest is mechanistic (direct evidence that lock-in is what
caps these checkpoints, and that it can be voted around at eval time) and methodological (a free
use for already-trained seeds), **not** as a path to competitive performance.

### Next steps this opens

1. **Replicate with a disjoint group of seeds** -- the one thing standing between this and a
   confirmed result. Cheap: the checkpoints already exist across this document's many 6-seed
   batches (e.g. the potential-shaping arms, §80).
2. **Ensemble the fine-tuned checkpoints instead**, combining this with §66-69's confirmed lever --
   the members there are far better (-1092 to -400 range) and also volatile (§69's seed 7 swung
   -1.24 -> -1335), which is precisely the condition under which voting helps.
3. **Vary N** -- is 6 needed, or do 3 members capture most of it? Directly changes the inference cost.
4. Test whether the ensemble's advantage survives on a *stable* member set, the condition that
   killed §79's version.

*(The pre-launch expectation recorded here -- that this was a "does combining help at all"
question and not a path to competitive performance -- held up exactly: see the Scope subsection
above. The prediction that a win here would be more deployable than §79's also held, and for the
reason given.)*

## 94. `--boot_heads`: bootstrapped multi-head Q-network with vote-based action selection --
    3-seed screen is POSITIVE on best-round, unanimous, and survives drop-1

**2026-09-08.** The first architecture idea built on a mechanism this project has *measured*
working rather than one that merely sounds plausible. §93 found a majority VOTE across six
independently-trained models escaped the confident lock-in every member was in (ensemble
episode-std 422 vs members' 24-204) and beat a weight-space AVERAGE of those same members by 6.19%.
`--boot_heads K` makes that structure internal to one network: K action-indexed Q-heads on the
shared trunk, each training as its own Double-DQN off its own target head, combined by majority
vote (§93's exact rule) at action-selection time. Cost is K small Linears on one trunk pass, so
~10% wall-clock measured, not K forward passes.

Implementation notes: deviates from Osband et al. 2016 by not storing persistent per-transition
bootstrap masks (diversity comes from independent init + per-head targets + a fresh Bernoulli mask
per update) and MEASURES head diversity rather than assuming it
(`DQNAgent.last_head_disagreement`, `diagnostics/boot_head_diversity.py`). `boot_heads` replaces
`head.4.*` with `boot_q.{k}.*`, which would have made `masked_head_weighted_average` silently fall
through to plain averaging (the §10/§24 bug class) -- `head_key_names` now returns a LIST and every
head gets the same per-action row treatment; a partial key match raises.

**3-seed screen (seeds 3/7/11, `environments_c1_4_6`, 5 rounds, matched baseline in the SAME batch,
identical protocol to §92's three architecture ideas):**

| measure | boot5 | base | \|diff\|/SE (pstdev) | sample std | paired | seeds favouring |
|---|---:|---:|---:|---:|---:|---|
| best-ever round | **-8468.18** | -9179.99 | **2.16** | 1.76 | 1.90 | **3/3** |
| final round | -9174.81 | -9456.64 | 0.44 | 0.36 | 0.47 | 1/3 |
| mean | -9614.79 | -9515.65 | 0.55 | 0.45 | 0.58 | 1/3 |

**Best-round clears this project's >=2 bar, all 3 seeds favour it, and it SURVIVES the drop-1 check
(2.13-2.43)** -- so it is not the one-outlier-seed pattern that killed CQL (2.35 -> 1.05), TC-FedAvg
and `n_attn_layers=2`. Caveats that stand: convention-sensitive (1.76 on sample std, below the bar),
and the effect is confined to the best round reached -- final and mean are flat-to-slightly-worse,
with only 1/3 seeds favouring it there. Reads as "the vote reaches better peaks but doesn't hold
them", the same "reachable but not retained" signature as §51/§52. **Verdict: the most promising
architecture screen in this document since the item-2X series, and the only one of the four
architecture ideas tried across 2026-09-07/08 not to come back null or negative -- but 3 seeds is a
SCREEN. Not confirmed. 6-seed escalation is warranted; nothing should be claimed until it runs.**

## 95. TWO METHODOLOGICAL FINDINGS FOUND WHILE TESTING THE ACTION-SEMANTICS HYPOTHESIS -- read
    before citing any 7-city or `environments_wide` "cross-topology holdout" result

**2026-09-08.** Prompted by the user restating the actual goal (match `max_pressure` **zero-shot on
an unseen topology**), the observation contract was examined for whether it carries any action
semantics at all. `diagnostics/action_semantics.py` (new; parses net.xml directly, rebuilding
sumo_rl's green-phase list exactly so index k is the k the agent acts on) produced two findings
that are independent of the original hypothesis and more important than it.

### 95a. The 7-city roster's "holdout" shares its ROAD NETWORK with training city_7

`environments/city_7` and `environments/city_5_holdout` point at **the identical net file**
(`sumo_rl/nets/RESCO/grid4x4/grid4x4.net.xml`), differing only in route file (`grid4x4_dense.rou.xml`
vs `grid4x4_1.rou.xml`). So on the 7-city roster the "held-out city" is the **same topology** the
model trained on, under different traffic demand -- a *demand* holdout, not a *topology* holdout.
Same for `environments_wide` (§71) and `environments_phase0`, both of which include `city_7`.

**`is_true_holdout=True` does NOT catch this.** That flag verifies the evaluator resolved to
`city_5_holdout` rather than silently falling back to a training city (the §25 trap); it says
nothing about whether the holdout's topology appears in training under another name. Two different
failure modes, one guard.

**What this affects:** every 7-city result framed as cross-topology generalization (Phase 1's
roster-size sweep §20/§23, §24-29, §45, §50) and §71's wide-roster test. **What it does NOT
affect:** everything on the reduced rosters, which contain no `city_7` -- `environments_c1_4_6` and
`environments_c1_4` with `--pad_to_true_holdout` are genuinely unseen-topology. That covers §60
onward, §92, §94 and today's pilot, i.e. essentially all recent work.

**§71 gets MORE interesting, not less.** It compared a 14-city wide roster (which *includes*
`city_7`, so the holdout topology WAS in training) against the 3-city narrow roster (which does
not, so genuinely zero-shot) -- and found a clean null, narrow nominally ahead (|diff|/SE 0.60).
**An arm that had trained on the holdout's own topology failed to beat one that had never seen it.**
That is a considerably stronger statement of "this pipeline does not transfer" than §71 claimed,
and it converges with §70's random-init result from a different direction. Both now say the same
thing: what the model learns is not being carried across, even when the target topology is in the
training set.

### 95b. On genuinely-unseen-topology rosters, 37.5% of the holdout's action space is scored by
    NEVER-TRAINED Q-head rows

Green-phase counts: arterial4x4 5, 3x3Grid2lanes 4, 4x4 2, cologne3 3-4, ingolstadt7 2-3,
**grid4x4 (the holdout) 8 at every one of its 16 signals**. On `environments_c1_4_6` the training
maximum is 5 (`city_1`), so `--pad_to_true_holdout` widens `action_dim` 5 -> 8 (this is logged) and
**rows 5, 6 and 7 of the Q-head receive gradient from no training city, ever.**
`masked_head_weighted_average` then explicitly leaves rows no client touched unchanged, so they
persist at initialization for the whole run.

Confirmed directly in a pilot baseline checkpoint (`global_round_005.pth`):

| rows | mean\|w\| | \|w\| range |
|---|---:|---|
| 0-4 (trained) | 0.06017 | 0.785 - 0.869 |
| 5-7 (holdout-only) | 0.04416 | 0.557 - 0.598 |

The untrained rows sit visibly at initialization scale. **At evaluation the policy takes an argmax
over 8 values, 3 of which are produced by random weights** -- and grid4x4 offers all 8 phases at
every intersection. This is a concrete, quantified, previously-unrecorded contributor to the
zero-shot gap that is not a learning-dynamics problem at all.

### 95c. The original hypothesis (action indices carry no transferable meaning) -- supported

Characterising each green phase by which movement directions it turns green: **4 of 8 action
indices have more than one dominant meaning across the intersections that define them.** Index 0 is
`right` on arterial4x4/grid4x4 but `straight` on cologne3/ingolstadt7; index 1 is `left` on
arterial4x4/grid4x4 (16 signals each) but `straight`/`right`/`turn` on ingolstadt7/cologne3; index
3 is `right` on arterial4x4/grid4x4 and `left` on cologne3. Nothing in `own_obs` disambiguates
this: `TopKEncoder` emits congestion-sorted lane features plus 5 global scalars, and `action_mask`
marks which indices are VALID while never saying what any of them DOES.

This predicts the project's pattern of negative results: why more training cities did not help
(§71 -- more conflicting index assignments, not more transferable structure); why every
capacity/architecture change was null (no capacity recovers information absent from the input); why
in-distribution training works fine (§59 -- consistent semantics within a city); and most sharply
**why a random init beat a federated-pretrained one after identical fine-tuning (§70) -- pretrained
weights carry confidently WRONG index associations that fine-tuning must first unlearn, which is
worse than starting blank.** It is also exactly why `max_pressure` transfers perfectly: it scores
each phase from the lanes that phase serves and never uses an action index.

**Implied architecture, not yet built:** replace the fixed-index Q-head with a per-phase scorer --
`Q(s, a)` computed from features of the lanes phase `a` actually greens, weights shared across all
phases and all intersections, argmax over whatever phases exist. Topology-agnostic by construction,
and it dissolves 95b as a side effect (no per-action rows to leave untrained). Feasible with data
already reachable: `TrafficSignal.green_phases[k].state` plus `getControlledLinks` gives the
phase -> lanes mapping. Cost: changes the observation contract and the head, so it breaks checkpoint
compatibility and needs the masked-head aggregation story rethought.

## 96. `--phase_relational` BEATS `max_pressure` ZERO-SHOT ON THE UNSEEN HOLDOUT -- the first result
    in this document to reach the project's actual goal. 3 seeds, unanimous. NOT yet confirmed.

**2026-09-08.** Built directly from §95's diagnosis rather than from the literature. Replaces the
action-INDEXED Q-head with a per-phase scorer: `Q(s,a) = g([h_s, phi_a])`, one shared function
applied to every candidate phase, where `phi_a` describes what phase `a` does (its own pressure,
queue, wait, occupancy, lane count, whether it is current, movement composition). Implementation:
`environments/federated_env.py::PhaseFeatureExtractor` (+`phase_feats` in the observation),
`agents/networks.py::forward_phase`, `--phase_relational`.

### Result: 3 seeds (3/7/11), `environments_c1_4_6`, 5 rounds, matched baseline in the same batch

| seed | per-round holdout reward | final wait | trips completed |
|---|---|---:|---:|
| 3 | -0.188, -0.092, -0.092, -0.114, **-0.092** | 0.11s | 1456.6 |
| 7 | -0.194, -0.166, -0.100, -0.110, **-0.126** | 0.28s | 1457.8 |
| 11 | -0.174, -0.160, -0.120, -0.096, **-0.114** | 0.33s | 1456.8 |

**Rule-based controllers, measured TODAY on the same holdout with the same evaluator (not quoted
from the record):**

| controller | reward | waiting | trips completed |
|---|---:|---:|---:|
| `fixed_time` | -2.7300 | 6.97s | 1439.0 |
| `max_pressure` | -0.3400 | 2.91s | 1462.0 |
| DQN, indexed head (this batch) | -9141 to -9719 | ~1800s | 265-310 |
| **DQN, phase-relational** | **-0.096 (best-round mean)** | **0.11-0.33s** | **~1457** |

**All three seeds beat `max_pressure` on reward (~3.5x) and waiting time (~10x) at matched
throughput (1457 vs 1462, -0.3%), zero-shot on a topology in no training city.** vs. the indexed
head: |diff|/SE = **100.5** (best), **68.6** (final), **132.6** (mean), 3/3 seeds, drop-1 68-398.

**Final round ~= best round on every seed** -- the policy is STABLE, which no other result in this
document is (contrast §51/§52's "reachable but not retained", §69's -1.24 -> -1335 relapse).

### Why this happened, and the part that is NOT a fair win

§95b predicted it. On `c1_4_6` the training maximum is 5 phases and the holdout needs 8, so Q-head
rows 5-7 never receive gradient; the indexed policy argmaxes over 8 values with 3 produced by random
weights, picks garbage ~37% of the time, and gridlocks (1800s waiting, ~80% of trips unfinished).
The phase-relational head has no per-action rows, so that failure mode cannot occur.

**Stated plainly: a large part of this margin is repairing a defect, not out-designing a strong
baseline.** The indexed head this document has compared against for months was crippled on exactly
this roster. The defensible claim is "phase-relational beats `max_pressure` zero-shot", NOT
"phase-relational beats a well-tuned DQN".

### Degenerate explanations checked and ruled out

- **Throughput suppression** (block traffic -> no waiting -> good reward): ruled out, it completes
  ~5x more trips than the indexed head and matches `max_pressure` to 0.3%.
- **Fixed cycling** (~uniform action use): ruled out, the distribution is selective (~300 each on
  the two through-phases, turns served in small shares, all 8 used).
- **Confident lock-in**: Q-gap 0.02, no byte-identical episodes.
- **Protocol mismatch**: the rule-based numbers above were produced by the same evaluator, same
  roster, same day -- not carried over from another section.
- **Holdout leakage**: `is_true_holdout=True` on all three seeds, and `c1_4_6` contains no `city_7`
  (§95a), so grid4x4's topology is genuinely unseen.

### Status and what must happen before this is a claim

**SCREEN, 3 seeds. Not confirmed.** The effect is categorical rather than the 5% deltas that
evaporated at 6 seeds (CQL 2.35->1.05, TC-FedAvg, n_attn_layers), and it is unanimous with a
drop-1 floor of 68 -- but this document's own rule is 5-6 seeds, and it applies to results we like.

**The control that separates the two explanations, not yet run:** evaluate on a holdout whose phase
count is <= the training maximum, so the indexed baseline has NO untrained rows. If phase-relational
still wins there, the relational head genuinely transfers; if the arms converge, this result is
"the dead-rows defect was most of the cross-topology gap" -- which would itself be a major and
publishable correction to five months of this document.

## 97. The congestion caveat on §96 is CLOSED: phase-relational still beats `max_pressure` at 3x
    demand, and widens its margin on waiting time

**2026-09-08.** §96's holdout was not saturated -- `max_pressure` and phase-relational both cleared
~99% of 1473 vehicles, so the reported margin was ~2.7s of waiting on a network with spare
capacity. Signal control matters under congestion, so the result had to be retested there.

**Two mis-specified attempts first, both caught by rule-based probes before any training compute
was spent. Recorded because the failure mode is instructive:**
- `grid4x4_dense.rou.xml` was assumed heavy from its name. It is a `randomTrips` file, 60 flows at
  `period=60` over `begin=0 end=1200` -> 1200 vehicles in the first third of an episode, i.e.
  LIGHTER than the 1473-vehicle baseline. Both rule-based controllers scored exactly 0.00s waiting:
  a ceiling effect where nothing can be distinguished.
- `3x3grid routes14000` (7000 veh / 9 signals) is 8.5x the baseline's per-signal load;
  `max_pressure` itself gridlocked at -11273 / 2334s. A floor effect.

**Lesson, now encoded in `diagnostics/scale_demand.py`: calibrate scenario difficulty by the
BASELINE CONTROLLER'S OWN waiting time, not by vehicles-per-signal.** Per-signal count does not
normalise congestion across networks of different capacity -- it sent this experiment from gridlock
to free-flow in one step.

**Scenario actually used:** `grid4x4_x3.rou.xml`, built by scaling `grid4x4_1` 3x with
headway-spread duplication, so topology, trip pattern and burst structure are preserved
(peak 300s density 0.99 -> 2.96 veh/s, i.e. genuinely 3x denser rather than smoothed).

| controller | reward | waiting | trips / 4419 |
|---|---:|---:|---:|
| indexed head (3 seeds) | **-18700.44** | gridlock | -- |
| `fixed_time` | -170.51 | 8.20s | 4113 (93%) |
| `max_pressure` | -0.640 | 0.76s | 4370 (99%) |
| **phase-relational (3 seeds)** | **-0.295** | **0.17s** | **4364 (99%)** |

**3/3 seeds beat `max_pressure`** (-0.280, -0.270, -0.336, all above -0.640): 2.2x on reward, 4.5x
on waiting, at matched throughput. vs. the indexed head: |diff|/SE = 48.97 / 102.54 / 61.31
(best/final/mean), 3/3 seeds, drop-1 floor 32.9.

**The scenario is doing real work**, which is what makes this informative rather than a repeat of
§96: `fixed_time` degrades 62x (-2.73 -> -170.51) and loses 7% of its trips, and `max_pressure`
itself doubles its waiting. Neither is coasting. The indexed head meanwhile deepens from -9297 to
-18700, as expected when a gridlocked controller meets 3x the traffic.

**Status: 3-seed SCREEN, not confirmed.** Worth escalating to 6 given this is now a headline
experiment. **Closes the second of §96's three caveats** (the first, holdout leakage, was closed by
verification at the time). The third -- whether this is a transferable representation or a repaired
defect -- is what the dead-rows control tests.

### §97 UPDATE, 2026-09-09: CONFIRMED at 6 seeds, and it got STRONGER, not weaker

The escalation this section called for was run (seeds 17/21/25 added to 3/7/11, same
`environments_dense` roster, same 5-round protocol, matched arms in
`results/congestion_batch.log` + `results/congestion_ext_batch.log`).

| measure | 3-seed \|diff\|/SE | **6-seed \|diff\|/SE** | drop-1 floor (6) |
|---|---:|---:|---:|
| best-ever round | 48.97 | **46.31** | 38.62 |
| final round | 102.54 | **50.59** | 42.27 |
| mean | 61.31 | **64.80** | 54.38 |

Phase-relational **-0.32** vs. indexed **-17952.96** (best-round means). **6/6 seeds favour
phase-relational on all three measures**; per-seed best-round -0.27, -0.28, -0.28, -0.32, -0.34,
-0.40 — every one ahead of `max_pressure`'s -0.640. `is_true_holdout=TRUE` on all 12 runs, and the
argparse diff between arms is a single entry (`phase_relational: False -> True`), so the comparison
is unconfounded.

**Verdict: CONFIRMED, 6 seeds.** Unlike CQL (2.35 -> 1.05), TC-FedAvg and `n_attn_layers` — all of
which looked clean at 3 seeds and evaporated at 6 — this one held. The `final` statistic halved
(102.54 -> 50.59) simply because three more seeds widened the indexed arm's spread; the *effect
size* did not move, and the two measures that matter most for this document's convention both rose.

## 98. THE DEAD-ROWS CONTROL RESOLVES TO BRANCH A: the indexed head fails just as badly WITHOUT
    untrained rows, so the defect was not the cause -- the action representation is

**2026-09-08.** §96's margin conflated two explanations: a representation that transfers, and the
repair of §95b's untrained-row defect. They separate on a holdout whose phase count does not exceed
the training maximum, where the indexed head has no untrained rows at all.

**Design.** Same three training cities (city_1 5 phases, city_4 4, city_6 3, max = 5); holdout
3x3Grid2lanes, 9 signals, **4 phases**. Every action the holdout can take maps to a row that all
three training cities exercised. Demand calibrated to 3500 vehicles by the §97 method (baseline
controller's own waiting time), so the scenario sits off both ceiling and floor.

| controller | reward | waiting | trips / 3500 |
|---|---:|---:|---:|
| indexed head (3 seeds) | **-9107.61** | 1663.74s | 760 (22%) |
| `fixed_time` | -8157.96 | 1330.44s | 1662 (47%) |
| `max_pressure` | -2.225 | 1.20s | 3398 (97%) |
| **phase-relational (3 seeds)** | **-1.382** | **0.51s** | **3403 (97%)** |

**The indexed head still gridlocks: -9107.61, statistically indistinguishable from the -9296.84 it
scored WITH dead rows on grid4x4.** Removing the untrained-row defect changed essentially nothing.
It loses even to `fixed_time`. Phase-relational: 3/3 seeds (-1.43, -1.46, -1.26) beat
`max_pressure`, 2.4x lower waiting, matched throughput. |diff|/SE = 20.88 / 43.25 / 60.08
(best/final/mean), 3/3 seeds, drop-1 floor 13.95.

**Interpretation, and it is the central result of this investigation.** Rows 0-3 are the only ones
the holdout can use, and all three training cities exercise them, so they are fully trained. The
indexed head therefore fails with a completely trained readout. That eliminates §95b as the cause
and isolates §95c: **row k is trained on contradictory targets across cities** (index 1 is a
protected left on arterial4x4/grid4x4 and a through movement on ingolstadt7/cologne3), so a
well-trained row still encodes no transferable meaning.

**Consequences for how this project's history should be read:** the ~20 interventions of §73-§95
were all evaluated on a readout that cannot express a transferable policy regardless of how it is
optimised. Their nulls are floor effects, not evidence that algorithm/capacity/aggregation/
curriculum do not matter. Re-running that corpus on the phase-relational head is now open, and
PCFT's confirmed-but-modest §87 result is the first candidate.

**Three holdouts now tested, three topologies, three demand levels, phase-relational beating
`max_pressure` on every one:** grid4x4 8-phase light (§96, 6 seeds), grid4x4 8-phase 3x demand
(§97, 3 seeds), 3x3Grid2lanes 4-phase (§98, 3 seeds). ~~**Still 3 seeds on §97/§98 -- both are
screens and should be escalated to 6.**~~ **DONE 2026-09-09: both escalated and both CONFIRMED at
6 seeds -- see the §97 and §98 UPDATE blocks above. All three holdouts are now 6-seed confirmed.**

### §98 UPDATE, 2026-09-09: CONFIRMED at 6 seeds -- the central result survives escalation

Seeds 17/21/25 added to 3/7/11 on `environments_ctrl_norows`, same 5-round protocol, matched arms
(`results/deadrows_control_batch.log` + `results/control_ext_batch.log`).

| measure | 3-seed \|diff\|/SE | **6-seed \|diff\|/SE** | drop-1 floor (6) |
|---|---:|---:|---:|
| best-ever round | 20.88 | **25.79** | 21.47 |
| final round | 43.25 | **24.29** | 20.25 |
| mean | 60.08 | **96.67** | 81.85 |

Phase-relational **-1.41** vs. indexed **-9028.88** (best-round means), 6/6 seeds on every measure.
Per-seed best-round: -1.26, -1.30, -1.39, -1.43, -1.46, -1.61 — all six ahead of `max_pressure`'s
-2.225. **The indexed arm's six-seed best-round mean, -9028.88, is still statistically
indistinguishable from the -9296.84 it scored WITH dead rows on grid4x4** — which is the whole
point of this control, now at 6-seed rigor rather than 3.

**Verdict: CONFIRMED, 6 seeds.** Branch A stands: the untrained-row defect was not the cause, the
action representation is. The consequence stated above for §73-§95 — that ~20 interventions were
evaluated on a readout that cannot express a transferable policy — now rests on a confirmed result
rather than a screen.

## 99. THIS PROJECT HAS NEVER RUN RESCO'S SCENARIO CONFIGURATION -- three mismatches found, all
    fixed, and §59's published-number comparison is retracted

**2026-09-08.** Building a literature comparison required checking, for the first time, whether
this project's `cologne3`/`ingolstadt7` configs match the RESCO setup whose numbers §58/§59 quoted.
They do not, in three separate ways. All three were found by reading RESCO's own
`.sumocfg` files (already vendored in `sumo_rl/nets/RESCO/`) and their repo's `config/config.yaml`
(github.com/Pi-Star-Lab/RESCO).

| | RESCO | this project (before today) |
|---|---|---|
| cologne3 route | `cologne3.rou.xml` | `cologne3.rou_shifted.xml` |
| cologne3 window | 25200-28800 (07:00-08:00) | 23500-27100 (06:31-07:31) |
| ingolstadt7 route | `ingolstadt7.rou.xml` | `ingolstadt7.rou_shifted.xml` |
| ingolstadt7 window | 57600-61200 (16:00-17:00) | from 0.0 |
| **yellow_length** | **3** | **2** (sumo_rl's default; no config overrode it) |
| step_length | 5 | 5 (`delta_time`) -- matches |

**The demand mismatch.** `cologne3.rou.xml`'s 4494 vehicles depart over 23512-28798 (1.47h).
RESCO evaluates the LAST hour of that span; this project was evaluating the FIRST. Different
traffic period, not a compression. `ingolstadt7` demand spans exactly RESCO's window, so that
scenario was purely a route-file/window difference.

**The signal-timing mismatch, and it is the one that matters.** With a 5s action interval, a 2s
yellow leaves **3s of green per step**; RESCO's 3s yellow leaves **2s**. This project has therefore
always run with **50% more usable green per phase change than the benchmark it was compared to**,
for every controller, in every experiment in this document.

**Confirmed by measurement.** `max_pressure` on RESCO's exact cologne3 scenario:

| yellow_time | Avg. Delay | Avg. Trip Time |
|---|---:|---:|
| 2 (this project's default) | 19.3 | 57.1 |
| **3 (RESCO's value)** | **22.4** | **60.1** |
| *RESCO IPPO* | *22.13* | *57.45* |
| *RESCO IDQN* | *23.99* | *59.0* |

At yellow=2, `max_pressure` beat all four of RESCO's RL methods -- which contradicts RESCO's own
finding that MPLight beats `max_pressure` by 11-19%, and was the signal that something was wrong.
At yellow=3 it lands between IPPO and IDQN, exactly where a competent rule-based controller
belongs. Ingolstadt moves the same way (delay 23.6 -> 26.6 against IDQN's 31.19).

### What this retracts, and what it does not

**RETRACTED: §59's "~4.4x behind RESCO's published IDQN" claim.** It compared this project's
shifted, more-congested 06:31-07:31 window at yellow=2 against RESCO's 07:00-08:00 window at
yellow=3. The two numbers were never comparable and the conclusion drawn from them -- that adequate
budget nearly closes the in-distribution gap, quantified against IDQN -- is not supported by that
evidence. The budget effect itself (§60/§61, measured internally at fixed configuration) is
unaffected.

**NOT AFFECTED: every relative result in this document.** §96/§97/§98, the §73-§95 corpus, and all
aggregation/architecture comparisons hold both arms at the same configuration, so the mismatch
cancels. Only ABSOLUTE numbers quoted against external work are invalidated.

**Also unaffected: the choice of yellow=2 is not a bug.** It is sumo_rl's documented default. The
error was quoting external numbers without checking that the benchmark used the same value.

### Actions taken

- `environments_resco/` -- RESCO-exact configs (their route files, windows, yellow=3) for
  cologne3 and ingolstadt7, validated by `max_pressure` landing in their reported range.
- `environments_y3/` -- the standard 3-city training roster plus holdout at yellow=3, so future
  results are comparable to published work by construction. Retraining launched (phase-relational
  and indexed, 3 seeds each) to establish whether §96's holdout result survives matched timing.
- `diagnostics/eval_paper_metrics.py --city` -- in-distribution evaluation in the literature's
  metrics.

**Metric caveat carried forward: only Avg. Delay and Avg. Trip Time reconcile with RESCO.** This
project's `wait` reads 1.49s on cologne3 against IDQN's 8.5 but 293.6s on ingolstadt7 against 8.71
-- inconsistent in both directions, so `system_mean_waiting_time` is not RESCO's "Avg. Wait".
Queue runs ~3x high, suggesting a different normaliser. Do not put wait or queue in a table
alongside RESCO's.

### §99 UPDATE, 2026-09-09: the `environments_y3` retrain is in -- CONFIRMED at 6 seeds

The retraining this section launched (phase-relational vs. indexed at `yellow_time=3`, the standard
3-city roster) was extended from 3 seeds to 6 (3/7/11/17/21/25;
`results/y3_retrain_batch.log` + `results/y3_ext_batch.log`).

| measure | **6-seed \|diff\|/SE** | drop-1 floor |
|---|---:|---:|
| best-ever round | **47.23** | 39.37 |
| final round | **39.34** | 32.77 |
| mean | **57.49** | 48.47 |

Phase-relational **-0.16** vs. indexed **-9411.88** (best-round means), **6/6 seeds** on every
measure. Per-seed best-round: -0.12, -0.12, -0.14, -0.18, -0.19, -0.21 — a tighter spread than at
`yellow_time=2`, not a looser one. `is_true_holdout=TRUE` on all 12 runs; single-entry config diff.

**Verdict: CONFIRMED, 6 seeds. §96's holdout result was not an artifact of a permissive signal
timing.** Halving the usable green per phase change (3s -> 2s at a 5s action interval) does not
touch the phase-relational advantage. This matters more than a routine escalation: §99 established
that this project had *always* run with 50% more green than the benchmark it quoted, so every
result in this document carried an open question about whether it depended on that slack. For the
headline result, it does not.

## 100. The RESCO-exact FULL roster (`environments_rescofull`): phase-relational CONFIRMED at
    6 seeds on the one configuration this project had never actually run

**2026-09-09.** §99's `environments_y3` fixed only *one* of the three mismatches it found — it set
`yellow_time=3` on the standard roster but left `city_4`/`city_6` on their shifted route files and
wrong time windows. `environments_rescofull` fixes all three, for all three training cities at once,
and this is the 6-seed phase-relational vs. indexed comparison on it.

**Why this roster is separate from `environments_y3`.** §99's table lists three independent
mismatches: route file, evaluation window, and yellow length. `environments_y3` addressed the third.
Until the first two were also fixed, the Cologne/Ingolstadt *training* data was still a different
traffic period from the one RESCO publishes numbers for — so no in-distribution comparison against
published work was possible, regardless of signal timing. That, not the holdout result, was the
motivation for building this roster.

**Implementation** (`environments_rescofull/`, added in commit `a5ff771`, four `config.yaml` files,
no code changes):

| city | net | route | window | yellow |
|---|---|---|---|---|
| `city_1` | arterial4x4 | `arterial4x4_1.rou.xml` | 0-3600 | 3 |
| `city_4` | cologne3 | `cologne3.rou.xml` (RESCO's, not `_shifted`) | 25200-28800 (07:00-08:00) | 3 |
| `city_6` | ingolstadt7 | `ingolstadt7.rou.xml` (RESCO's, not `_shifted`) | 57600-61200 (16:00-17:00) | 3 |
| `city_5_holdout` | grid4x4 | `grid4x4_1.rou.xml` | 0-3600 | 3 |

arterial4x4 and grid4x4 were already RESCO-exact (verified in §99 against RESCO's repo
`config/config.yaml`, not merely against the vendored `.sumocfg`); only cologne3 and ingolstadt7
changed. No new code paths — this reuses the ordinary `--parallel` pipeline, so the result is
directly comparable to every other roster in this document.

**Verification before compute.** Smoke-tested clean (`results/rescofull_smoke.log`).
`--pad_to_true_holdout` widened `action_dim` 5 -> 8 as expected, and all 12 runs report
`is_true_holdout=TRUE` against the real `city_5_holdout` — **not** a §25-style silent fallback onto
a training city. All 12 runs exited 0.

**Result.** 6 seeds per arm (3/7/11/17/21/25), 5 rounds, `--local_episodes 2`, `lr 3e-4`, matched
arms in the same batch (`results/rescofull_batch.log`):

| seed | phase-relational (best) | indexed (best) |
|---:|---:|---:|
| 3 | -0.16 | -8054.75 |
| 7 | -0.10 | -9463.98 |
| 11 | -0.12 | -9075.07 |
| 17 | -0.10 | -9516.78 |
| 21 | -0.12 | -7899.06 |
| 25 | -0.16 | -7144.68 |

| measure | phase-relational | indexed | \|diff\|/SE (unpaired, pstdev) | sample-std | drop-1 range | seeds favouring |
|---|---:|---:|---:|---:|---:|---:|
| best-ever round | **-0.13** | -8525.72 | **23.63** | 21.57 | 20.24 .. 28.42 | 6/6 |
| final round | **-0.16** | -8965.09 | **30.93** | 28.24 | 25.99 .. 35.62 | 6/6 |
| mean | **-0.18** | -9251.26 | **53.82** | 49.13 | 48.31 .. 52.73 | 6/6 |

Config diff between arms is a single entry (`phase_relational: False -> True`); `--rounds` matches,
so there is no `compute_eps_decay` confound (the §69 trap).

**Verdict: CONFIRMED, 6 seeds.** Not convention-sensitive (clears the bar by an order of magnitude
on both the pstdev and sample-std estimators), not carried by one seed (drop-1 floor 20.24), no
direction split.

**This is the fourth 6-seed confirmation of the phase-relational head, on the fourth distinct
configuration:** grid4x4 8-phase light demand (§96), grid4x4 at 3x demand (§97), 3x3Grid2lanes
4-phase with no untrained rows (§98), RESCO-exact timing on the standard roster (§99), and now the
fully RESCO-exact roster here. The indexed head gridlocks in every one; phase-relational does not.

**Caveats not retracted by the confirmation:**
- **Budget.** 5 rounds, matching §96-§99's protocol. The effect is categorical (four orders of
  magnitude) rather than the few-percent deltas that budget usually decides, so this is not a
  plausible explanation for the *direction* — but nothing here establishes that phase-relational is
  near its own ceiling, and the round-to-round volatility documented throughout §32-§53 has not been
  re-measured on this roster.
- **The reward numbers above are this project's internal `diff-waiting-time` unit and are NOT
  comparable to any published figure** (§99's metric caveat). A confirmed holdout win is an internal
  relative result. The external comparison requires the literature metrics.
- **The in-distribution literature-metric evaluation is in §100b below, and it does NOT reproduce
  the holdout margin.** Read it before quoting this section as evidence of absolute quality.
- **Checkpoint choice.** The relaunched evaluation uses `global_round_005.pth` (the final round),
  not `global_fed.pth` — these are different files, and picking the latter would have been a
  hindsight selection of the kind §69/§70 warn about.

**What this closes:** every one of §99's three mismatches is now fixed in a roster that has actually
been trained on, and the headline result survives all of them. **What it opens:** the in-distribution
Cologne/Ingolstadt comparison against RESCO's published Avg. Delay / Avg. Trip Time — the first
like-for-like external comparison this project will have, and the replacement for the §59 claim §99
retracted.

### 100b. IN-DISTRIBUTION on RESCO's own Cologne and Ingolstadt: phase-relational does NOT beat
    `max_pressure` — competitive on one scenario, clearly behind on the other

**2026-09-09.** The evaluation this roster was built for. All 12 final-round checkpoints from §100
plus `max_pressure`/`fixed_time`, 5 episodes each, on `city_4` (cologne3, 07:00-08:00) and `city_6`
(ingolstadt7, 16:00-17:00), via `diagnostics/eval_paper_metrics.py --city`. Logs: `results/rf2_*.log`.
The first attempt was killed by a host restart at ~04:13; this is the 07:03 relaunch, which
completed all six arms at 10:22.

**Only Avg. Delay and Avg. Trip Time are reported.** Per §99's metric caveat, this project's `wait`
and `queue` do not reconcile with RESCO's definitions in either direction, and reward is an internal
unit. **`arrived` is reported alongside every row and is not optional — see the confound below.**

#### Cologne (cologne3, RESCO-exact window)

| controller | Avg. Delay | Avg. Trip Time | arrived |
|---|---:|---:|---:|
| `fixed_time` | 34.6 | 72.4 | 2810 |
| indexed head (6 ckpts) | 54.3 | 91.5 | 2196 |
| `max_pressure` | **22.4** | 60.1 | 2817 |
| phase-relational (6 ckpts, raw mean) | *21.2* | *58.6* | *2548* |
| **phase-relational (3 ckpts at >=97% throughput)** | **21.6** | **59.3** | **2794** |
| *RESCO IPPO (published)* | *22.13* | *57.45* | *--* |
| *RESCO IDQN (published)* | *23.99* | *59.0* | *--* |

#### Ingolstadt (ingolstadt7, RESCO-exact window)

| controller | Avg. Delay | Avg. Trip Time | arrived |
|---|---:|---:|---:|
| `fixed_time` | 92.2 | 136.2 | 2833 |
| indexed head (6 ckpts) | 69.0 | 112.4 | 2497 |
| **phase-relational (6 ckpts)** | **35.6** | **79.5** | **2891** |
| `max_pressure` | **26.6** | **71.5** | 2681 |
| *RESCO IDQN (published)* | *31.19* | *--* | *--* |

#### THE CONFOUND, and why the raw Cologne mean is struck through

**`eval_paper_metrics.py` computes trip time and delay over ARRIVED vehicles only.** A controller
that strands vehicles therefore reports *better* delay, because the vehicles that would have dragged
the mean up never finish. On Cologne the phase-relational arm's per-seed throughput ranges from
**1749 to 2821** against `max_pressure`'s 2817, and the correlation runs exactly the wrong way:

| seed | arrived | Avg. Delay |
|---:|---:|---:|
| 3 | 1749 (62%) | 21.7 |
| 7 | 2489 (88%) | **19.7** (best-looking, second-worst throughput) |
| 11 | 2821 (100%) | 21.5 |
| 17 | 2740 (97%) | 20.7 |
| 21 | 2821 (100%) | **22.6** (worst-looking, full throughput) |
| 25 | 2669 (95%) | 21.2 |

**The raw 6-checkpoint mean of 21.2 is a survivorship artifact and must not be quoted.** Restricted
to the three seeds at >=97% throughput the number is 21.6 delay / 59.3 trip, against
`max_pressure`'s 22.4 / 60.1 — a tie, not a win. Restricted to the two seeds at full throughput it
is 22.05 / 59.85, an even flatter tie. **Ingolstadt has no such confound in phase-relational's
favour — all six of its checkpoints clear `max_pressure`'s own 2681 arrivals — and there
phase-relational loses outright: 35.6 vs 26.6 delay, 34% worse.**

#### Verdict

**The holdout result does NOT transfer into an in-distribution win over `max_pressure`.** Corrected
for throughput, phase-relational ties `max_pressure` on Cologne and is clearly behind it on
Ingolstadt. Against the two RESCO numbers this document has on record, Cologne's 21.6 sits in the
IPPO (22.13) / IDQN (23.99) range and Ingolstadt's 35.6 is ~14% worse than IDQN's 31.19. Following
the `/benchmark` rule, the defensible framing is **relative to the `max_pressure` reference measured
under identical conditions**, not "beats IDQN": only a partial RESCO table is recorded here, and
RESCO reports best-episode-averaged-over-5-seeds while these are 5-episode means over 6 independent
training seeds — different statistics.

**What this does NOT retract.** §96-§100's holdout results are **zero-shot on an unseen topology**,
a different and strictly harder claim than the in-distribution one measured here; nothing above
touches them. The indexed-vs-phase-relational comparison is also unaffected — both arms share the
scenario, so the confound cancels.

**Two genuinely new facts, both worth carrying:**
1. **The phase-relational head is also much better IN-DISTRIBUTION than the indexed head** — Cologne
   21.2 vs 54.3 delay, Ingolstadt 35.6 vs 69.0, and it strands far fewer vehicles (one indexed
   Cologne checkpoint arrived only 757 of ~2820, 27%). The action representation was not only
   blocking transfer; it was costing in-distribution performance too. This was not predicted by
   §95-§98, which framed the defect purely as a transfer problem.
2. **Phase-relational is unstable in-distribution on Cologne** — 2 of 6 seeds strand 12-38% of
   traffic. The confident-lock-in/volatility thread (§32-53) is alive on this head as well; the
   representation fix did not fix retention.

**Methodological rule now established: never report trip time or delay from
`eval_paper_metrics.py` without `arrived` beside it.** The metric is conditioned on completion, so a
gridlocking controller can look good on it. This is the same class of error as §97's ceiling/floor
effects and §25's silent holdout fallback — a measurement that returns a plausible number for the
wrong reason.

**Open:** whether phase-relational's in-distribution deficit on Ingolstadt closes with more than 5
rounds of training, and whether the Cologne stranding is a lock-in instance identifiable by the
existing std-based screen.

### Process note, recorded because it nearly cost a day of compute

Commit `a5ff771`'s message described the §97 and §99 6-seed confirmations in detail, but the commit
touched **only** the four `environments_rescofull/config.yaml` files — none of those numbers reached
`fidings/divergence_investigation.md`, where this document's own rules say results live. A cold
session reading the fidings log would have seen "3 seeds, escalate to 6" on §97/§98 and could
easily have re-run batches that had already finished. All four confirmations in this section
(§97, §98, §99, §100) were re-derived from the raw batch logs with `/seedcheck` rather than copied
from the commit message; §99's numbers reproduced it exactly (47.23 / 39.34 / 57.49), which is what
established the message was accurate and not the reverse. **A result is not recorded until it is in
this file.**

## 101. LITERATURE POSITIONING: what is actually novel here, what is not, and the one
    documented difference from the closest prior art

**2026-09-09.** First real prior-art review of this project, prompted by the question of whether
§96-§100 is publishable and against what. Seven papers checked, several fetched in full. **No
compute.** This section exists because the answer changes what the paper claims, and because
nothing in this document previously recorded where this work sits in its own literature.

### What is NOT novel

| component of this project | prior art | status |
|---|---|---|
| phase-invariant / action-as-input readout | **FRAP** (CIKM'19) — pairwise phase competition, invariant to flip/rotation; explicitly claims it "can learn from one environment and transfer to another with high accuracy without any additional training" | anticipated, 2019 |
| per-phase pressure as a feature | **MPLight** (AAAI'20); **G2P** (2025) derives it from queueing theory | anticipated |
| handling ANY number of phases | **AttendLight** (NeurIPS'20) — second attention model exists precisely for this | anticipated |
| zero-shot transfer to unseen road networks | **MuJAM** (2022, inductive graph RL, 3971 signals in Manhattan); **TransferLight** (Dec 2024) | anticipated |
| beating `max_pressure` zero-shot on Cologne/Ingolstadt-family scenarios | **TransferLight** — Cologne1 6.70+-5.72 vs MaxPressure 8.00+-5.22 | anticipated, on overlapping scenarios |
| federated RL for TSC across heterogeneous intersections | **HFRL** (Apr 2025), plus several others | anticipated |
| clustering clients for within-cluster FedAvg | **HFRL** — same idea as this project's `ClusteredFedAvgStrategy` | anticipated |
| curriculum over CLIENTS in federated learning | **Vahidian et al., ICCV 2023**, §4.2 "Client Curriculum": *"To the best of our knowledge, our paper is the first attempt to introduce the idea of curriculum on clients in an FL setting."* Scoring function + pacing function + ordering | anticipated — this is PCFT's skeleton |
| curriculum learning in RL for TSC | Zheng et al. 2022 "From Local to Global"; Springer 2023 multi-agent RL with curriculum transfer | anticipated |

**Consequence: §96-§100 must NOT be framed as "we propose a new action head."** That family is
occupied and has been since 2019. Nor as "federated" — and this project's own §49/§50/§64 found
federation makes no significant difference to its results at either budget, so that framing is
weak on this project's own evidence too.

### THE ONE DOCUMENTED DIFFERENCE — and it is a real one

**MPLight/FRAP cannot be applied to an unseen intersection without a human first authoring that
intersection's configuration.** From RESCO's own `docs/Environment Configuration.md`, verbatim:

> `phase_pairs`: "MPLight requires a defined set of traffic movements (in terms of traffic flow
> direction) which are **consistent across traffic signals**. ... The defined phase_pairs for an
> environment should include all possible movement directions for all traffic signals on the map."
>
> `pair_to_act_map`: "In shared parameter algorithms such as MPLight agents might be heterogeneous
> in terms of their action space. Therefore, actions which two signals have in common **must be
> remapped to correspond to the same action in each agent**."

These are hand-written per scenario AND per signal — `cologne3`'s `pair_to_act_map` is three
hand-authored dictionaries, one per intersection, mapping local action indices onto a global
movement table.

**This project's `PhaseFeatureExtractor` derives that mapping automatically** from
`traci.trafficlight.getControlledLinks()` plus turn-direction inference, at any intersection, with
no configuration. That is the defensible claim:

> Prior phase-invariant methods achieve topology transfer with hand-authored per-signal movement
> configuration. We derive it automatically from the simulator's topology and match the
> hand-configured method zero-shot.

**Second structural difference:** FRAP's `oshape` is fixed at construction and it enumerates all
ordered phase pairs (O(A^2)), so one FRAP model has a **fixed action count**. It is
phase-*symmetric*, not phase-count-agnostic. Measured across this project's rosters, RESCO's own
`phase_pairs` lengths differ per scenario: cologne3=9, ingolstadt7=11, grid4x4=8, arterial4x4=5 —
so a single shared FRAP cannot span them as RESCO configures them. RESCO trains MPLight per
scenario, never across.

### Measurement made while checking feasibility: FRAP has NO dead-pair problem on this holdout

Normalising RESCO's `phase_pairs` as unordered movement pairs, the union over this project's three
training cities (arterial4x4, cologne3, ingolstadt7) is **11 distinct pairs**, and **0 of the
8 pairs `grid4x4` uses are absent from it** — every holdout phase pair is exercised in training.

**This matters twice.** (1) A ported FRAP is a genuinely STRONG baseline here, not a strawman — its
readout is fully trained for the holdout, unlike the indexed head, which §95b measured at 37.5% of
the holdout's action space scored by never-trained rows. (2) It is independent quantitative support
for §98's mechanism claim: a readout indexed by MOVEMENT SEMANTICS gets full holdout coverage from
the same training data on which a POSITIONAL readout gets 62.5% coverage. Same cities, same data,
different indexing scheme, and the coverage gap falls straight out of the representation choice.

### PCFT (§87) novelty assessment

Every component is published (curriculum-over-clients in FL: ICCV'23; curriculum in TSC: Zheng 2022;
federated RL for TSC: HFRL 2025). Four searches found no publication of the **specific combination**
(client curriculum + growing federation pool + per-client focus fine-tune, in federated RL, targeting
zero-shot generalization to a client never in the federation). Genuine differences from ICCV'23: a
**structural** scoring function (intersection count, fixed a priori) rather than loss-based; client
**admission** with a dedicated solo adaptation phase rather than per-round client *selection*; RL
rather than supervised.

**Verdict: combination-level novelty at best, and it is not yet supported by this project's own
evidence** — §87's budget/mechanism confound (the curriculum embeds the already-confirmed fine-tune
mechanism at every step) is still unresolved, and given ICCV'23 already established that client
ordering works in FL, **the ablation isolating ordering is now the whole claim.** If PCFT is
pursued, it needs three arms, not two: plain FedAvg / PCFT in complexity order / PCFT with
reversed-or-shuffled order at identical budget and identical focus fine-tunes. B-vs-C isolates
ordering; A-vs-C isolates the fine-tune effect.

### Positioning decision recorded

Write the **mechanism + evaluation-artifacts** paper, not a performance paper:
1. §95b/§98's controlled isolation of the action representation as the binding constraint — the
   control no architecture paper in this list runs, because none of them had reason to.
2. The §73-§95 corpus reinterpreted: ~20 interventions measured on a readout that cannot express a
   transferable policy, so their nulls are floor effects, not evidence about those mechanisms.
3. Four evaluation artifacts, each of which produced a plausible wrong number: silent holdout
   fallback (§25), dead rows (§95b), the `yellow_time` mismatch (§99), the throughput/survivorship
   confound (§100b).

`--phase_relational` appears as constructive validation, not as the novelty claim. Realistic venue:
ITSC / IEEE T-ITS, or a benchmarks track; an ML workshop as a fast first outing. Do NOT pursue a
head-to-head performance claim against TransferLight — it trains with domain randomization over
randomly generated networks, a structurally stronger generalization signal than three real cities,
and §100b already shows this project ties `max_pressure` on Cologne and loses on Ingolstadt.

### Next experiment, feasibility CONFIRMED, not yet implemented

Port MPLight's actual network (`FRAP`, from RESCO's `agents/action_value/mplight.py`) into this
project's harness as a third readout arm, so all three arms share observations, seeds, holdout and
`/seedcheck`. Verified available: RESCO cloned, `phase_pairs` + `pair_to_act_map` + `lane_sets`
extracted for all four scenarios, `lane_sets` present for every real signal. Shared union table of
11 pairs with the existing `action_mask` machinery selecting per city. Framing: **MPLight given
oracle hand-authored configuration for the unseen holdout vs. this project's method given none.**

### 101b. A FOURTH RESCO MISMATCH, found while validating the FRAP config: our vendored
    `ingolstadt7` is MISSING A GREEN PHASE that RESCO's net has

**2026-09-09.** §99 found three scenario-configuration mismatches (route file, evaluation window,
`yellow_time`) and fixed them. It never checked the **net files themselves**. Validating RESCO's
hand-authored signal config against our nets forced that check, and it found two more differences.
`diagnostics/compare_nets.py` compares the things that actually affect an experiment (signalised
junction ids, their green-phase counts, lane/edge counts) rather than md5, which proves nothing
after a netconvert version bump.

| scenario | lanes/edges | signals | verdict |
|---|---|---|---|
| arterial4x4 | 360/320 both | 16 both | **identical** |
| grid4x4 (the holdout) | 1008/464 both | 16 both | **identical** |
| cologne3 | 257/205 both | 3 both | 1 junction **renamed** (`GS_` prefix) |
| ingolstadt7 | 505/226 both | 7 both | 4 junctions **renamed** (`gneJ*`), **and one green phase missing** |

**(1) Renaming — cosmetic, and resolved.** Five junctions across cologne3 and ingolstadt7 carry
different ids in our copies (a netedit re-save renames joined clusters). Topology is untouched:
identical lane and edge counts, identical signal counts, and every lane id RESCO's `lane_sets`
reference exists in our nets. `build_frap_config.py::remap_signal_ids` re-identifies them by the
set of lanes each signal controls; all five resolved unambiguously.

**(2) The missing green phase — NOT cosmetic.** At ingolstadt7's
`cluster_306484187_..._306484190`, RESCO's net has **7 phases / 4 green**; ours has **6 phases /
3 green**. The absent one is the 25s `rrrrrrGGGGrr`:

```
RESCO   15s rrrrrrrrGGGG [GREEN]   3s rrrrrrrrGGyy    25s rrrrrrGGGGrr [GREEN]  <-- absent here
         5s rrrrGGGGGGrr [GREEN]   3s rrrrGGyyyyrr    36s GGGGGGrrrrrr [GREEN]   3s yyyyyyrrrrrr
ours    15s rrrrrrrrGGGG [GREEN]   3s rrrrrrrrGGyy
         5s rrrrGGGGGGrr [GREEN]   3s rrrrGGyyyyrr    36s GGGGGGrrrrrr [GREEN]   3s yyyyyyrrrrrr
```

**One of ingolstadt7's seven intersections has one fewer control action available here than in
RESCO's benchmark.** Consequences:

- **Internal results are unaffected.** Every controller in this project runs on the same net, so
  the constraint is shared and all within-project comparisons (§96-§100 included) still hold.
- **External Ingolstadt comparisons are affected**, and this is a live issue rather than a
  hypothetical: §100b's in-distribution Ingolstadt result is exactly where phase-relational LOST to
  `max_pressure` (35.6 vs 26.6 delay) and where it sits ~14% behind RESCO's published IDQN (31.19).
  A missing phase at one of seven intersections is a plausible partial contributor and must be
  disclosed alongside that number. **It does not explain the result away** — six of seven
  intersections are unaffected — but §100b's Ingolstadt row should not be quoted against RESCO
  without this caveat.
- **It would have silently corrupted the FRAP arm.** RESCO's `pair_to_act_map` is written against
  *their* action indices; our net's indices shift after the missing phase, so aligning by index or
  truncating by count would have mis-mapped every later action at that signal.
  `align_actions_by_phase_state()` matches phases by their **state string** instead, which is exact.
  Caught before any compute, by `diagnostics/check_frap_config.py`.

**Not yet decided:** whether to re-vendor ingolstadt7 from RESCO's net. That would make the
external comparison clean but invalidates round-for-round continuity with every ingolstadt7 result
in this document. Recommend leaving it and disclosing, since the internal comparisons are the ones
this project's claims rest on.

**New tooling, both cheap and reusable:** `diagnostics/compare_nets.py` (semantic net diff vs. a
RESCO checkout), `diagnostics/build_frap_config.py` (extract RESCO's authored config, re-identify
signals by controlled lanes, align actions by phase state), `diagnostics/check_frap_config.py`
(validate ids, lane ids and action counts against our nets before spending compute).
`configs/resco_frap/phase_pairs.json` now validates clean on all four cities.

**Sources:** FRAP (CIKM'19) jhc.sjtu.edu.cn/~gjzheng/files/papers/cikm2019_frap/; AttendLight
arXiv:2010.05772; MPLight AAAI'20 / RESCO `agents/action_value/mplight.py`; MuJAM arXiv:2208.00659;
TransferLight arXiv:2412.09719; G2P arXiv:2503.20205; HFRL arXiv:2504.05553; Vahidian et al.
arXiv:2212.12712 (ICCV 2023).

## 102. PCFT x phase-relational: does the curriculum still add anything once the readout is
    fixed? -- design and launch, results pending

**2026-09-09, user request.** §87 confirmed PCFT at 6 seeds, but every one of those runs used the
**indexed** head -- the readout §98 later showed cannot express a transferable policy. §101's
reading of that is that the §73-§95 corpus consists of floor effects. **PCFT is the sharpest test
of that claim available**, because it is the one intervention in that corpus that DID clear the
bar. Two outcomes, both informative:

- **PCFT still helps on the phase-relational head** -> it is a real training-procedure effect,
  independent of the representation, and the floor-effect reading needs narrowing.
- **PCFT adds nothing once the readout is fixed** -> it was compensating for a broken
  representation, which is direct evidence FOR the floor-effect reading rather than an inference
  from it, and it retires PCFT as a contribution.

### Design: three arms, and why the third one is not optional

`environments_c1_4_6`, seeds 3/7/11, **all three arms `--phase_relational`**:

| arm | what it runs | isolates |
|---|---|---|
| `pcftC` | PCFT, complexity order (simplest first) -- PCFT as proposed in §87 | -- |
| `pcftR` | PCFT, **reverse** order (most complex first); identical budget, identical focus fine-tune phases, ONLY the order differs | `pcftC` vs `pcftR` = the CURRICULUM |
| `fedavg` | plain FedAvg, budget-matched: 8 rounds x 2 local episodes x 3 cities = 48 episodes vs PCFT's 10+5+12+5+18 = 50 | `fedavg` vs `pcftR` = the focus-fine-tune / extra-budget effect |

**§87's own stated confound was never resolved**: PCFT embeds §66-70's confirmed per-city
fine-tuning at every curriculum step, so its win may have been re-confirming that fine-tuning helps
rather than that ORDERING helps. §101 makes that decisive rather than tidy: curriculum-over-clients
in FL is already published (Vahidian et al., ICCV 2023, which explicitly claims to be the first),
so ordering is now the entire claim PCFT could make. A two-arm PCFT-vs-baseline result would be
uninterpretable. Hence `--city_order {complexity,reverse,shuffled}`, added to
`diagnostics/progressive_curriculum_fedavg.py` for this experiment.

**§87's budget confound is also fixed here**: its baseline was a standard 5-round run (30 episodes)
against PCFT's 50. The `fedavg` arm above is matched to 48.

### Headroom check before launching (the §97 ceiling/floor discipline)

Reward on this roster: phase-relational ~-0.16, `max_pressure` -0.34, floor 0.0. Per-seed spread in
§100 was ~+-0.03, so headroom-to-noise is roughly 5x -- tight but measurable, and NOT the saturated
ceiling §97's `grid4x4_dense` turned out to be. **Stated in advance: this arm is much closer to its
floor than any previous PCFT comparison, so a null here is weaker evidence than a null on the
indexed head would have been, and must not be over-read.**

### Verified before compute

Real SUMO smoke run of both orders at `--warmup_episodes 1 --focus_episodes 1 --fedavg_rounds 1`,
both exit clean. Ordering confirmed correct in both directions (complexity: city_4(3) -> city_6(7)
-> city_1(16); reverse: city_1 -> city_6 -> city_4). Phase-relational confirmed active: holdout
rewards land in the -0.07..-5.83 range even at 1-episode budgets, versus the thousands the indexed
head produces on this roster.

**Status: SCREEN, 3 seeds, launched 2026-09-09. Results pending.** Escalates to 6 seeds only if
`pcftC` vs `pcftR` shows something -- and per §101's tally (CQL 2.35->1.05, TC-FedAvg,
`n_attn_layers` twice), a clean 3-seed result here is a screen and nothing more.

### 102 RESULT (3-seed SCREEN): plain FedAvg beats BOTH PCFT arms on every seed, and the
    curriculum itself is a null

**2026-09-09.** All 9 runs exited 0. Holdout reward, `environments_c1_4_6`, all arms
`--phase_relational` (`max_pressure` on this holdout = -0.34):

| arm | seed 3 | seed 7 | seed 11 | mean (best) | mean (final) |
|---|---:|---:|---:|---:|---:|
| plain FedAvg (budget-matched) | -0.096 | -0.060 | -0.082 | **-0.079** | **-0.096** |
| PCFT, complexity order | -0.220 | -0.170 | **-4.600** | -1.663 | -2.180 |
| PCFT, reverse order | -0.370 | -0.170 | -0.200 | -0.247 | -0.437 |

| comparison | isolates | \|diff\|/SE best | \|diff\|/SE final | seeds favouring |
|---|---|---:|---:|---|
| complexity vs reverse | **the curriculum** | 1.18 | 1.12 | 1/3 complexity |
| complexity vs plain FedAvg | PCFT overall | 1.32 | 1.34 | **0/3** |
| reverse vs plain FedAvg | fine-tune + budget | 3.25 | 1.91 | **0/3** |

**Plain FedAvg beats both PCFT arms on every seed on both measures -- 6/6 head to head.** The
curriculum itself is a clean null (1.18/1.12, with reverse nominally AHEAD), which is the measure
that matters most after §101: curriculum-over-clients is already published, so ordering was the
entire claim PCFT could make.

**Why this matters beyond PCFT.** §87 confirmed PCFT at 6 seeds on the INDEXED head. On the
phase-relational head it reverses. That is what §102 was designed to test, and it is **direct
evidence for §101's floor-effect reading of §73-§95** rather than an inference from it: the one
intervention in that corpus that cleared the bar appears to have been compensating for a broken
representation, and stops helping once the representation is fixed.

**Caveats, and they are not small:**
- **3 seeds. SCREEN only.** This document's own tally of clean 3-seed results that died at 6: CQL
  (2.35 -> 1.05), TC-FedAvg, `n_attn_layers` twice.
- **One seed carries the complexity arm.** Seed 11's -4.600 against -0.220/-0.170; drop-1 range on
  complexity-vs-FedAvg is **1.48 .. 5.37**. Remove seed 11 and complexity roughly ties reverse.
  This is precisely the single-outlier signature that killed the leads above.
- **PCFT's per-phase mean is NOT comparable** to FedAvg's per-round mean -- it averages over
  curriculum phases including warm-up on a single city, which scores as low as -1994. Only `best`
  and `final` are like-for-like and only those are quoted.
- **Headroom is tight** (floor 0.0, `max_pressure` -0.34, arms at -0.08..-0.25), as pre-registered
  above. A null here is weaker evidence than a null on the indexed head would have been.

**Escalation launched 2026-09-09 to 6 seeds** (adding 17/21/25 to 3/7/11), all three arms.

### §102 FINAL RESULT, 6 seeds, 2026-09-13: CONFIRMED -- PCFT does not help once the readout is
### fixed, and the curriculum itself is a NULL

All 9 remaining runs exited 0. Holdout reward, `environments_c1_4_6`, all arms
`--phase_relational`:

| arm | s3 | s7 | s11 | s17 | s21 | s25 | **mean best** | **mean final** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| plain FedAvg | -0.096 | -0.060 | -0.082 | -0.112 | -0.076 | -0.104 | **-0.088** | **-0.110** |
| PCFT reverse | -0.370 | -0.170 | -0.200 | -0.152 | -0.098 | -0.240 | -0.205 | -0.418 |
| PCFT complexity | -0.220 | -0.170 | -4.600 | -6.630 | -0.352 | -1.460 | -2.239 | -2.894 |

| comparison | isolates | \|diff\|/SE best | sample | \|diff\|/SE final | sample | seeds | drop-1 (best) |
|---|---|---:|---:|---:|---:|---|---|
| FedAvg vs PCFT-reverse | fine-tune + budget | **3.27** | 2.99 | **3.34** | 3.05 | **6/6** | 2.69 .. 3.80 |
| FedAvg vs PCFT-complexity | PCFT overall | 2.11 | 1.93 | 2.20 | 2.01 | **6/6** | 1.51 .. 2.25 |
| complexity vs reverse | **THE CURRICULUM** | 1.99 | 1.82 | 1.96 | 1.78 | 1/6 | 1.34 .. 2.17 |

**Verdict: plain FedAvg beats both PCFT arms on 6/6 seeds on both measures.** The
FedAvg-vs-reverse comparison clears the bar on both estimators with a drop-1 floor of 2.69, so it
is not carried by one seed. **The curriculum itself is a NULL** (1.99/1.96, below the bar on the
project convention and further below on sample std), and the little signal there is runs AGAINST
the proposal: reverse order beats simplest-first on 5 of 6 seeds.

**This is the point of the experiment, and it lands.** §87 confirmed PCFT at 6 seeds on the
INDEXED head. On the phase-relational head it reverses. The one intervention in the §73-§95 corpus
that ever cleared this project's bar was compensating for a broken representation, and stops
helping -- indeed hurts -- once the representation is fixed. **That upgrades §101's floor-effect
reading of that corpus from an inference to a measurement.** Combined with §101's finding that
curriculum-over-clients is already ICCV 2023's contribution, PCFT is closed: it is neither novel
nor, on the fixed readout, beneficial.

**Caveats not retracted:**
- **FedAvg vs PCFT-complexity is CONVENTION-SENSITIVE on best-round** (2.11 pstdev, 1.93 sample
  std) and its drop-1 floor is 1.51. Quote the **reverse** comparison, which clears on both.
- **The complexity arm is dominated by two catastrophic seeds** (11: -4.600, 17: -6.630). Excluding
  them it sits at -0.55 against reverse's -0.22 -- direction holds, magnitude does not.
- **PCFT's per-phase mean is not comparable** to FedAvg's per-round mean, so only best and final
  are quoted.
- **Seed 21's three runs were RESUMED**, not run straight through (§102b: resume restores weights
  but not replay buffers, optimizer momentum or epsilon counters). Seed 21 is not an outlier in
  either PCFT arm, so this does not appear to have mattered, but it is disclosed.
- **Headroom is tight** (floor 0.0, `max_pressure` -0.34), as pre-registered before launch.

**A tooling bug found while reading this batch, worth recording because it made the data look
wrong:** the driver recorded each fedavg job's `run_dir` with `grep ... | head -1`, but those logs
are APPENDED across relaunches, so for seed 25 it captured an aborted 2026-09-09 stub (killed
seconds after launch, no `federated_history.json`) instead of the run that actually completed --
making the arm look like it had only 5 seeds. `tail -1` is correct in every case, since a resumed
run re-logs the same directory. Fixed in both drivers. Separately, `wait` returned early in the
follow-on batch's driver, logging BATCH DONE while three jobs were still live; the jobs themselves
completed fine but the log under-reported, so both drivers now poll the real processes instead.

### 102b. Resume support, added and functionally verified before the 6-seed batch

Per user request, since the 6-seed batch may be interrupted. **`federated_training.py` already had
`--resume`; `progressive_curriculum_fedavg.py` had no resume AND no checkpointing of any kind** --
zero `torch.save`, so a killed PCFT run lost everything including the model. At ~70 min/run that is
a real exposure.

- **PCFT now checkpoints after every step.** The run is restructured into an explicit step plan
  (warm-up, then focus + N FedAvg rounds per newly-admitted city -- 9 steps at
  `--fedavg_rounds 3`), each of which already ended in a holdout eval and is therefore a clean
  resume boundary. `--run_dir` / `--resume` write and read `pcft_state.pt` (shared weights, step
  counter, eval history, and the step plan). Resuming into a checkpoint whose plan differs (a
  different `--city_order`, `--fedavg_rounds` or roster) is **refused**, so a resume cannot
  silently splice two different experiments together.
- **Behaviour-preserving:** the restructured loop reproduces the pre-refactor smoke run's holdout
  rewards exactly (-14.030, -0.070, -4.230, -5.830 for steps 1-4).
- **Functionally verified, both scripts, by actually killing a run:** PCFT killed at 240s with 4/5
  steps done, resumed, correctly reported "4/5 steps already done, continuing at step 5",
  rebuilt the active pool (`city_4`, `city_6`, `city_1`), ran only the remaining step, exit 0.
  `federated_training` run to 2 rounds then resumed to 4: continued at round 3, wrote checkpoints
  003/004, continuous eval series `[-0.12, -0.17, -0.20, -0.20]`, exit 0.
- **`analyse/run_pcft_phase6.sh` is safe to stop and relaunch.** PCFT jobs always pass `--resume`
  (a no-op with no checkpoint); fedavg jobs record their `run_dir` in a sidecar and are either
  continued via `--resume` or skipped when already complete.

**Caveat that must travel with any resumed result:** neither implementation restores replay
buffers, optimizer momentum, or epsilon step counters -- `federated_training`'s docstring says so
explicitly and PCFT now inherits the same limitation. **A resumed run is not bit-identical to an
uninterrupted one**, so interrupting arms unevenly introduces a small confound. Prefer letting a
seed finish, and record which runs were resumed.

### 102c. STATE AT SHUTDOWN, 2026-09-09 20:05 -- how to resume the 6-seed batch

Machine shut down by user request mid-batch. **Everything is checkpointed; nothing needs
re-running from scratch.** All processes stopped with SIGTERM, `spawn_main` workers cleaned up
(no orphans left holding RAM -- the failure mode noted in the 2026-08-31 entry), no stray SUMO.

**ONE COMMAND TO RESUME EVERYTHING:**

```bash
SEEDS="17 21 25" bash analyse/run_pcft_phase6.sh
```

It skips what is complete, resumes what is partial, and starts what has not begun. Seeds 3/7/11
are pre-registered as complete and will not re-run.

**Exact state (verified after shutdown, not assumed):**

| job | state | resumes from |
|---|---|---|
| `pcftC` s3,s7,s11 | complete (pre-checkpoint code) | logs in `results/pcft_phase/` |
| `pcftR` s3,s7,s11 | complete (pre-checkpoint code) | logs in `results/pcft_phase/` |
| `fedavg` s3,s7,s11,s17 | complete, 8/8 rounds | `.rundir` markers -> skipped |
| `pcftC` s17 | **complete, 9/9 steps** | -- |
| `pcftR` s17 | **complete, 9/9 steps** | -- |
| `pcftC` s21 | partial, **5/9 steps** | `results/pcft_runs/complexity_s21_phase/pcft_state.pt` |
| `pcftR` s21 | partial, **4/9 steps** | `results/pcft_runs/reverse_s21_phase/pcft_state.pt` |
| `fedavg` s21 | partial, **3/8 rounds** | `results/run_2026_09_09-19_28_17_211983` (marker written manually at shutdown -- the driver only writes it on completion, so an in-flight run would otherwise have restarted) |
| all of seed 25 | not started | -- |

**Runs that will have been resumed rather than run straight through: `pcftC` s21, `pcftR` s21,
`fedavg` s21.** Per §102b neither resume implementation restores replay buffers, optimizer momentum
or epsilon counters, so those three are not bit-identical to uninterrupted runs. **This must be
disclosed when the 6-seed result is written up**, and if the s21 numbers end up looking like
outliers, that is a candidate explanation to check before treating them as signal.

### Interim reading at 4 complete seeds (3/7/11/17) -- NOT the final result

| arm | s3 | s7 | s11 | s17 | mean best | mean final |
|---|---:|---:|---:|---:|---:|---:|
| plain FedAvg | -0.096 | -0.060 | -0.082 | -0.112 | **-0.088** | **-0.115** |
| PCFT complexity | -0.220 | -0.170 | -4.600 | -6.630 | -2.905 | -3.702 |
| PCFT reverse | -0.370 | -0.170 | -0.200 | -0.152 | -0.223 | -0.450 |

(best-round values; finals: FedAvg -0.118/-0.080/-0.104/-0.156, complexity
-0.390/-0.170/-5.980/-8.270, reverse -0.870/-0.170/-0.270/-0.490.)

**The direction from the 3-seed screen is holding and strengthening**: plain FedAvg beats both PCFT
arms **4/4 seeds** on both measures, and reverse order beats complexity order on 3 of 4. Seed 17's
complexity run is the second catastrophic one (its per-step trace starts at -6887 and never fully
recovers, ending at -8.27, while its reverse counterpart runs -2.27 -> -0.49), so seed 11 is no
longer a lone outlier -- which weakens the "one seed carries it" caveat from the 3-seed screen but
does not remove the need for the full 6.

**Corrected from the 3-seed screen writeup above:** `fedavg` s11 was read at 7/8 rounds there
(final -0.090); it completed at 8/8 with final **-0.104** and best -0.082. Best-round is unchanged,
final-round mean shifts marginally. No conclusion changes.

### What remains, in priority order

1. **Finish the 6-seed batch** (command above). Then `/seedcheck`-style |diff|/SE on
   `fedavg` vs `pcftC` (the floor-effect test) and `pcftC` vs `pcftR` (the curriculum test), and
   write the result into §102 replacing the 3-seed screen as the headline.
2. **The paper's core needs no new compute** (§101 positioning): §95b/§98's control, the §73-§95
   floor-effect reinterpretation -- which §102 now supports with direct evidence rather than
   inference -- and the five evaluation artifacts (§25, §95b, §99, §100b, §101b).
3. **Optional, supporting only:** finish the FRAP/MPLight port (§101). Config extraction,
   validation and tooling are done and committed; the FRAP module, movement-demand extractor and
   `--frap_head` plumbing are not written. It would convert §101's "we need no per-intersection
   configuration" from a capability claim into a parity claim.
4. **Do NOT chase** a performance comparison against TransferLight (§101).

## 103. The FRAP/MPLight baseline is BUILT and smoke-tested, and queued alongside a budget
    sensitivity test -- one batch, two questions

**2026-09-13.** §101 identified the two things the phase-relational result still needs and neither
required new science, only work: a published baseline to compare against, and an answer to the
obvious "the indexed head just needs more training" objection. Both are now implemented and queued
as a single 3-arm batch at a matched 20-round budget (2.5-4x the 5-8 rounds every comparison in
§96-§100 and §102 used).

| arm | readout | configuration it is given for the UNSEEN holdout |
|---|---|---|
| `indexed` | positional Q-head | none |
| `phase` | `--phase_relational` (ours) | none -- derived from the simulator |
| `frap` | `--frap_head` (MPLight's network) | **RESCO's hand-authored `phase_pairs` + `pair_to_act_map` + `lane_sets`** |

`indexed` vs `phase` answers the budget objection. `frap` vs `phase` answers §101's real question:
**does a published phase-invariant readout, handed the per-intersection configuration it cannot
work without, beat ours which is handed none?** The comparison is deliberately generous to FRAP --
the claim under test is parity-without-configuration, not "we beat FRAP".

### What was built

- `agents/frap_head.py` -- FRAP ported from RESCO's `agents/action_value/mplight.py`, plus
  `load_union_pairs()`.
- `environments/movement_pressure.py` -- RESCO's `mplight` state (per-movement pressure,
  `demand_shape=1`) from their authored `lane_sets` and the `lane_sets_outbound` derived from their
  `downstream` wiring.
- `agents/networks.py::forward_frap`, `agents/dqn.py::_collate_frap` + the `_q_of` branch,
  `MultiAgentFederatedWrapper(movement_pressure=...)`, and `--frap_head` threaded through
  `federated_training` and `parallel_server`.

**Three adaptations, all forced by the multi-city setting, none hidden:** (1) RESCO sizes FRAP to
ONE scenario's phase table (5/8/9/11 across our four cities) so this head is sized to the union of
the training cities' pairs (11), with each intersection gathering its local actions out of it --
§101 measured that all 8 of grid4x4's pairs are already in that union, so the holdout is fully
covered and FRAP loses nothing; (2) `act_to_union` travels in the OBSERVATION, not in code, so the
network still never learns which city it is in; (3) padding is `finfo.min` rather than `-inf`,
matching `_mask_q`, because a true `-inf` NaNs the moment Q-values are averaged.

### Verification before compute

- **60 tests green.** The competition mask is checked **exactly against RESCO's `build_comp_mask`
  verbatim** -- a FRAP arm that quietly differs from FRAP is a strawman, which is worse than no
  baseline. Plus: `frap_head=False` is an exact structural no-op (parameter names and counts vs. a
  network built without the argument); two intersections with different local->union maps read the
  same union phase identically; the flag sits at the END of `_client_worker`'s signature, since the
  Process args tuple is positional; and every signal of every city is covered by the config.
- `audit_flag.py`: the same 3 gaps as `--phase_relational`, all the known sequential-path gap, and
  `--frap_head` hard-errors without `--parallel` rather than being silently inert. `--align` reports
  52/52 positional args still lined up.
- **Real-SUMO smoke run, exit 0.** Args dump shows `frap_head: True`; the `[frap]` line confirms 11
  union phases and movement-pressure enabled on 3 cities; round 1 completed; holdout eval returned
  **reward -0.2200, 1456 vehicles arrived**.

**That smoke number is already informative, with the obvious caveat that it is one round of one
seed: FRAP scores -0.22 after a SINGLE round where the indexed head scores in the thousands.** It
is doing what a phase-invariant readout should, which is convergent support for §98's mechanism
claim from a completely independent implementation -- and it means the FRAP arm is a real baseline
rather than a broken one.

**Status: DONE, 6 seeds -- see the result block below.** **Pre-registered before launch so it
cannot be rationalised afterwards:** if `frap` matches or beats `phase`, the §101 claim narrows to
"equivalent performance without requiring per-intersection configuration", which is a weaker but
still real and honest contribution. If `phase` beats `frap` despite FRAP's configuration advantage,
that is a stronger result than this project currently claims. Either way it is 3 seeds and
therefore a SCREEN.

### §103 RESULT, 6 seeds, 2026-09-15: the budget objection is DEAD, and phase-relational beats
### FRAP on best-round despite FRAP holding the configuration advantage

All 18 runs exited 0 (`environments_c1_4_6`, 20 rounds, `--local_episodes 2`, seeds 3/7/11/17/21/25;
the machine slept ~32h mid-batch on 2026-09-14/15 -- jobs froze and resumed cleanly, the documented
behaviour, no data lost).

| arm | s3 | s7 | s11 | s17 | s21 | s25 | **mean best** | **mean final** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `indexed` | -6191.25 | -1590.87 | -2324.46 | -6083.02 | -6403.76 | -7363.26 | **-4992.77** | **-6387.32** |
| **`phase`** | -0.094 | -0.100 | -0.076 | -0.076 | -0.080 | -0.066 | **-0.082** | **-0.175** |
| `frap` (oracle config) | -0.178 | -0.208 | -0.442 | -0.338 | -0.160 | -0.192 | **-0.253** | **-1.115** |

| comparison | measure | \|diff\|/SE | sample std | drop-1 | seeds | verdict |
|---|---|---:|---:|---|---|---|
| `phase` vs `indexed` | best | **5.57** | 5.08 | 4.55 .. 7.31 | 6/6 | **CLEARS** |
| `phase` vs `indexed` | final | **13.32** | 12.16 | 11.10 .. 19.01 | 6/6 | **CLEARS** |
| `phase` vs `frap` | best | **4.06** | 3.71 | 3.26 .. 4.57 | 6/6 | **CLEARS** |
| `phase` vs `frap` | final | 1.71 | 1.56 | 1.48 .. 2.41 | 6/6 | below bar |

#### 1. The budget objection is answered, decisively

**At 20 rounds -- 2.5-4x the budget every comparison in §96-§100 and §102 used -- the indexed head
is still at -4992.77 against phase-relational's -0.082.** Four orders of magnitude, 6/6 seeds,
clearing on both estimators with a drop-1 floor of 4.55. "The indexed head just needs more
training" is no longer an open objection: more training does not close this gap, and on final-round
the separation actually WIDENS (13.32). This is the single cheapest thing that was missing from the
paper and it is now in hand.

#### 2. FRAP works -- which is the strongest independent confirmation of §98 available

A completely separate implementation of a phase-invariant readout -- RESCO's own FRAP, ported
verbatim with its competition mask checked against their `build_comp_mask` -- reaches **-0.253**
where the positional head sits at **-4992.77**. **This is not our architecture being special; it is
the representation CLASS being the thing that matters**, which is precisely what §98 claimed and
what §101's coverage measurement predicted. Convergent evidence from an independent codebase is
worth more here than another seed of our own.

#### 3. Phase-relational beats FRAP on best-round, and FRAP was given the advantage

`phase` wins **6/6 seeds on BOTH measures**, and on best-round clears the bar on both estimators
(4.06 / 3.71, drop-1 floor 3.26) -- **while FRAP was handed RESCO's hand-authored `phase_pairs`,
`pair_to_act_map` and `lane_sets` for every city including the unseen holdout, and phase-relational
was handed none.** Per §103's pre-registration this is the stronger of the two possible outcomes:
not merely parity-without-configuration, but better-without-configuration on the primary measure.

**The final-round comparison does NOT clear (1.71 / 1.56)** and must not be quoted as if it did.
The direction is unanimous but the magnitude is dominated by FRAP's volatility.

#### 4. New finding: FRAP transfers but does not HOLD

| arm | best -> final | mean degradation | worst seed | final-round spread | final-round std |
|---|---|---:|---:|---:|---:|
| `phase` | -0.082 -> -0.175 | 2.19x | 4.61x | 0.284 | 0.096 |
| `frap` | -0.253 -> -1.115 | **3.49x** | **9.17x** | **3.812** | **1.346** |

**FRAP's final-round spread is 13x phase-relational's and its worst-seed degradation is twice as
bad** (seed 11 ends at -4.052 from a best of -0.442). Both readouts reach good policies; the
phase-relational one keeps them substantially better. That rhymes with the retention thread of
§32-§53 -- reaching a good region is not the hard part, staying there is -- and it suggests the
advantage over FRAP is a STABILITY advantage rather than a capacity one. **Not tested here:** why.
Candidate explanations (FRAP's O(A^2) pairwise structure, its much smaller per-movement embedding,
the fixed union table) are untested speculation and are recorded as such.

**Caveats:** 3 seeds would have been a screen, 6 is this project's confirmation bar and is met on
three of the four comparisons; the fourth (final-round vs FRAP) is explicitly not claimed.
`environments_c1_4_6` is NOT RESCO-exact (§99's three mismatches), so **these numbers are
internally valid -- all arms share the configuration -- but CANNOT be quoted against RESCO's
published figures.** The RESCO-exact three-way comparison is §103b.

### 103b. THE RESCO VALIDATION, done the correct way: three readouts in the literature's own
### metrics, on the RESCO-exact roster

**2026-09-15.** The comparison §103's numbers could NOT support. §103 ran on
`environments_c1_4_6`, which still carries §99's three mismatches, so quoting it against RESCO
would repeat exactly the error that retracted §59. This uses `environments_rescofull` (RESCO's own
route files, windows and `yellow_time=3`), all three readouts at §100's identical protocol
(5 rounds, `--local_episodes 2`, seeds 3/7/11/17/21/25), evaluated **in-distribution** because
RESCO's published numbers are in-distribution.

**Discipline applied, per §99/§100b/§101b:** only **Avg. Delay** and **Avg. Trip Time** are
reported (this project's `wait` and `queue` do not reconcile with RESCO's definitions in either
direction; reward is an internal unit). **`arrived` is beside every row** because
`eval_paper_metrics.py` computes delay and trip time over ARRIVED vehicles only, so a controller
that strands traffic reports *better* delay.

#### cologne3 (RESCO's Cologne Corridor, 07:00-08:00, yellow=3)

| controller | Avg. Delay | Avg. Trip | arrived | per-seed delay |
|---|---:|---:|---:|---|
| `frap` (6 seeds) | 150.3 | 188.0 | 2411 | 134.9 .. 170.5 |
| `indexed` (6 seeds) | 54.0 | 91.2 | **2217** | 25.7 .. 99.1 |
| `fixed_time` | 34.6 | 72.4 | 2810 | -- |
| `max_pressure` | 22.4 | 60.1 | **2817** | -- |
| **`phase` (6 seeds)** | **21.4** | **58.9** | 2615 | 19.7 .. 23.0 |
| *RESCO IPPO (published)* | *22.13* | *57.45* | -- | -- |
| *RESCO IDQN (published)* | *23.99* | *59.0* | -- | -- |

#### ingolstadt7 (16:00-17:00, yellow=3)

| controller | Avg. Delay | Avg. Trip | arrived | per-seed delay |
|---|---:|---:|---:|---|
| `frap` (6 seeds) | 93.4 | 137.3 | 2690 | 90.5 .. 97.5 |
| `fixed_time` | 92.2 | 136.2 | 2833 | -- |
| `indexed` (6 seeds) | 84.7 | 128.0 | **2433** | 50.8 .. **232.2** |
| **`phase` (6 seeds)** | **35.2** | **79.0** | **2891** | 32.0 .. 37.9 |
| `max_pressure` | **26.6** | **71.5** | 2681 | -- |
| *RESCO IDQN (published)* | *31.19* | -- | -- | -- |

### What this establishes

**1. The representation gap holds IN-DISTRIBUTION, at 6 seeds, on the RESCO-exact roster.** Phase
21.4 vs indexed 54.0 on Cologne, 35.2 vs 84.7 on Ingolstadt -- **and phase arrives MORE traffic in
both** (2615 vs 2217; 2891 vs 2433). Since delay is conditioned on arrival, the indexed head's
number is *flattered* by the traffic it strands, so **the true gap is wider than the table shows.**
This extends §98/§102: the action representation is not only a transfer problem, it costs
in-distribution performance too, which §95-§98 did not predict.

**2. Phase-relational is dramatically more stable.** Per-seed delay spans 19.7-23.0 (Cologne) and
32.0-37.9 (Ingolstadt) against the indexed head's 25.7-99.1 and 50.8-**232.2**. One indexed
Ingolstadt seed is 6.6x worse than its own best seed.

**3. Against RESCO's published numbers, honestly stated.** On Cologne, phase's 21.4 delay sits
nominally ahead of IPPO (22.13) and IDQN (23.99) -- **but this is NOT a clean win and must not be
quoted as one: phase arrives 2615 vehicles against `max_pressure`'s 2817 (7% fewer), and delay is
conditioned on arrival.** The same caveat applies to the 21.4-vs-22.4 margin over `max_pressure`.
What can be said without qualification is that phase reaches *the same range* as RESCO's published
methods while training federated across three cities at ~10 episodes each, against RESCO's ~100
episodes on the single scenario (§58).

**On Ingolstadt phase LOSES outright and there is no excuse available:** 35.2 against
`max_pressure`'s 26.6, while arriving MORE traffic (2891 vs 2681), so survivorship works against
the comparison rather than for it. It is also ~13% behind IDQN's 31.19. **§101b's caveat attaches
to this row: our vendored `ingolstadt7` is missing a green phase RESCO's net has at one of its
seven intersections**, so that intersection has 3 actions where RESCO has 4.

### 4. FRAP is poor in-distribution -- and the reason is measurable, not mysterious

FRAP lands at 150.3 (Cologne) and 93.4 (Ingolstadt), worse than the indexed head and, on
Ingolstadt, barely better than `fixed_time`. **This must NOT be read as "MPLight is a weak
method", and must NOT be quoted against RESCO's published MPLight.** Two reasons:

**(a) Budget.** These are round-5 checkpoints at §100's protocol. FRAP is still unstable there --
its own holdout trajectory ends on a bad round for several seeds (`s11` -5.44, `s21` -5.24, `s7`
-15.04), while the same head on the 20-round roster settles to -0.24/-0.3 (§103). Phase-relational
is stable at 5 rounds; FRAP is not. RESCO trains MPLight ~100 episodes per scenario. Quoting a
5-round FRAP against that would be §59's budget confound in the opposite direction.

**(b) A measured structural reason, and this one is interesting.** MPLight's entire state is
per-movement PRESSURE = inbound queue minus downstream queue. Where a movement has no downstream
lanes inside the network, pressure degenerates to plain queue length and the signal is lost.
Coverage, measured from RESCO's own `lane_sets`/`downstream` wiring:

| city | movements with downstream lanes | FRAP result |
|---|---:|---|
| grid4x4 (holdout) | **144/192 (75%)** | FRAP does WELL (§103: -0.253) |
| arterial4x4 | 144/192 (75%) | -- |
| ingolstadt7 | 33/84 (**39%**) | FRAP poor (93.4) |
| cologne3 | 12/36 (**33%**) | FRAP worst (150.3) |

**FRAP's performance tracks its pressure coverage exactly across all four cities.** Corridor
networks, where most movements exit the map, strip MPLight of the signal it is built on; regular
grids retain it. That is a property of MPLight's *state design*, not of this port -- RESCO computes
pressure the same way. **Stated as a well-supported hypothesis, not a proven mechanism:** the
correlation is across only four cities and confounded with budget, and the clean test (equalise
budget, or evaluate FRAP on a high-coverage in-distribution city) has not been run.

Note the per-seed spreads are TIGHT in-distribution (134.9-170.5, 90.5-97.5), i.e. FRAP is
*consistently* poor here rather than erratic -- which is what a missing input signal looks like,
and is a different failure from the volatility §103 measured on the holdout.

### A bug this exposed, worth recording

`eval_paper_metrics.py` could not load FRAP checkpoints at all: `build_agent` knew the
phase-relational head but not FRAP, so it built a plain network and strict `load_state_dict`
rejected the `frap.*` keys. Both FRAP arms failed (exit 1, 13s) on the first pass. **It crashed
loudly rather than silently evaluating a differently-shaped network** -- the good failure mode, and
the driver's `exit=1` made it visible instead of emitting a plausible wrong row. Fixed by rebuilding
the head from `frap.pair_index` in the checkpoint itself rather than re-reading
`configs/resco_frap/phase_pairs.json`, so a later rebuild of that file with a different roster
cannot silently make the head score the wrong phases. `diagnostics/swa_reeval.py` had the identical
defect (it infers `action_dim` from `head.4.weight`, which neither head has) and was fixed the same
way -- which also means **§93's ensemble result can now be re-tested on the fixed readout**, having
been measured on the indexed one.

## 104. Training-topology DIVERSITY on the phase-relational head: no benefit, but the test is
    SATURATED and should not be treated as a clean null

**2026-09-15/16.** Domain randomization over varied synthetic networks is the mechanism the
2024-2026 generalization literature credits -- TransferLight (arXiv:2412.09719) for zero-shot
transfer, the domain-randomization/meta-learning line (arXiv:2307.11357) for robustness. Robustness
is this project's remaining weakness (§103), so the SOTA mechanism and our own open problem point
at the same lever. §71 appeared to have tested it and found null, but that result is uninterpretable
for two independent reasons (see below), so it was re-run properly.

**Design.** Both arms `--phase_relational`, 10 rounds, `--local_episodes 2`, seeds 3/7/11, true
holdout. The three real cities are SHARED, not swapped, so the only variable is added diversity:

- `base` — `environments_c1_4_6`: city_1/4/6, 26 intersections.
- `div` — `environments_divwide`: the same three PLUS four synthetic irregular grids
  (3x3/4x4/5x5/6x6, 20-30% of interior signals deleted so junction degree varies *within* a city),
  93 intersections.

### Why §71 could not answer this

§71 ran 14 cities and got a null. That is uninterpretable twice over:

1. **It used the INDEXED readout**, which §102 showed produces floor effects — no intervention can
   demonstrate benefit through a readout that cannot express a transferable policy.
2. **NEW, found while building this experiment: its roster (`environments_wide`) contains
   `city_7`, whose `net_file` IS `grid4x4.net.xml` — the holdout's own network** (§95a).
   `is_true_holdout` does not catch this: it checks the evaluation city's NAME, not whether a
   training city shares its topology. So §71's cross-topology framing was invalid independently of
   the readout.

`environments_divwide` and `environments_wide_clean` both exclude `city_7` and are verified
leak-free by explicit net-file comparison.

### Result

| measure | `div` | `base` | \|diff\|/SE | sample | seeds favouring div | drop-1 |
|---|---:|---:|---:|---:|---|---|
| best-ever round | -0.079 | **-0.071** | 3.56 | 2.91 | **0/3** | 2.55 .. 6.96 |
| final round | **-0.111** | -0.135 | 0.59 | 0.48 | 2/3 | 0.17 .. 3.89 |

Per-seed best: `div` [-0.080, -0.074, -0.084]; `base` [-0.072, -0.070, -0.070].

**DO NOT read the best-round row as "diversity hurts".** The arms differ by **0.008 reward** on a
scale where the floor is 0.0 and `max_pressure` scores -0.34. The statistic is large because the
within-arm variance is minuscule (base spans 0.002 across three seeds), not because the effect
matters. **This is a textbook ceiling effect and exactly what `/scenario` exists to prevent** —
at 10 rounds the phase-relational head is effectively saturated on this holdout, so the comparison
has almost no dynamic range to resolve anything.

### The one directionally interesting signal

| arm | best -> final degradation | final-round spread |
|---|---:|---:|
| `base` | 1.92x | 0.130 |
| `div` | **1.38x** | **0.102** |

`div` degrades less from its best and its final-round seeds sit closer together — which is the
direction domain randomization predicts, and it targets the exact weakness §103 identified. **But
it is 3 seeds, the differences are tiny, and final-round reward itself is a clean null (0.59).**
This is a hint worth following, not a finding.

### Verdict and what it changes

**§71's null does NOT reverse on the fixed readout — but this test cannot establish that either,
because it is saturated.** The honest statement is: *at a budget and holdout where phase-relational
is already near the floor, adding topological diversity changes nothing measurable.* That is much
weaker than "diversity does not help", and the two must not be conflated.

**Confound not controlled** (stated before launch): `div` also sees 3.6x more data per round (93 vs
26 intersections), so it had more gradient steps as well as more diverse ones. Since the result is
null, the confound is moot — it would only matter had `div` won.

**Next, and this is the actionable part:** re-run on a scenario with real headroom. §97's congestion
holdout (grid4x4 at 3x demand) has phase-relational at -0.32 against `max_pressure`'s -0.64 — an
order of magnitude more dynamic range than the -0.07 seen here — and §97 already verified it sits
off both the ceiling and the floor. `analyse/run_diversity.sh` takes `SEEDS`/`ROUNDS` and needs
only `--eval_base_dir` pointed at the dense roster to run there.

## 105. Short-burst fine-tuning on the target topology REVERSES on the phase-relational head
    -- the second intervention to do so, and the largest one in the whole corpus

**2026-09-20.** §66-§70 established target-topology fine-tuning as the single strongest
intervention in this project's history: against a zero-shot baseline of $-8664.73$ (std $0.00$ over
30 episodes) the adapted checkpoint reached $-1092.10$, |diff|/SE $72.78$ over four seeds, every
round of every seed beating zero-shot by at least $3.9\times$. It was measured on the **indexed**
head. This tests one- and two-round bursts on the **phase-relational** head.

**Protocol.** Start from §100's phase-relational checkpoints (`environments_rescofull`, 6 seeds,
RESCO-exact, yellow=3), adapt on synthetic randomised demand over the holdout topology --- never
the evaluation route file --- and evaluate on real holdout traffic. Seeds 3/7/11, 10 eval episodes.
`--phase1_rounds = --rounds` so a 1-round burst is single-phase and the two-phase LR schedule does
not silently apply. **Timing matched deliberately**: `--holdout_config` points at the rescofull
holdout so adaptation happens at the same 3s yellow the checkpoint was trained under; the script's
hardcoded default is the yellow=2 roster and would have introduced §99's confound in a new place.

### Result: fine-tuning makes it strictly worse

| arm | seed | zero-shot | final | delta |
|---|---:|---:|---:|---:|
| 1 round | 3 | -0.120 | -0.310 | **-0.190** |
| 1 round | 7 | -0.070 | -0.240 | **-0.170** |
| 1 round | 11 | -0.120 | -0.210 | **-0.090** |
| 2 rounds | 3 | -0.120 | -0.220 | **-0.110** |
| 2 rounds | 7 | -0.070 | -0.230 | **-0.170** |
| 2 rounds | 11 | -0.120 | -0.230 | **-0.110** |

| arm | mean | \|diff\|/SE vs zero-shot | seeds improved |
|---|---:|---:|---|
| zero-shot | **-0.103** | --- | --- |
| 1 round | -0.253 | 5.40 | **0/3** |
| 2 rounds | -0.227 | 8.89 | **0/3** |

**0 of 6 runs improved on their own zero-shot starting point**, and the separation is statistically
clear in the *wrong* direction. Every individual round of every 2-round run is also below its
baseline (round-1/round-2 pairs: -0.25/-0.22, -0.22/-0.23, -0.32/-0.23), so this is not a
single-round transient. Waiting time corroborates independently: $0.20$s zero-shot against
$0.50$--$0.59$s after adaptation. Round 2 is slightly better than round 1 on two of three seeds ---
partial recovery back toward the starting point, never reaching it.

### Why this matters: the second reversal, and the biggest one

This is the **same pattern as §102**, on a far larger prior effect. PCFT was confirmed at 6 seeds on
the indexed head and reverses on the corrected readout. Fine-tuning was confirmed at |diff|/SE
$72.78$ --- the strongest result anywhere in this document --- and also reverses.

The mechanism is straightforward once stated: on the indexed head the zero-shot policy was
gridlocked at $-8664$, so almost any adaptation on target data was an improvement, and what §66-§70
measured was the size of the *deficit*, not the value of adaptation. On the phase-relational head
the zero-shot policy is already at $-0.10$, better than `max_pressure`'s $-0.34$ and close to the
floor of $0.0$. There is no deficit left to recover, and a short burst on synthetic demand can only
move a near-optimal policy away from its optimum. §70's random-init control already pointed here
--- it found the benefit was "training on the target topology helps", not "pre-training transfers"
--- and this closes the argument: once pre-training actually transfers, target adaptation stops
helping and starts hurting.

**Two confirmed reversals now anchor the floor-effect claim rather than one**, and the second is
the corpus's largest effect. That is a materially stronger form of §101's argument than §102 alone.

### Caveats, stated plainly
- **3 seeds. SCREEN.** Though 0/6 runs improving and |diff|/SE of 5.40/8.89 make the direction
  unusually clear for this sample size.
- **Adaptation used synthetic randomised demand**, not real target traffic. An alternative reading
  is narrower and equally consistent: *adapting to synthetic demand harms a near-optimal policy*,
  which would not imply anything about adaptation to real target data. Distinguishing them needs a
  real-demand adaptation arm and has not been run.
- **Absolute magnitudes are small** ($-0.10 \rightarrow -0.23$) and sit near the reward floor, so
  this shares §104's saturation caveat --- though unlike §104 the direction here is unanimous.
- Longer bursts were not tested; §69's dose-response on the indexed head peaked at round 6, so a
  longer burst on this head is untested rather than ruled out.

### Tooling
`diagnostics/finetune_on_holdout.py` could not load phase-relational or FRAP checkpoints at all ---
the third script with that defect after `eval_paper_metrics.py` and `swa_reeval.py`. Fixed, plus a
`--holdout_config` flag. The first launch then failed six times because the head flags reached the
two `DQNAgent` call sites but **not** `ParallelFederatedServer`, whose spawned workers build their
own agents; the main process logged a clean load, which is exactly why the pre-launch check passed.
`ParallelFederatedServer` still does not accept `phase_dim` --- harmless at the default of 10, but a
checkpoint trained with another value would be silently mis-built.

## 106. The ensemble SPLITS on the phase-relational head: the vote survives, the
    weight-average collapses

**2026-09-20.** Third re-test of a prior positive on the corrected readout, after
§102 (curriculum) and §105 (fine-tuning), both of which reversed. §93 had found that
over six independently-trained INDEXED checkpoints, a majority vote scored $-8507.91$,
beating every member (best $-9240.70$) *and* their weight-space average ($-9068.94$).
Re-run on §100's six phase-relational checkpoints (`environments_rescofull`, 3s yellow,
`--pad_to_true_holdout`, 30 episodes, `eval_sumo_seed` fixed so the comparison is
zero-drift). Evaluation only; no training.

| arm | reward | std |
|---|---:|---:|
| member, seed 7 (**best**) | **-0.12** | 0.05 |
| member, seed 11 | -0.13 | 0.05 |
| member, seed 17 | -0.14 | 0.06 |
| member, seed 21 | -0.16 | 0.06 |
| member, seed 3 | -0.19 | 0.06 |
| member, seed 25 (worst) | -0.29 | 0.08 |
| *member mean* | *-0.172* | --- |
| **Majority vote** | **-0.12** | 0.05 |
| SWA weight-average | **-3.87** | 0.61 |

### Two different answers, and they must be reported separately

**The vote holds up, in a weaker form than §93.** It scores $-0.12$: it does **not**
beat the best member as it did on the indexed head --- it *ties* it, to the cent ---
but it beats the member mean by $30\%$ ($0.052$, about $2.20\times$ the member-level
SE). **This is still worth having, and the reason is selection, not magnitude.** Which
of the six seeds is best is not knowable without a holdout, and §69/§70 showed
best-round and best-seed selection in this project is hindsight. The vote delivers
best-member performance *without requiring the best member to be identified*, from
checkpoints every multi-seed batch here already produces and discards. It also
compresses the worst case: the spread over members is $-0.12$ to $-0.29$, and the vote
lands at the good end of it rather than the middle.

**The weight-average reverses hard, and it is the more interesting half.** SWA scores
$-3.87$ --- roughly $20\times$ worse than the *worst* individual member, and far
outside any member's episode-level std. On the indexed head SWA was a clean win. The
explanation is standard and worth stating because it has a direct bearing on this
project's own method: six independently seeded runs converge into different loss
basins, and averaging weights across basins is only meaningful up to permutation
symmetry. The indexed head tolerated it because its members were degenerate and
mutually similar --- all gridlocked in much the same way. The phase-relational members
are genuinely distinct working policies, so the average of their weights is not a
policy at all.

**This does not implicate FedAvg**, and the distinction should not be lost: FedAvg
averages clients that were broadcast from a common point at the start of every round,
so they never leave a shared basin. §106 averages six runs that never shared one. It
is, however, a sharp reminder that weight-space aggregation depends on that shared
starting point, which is a property the federated protocol supplies and this test
deliberately removed.

### Standing
**Screen, not a confirmation.** One ensemble built from one group of six --- $n=1$ on
the object being tested, the §70 trap exactly. The $2.20\times$ quoted above is against
member-level SE, which is the right denominator but still leaves the numerator a single
sample. A second disjoint seed group is what would settle it, and §93's own next-step
list already called for that on the indexed head without it ever being run.

**Standing of the three re-tests so far: two reversals (§102, §105), one split (§106).**
The pattern holds that interventions which recovered a representational deficit stop
working once the deficit is gone; the vote survives because it never addressed the
deficit --- it addresses variance across seeds, which the corrected readout reduced
but did not eliminate ($-0.12$ to $-0.29$ is still a $2.4\times$ spread).

## 107. Pre-submission audit of the paper: four defects found, all fixed

**2026-09-23.** Systematic audit of `paper/main.tex` against the raw run data, the
claim ledger and this project's two standing rules. Four real defects, listed worst
first. None was a wrong measurement; all four were the paper saying something the
evidence did not support, or not saying something it had to.

### 1. A fabricated citation

`TransferLight` was attributed to "J. Harnischmacher et al." **No such author.** The
correct authors are J.~Schmidt, F.~Dreyer, S.~A.~Hashimi and S.~Stober (AAAI MALTA
workshop 2025; arXiv:2412.09719), verified against the arXiv listing. The entry was
written from memory during the conference pass. `hfrl` had **no authors at all** and
is Y.~Fu, L.~Zhong, Z.~Li and X.~Di. Volume and issue numbers that could not be
verified were dropped from three further entries rather than guessed --- an
incomplete-but-true citation beats a precise-but-wrong one.

**Rule going forward: a citation written from memory is a draft, not a reference.**
Verify authors and venue before the bibliography is considered done.

### 2. Rule 1 violated in the abstract

The abstract read "attains 21.4 s average delay ... against 22.13 s and 23.99 s for
published IPPO and IDQN" with **no completion rate beside it**. That is precisely the
rule §100b exists to enforce, in the most-read paragraph of the paper, where delay is
computed over arrived vehicles only and our completion on that scenario is 91.6%
against `max_pressure`'s 98.6%. Now reads "21.4 s average delay at 91.6% trip
completion ... whose completion rates are unreported and whose margin therefore
cannot be adjudicated."

### 3. The Ingolstadt disclosure was too far from the number

§101b's missing-green-phase finding appeared only in the artifacts section, several
pages after the table carrying the Ingolstadt figures. The ledger requires the
disclosure to accompany *any* absolute Ingolstadt number. It is now in the table
caption itself, with the note that all controllers share the defective net so the
internal ordering is unaffected.

### 4. Concurrent work, unknown to us until the audit

**Braun, "A graph-based control interface for traffic signals on heterogeneous road
networks," arXiv:2607.21831, July 2026.** A shared graph network scores individual
movements; each junction converts those scores into its own variable-sized legal
phase set through a deterministic incidence matrix, so parameter shapes are
independent of junction action count. **That is the same structural commitment as
the phase-relational readout, arrived at independently, two months before this
audit.** It does not scoop the contribution --- the constructions differ in almost
every particular (policy gradient over a movement graph there, value-based per-phase
descriptor here) and it contains no counterpart to §98's dead-row control --- but a
paper on this topic that does not cite it looks negligent. Now cited and
distinguished in Related Work.

Its reported **sensitivity to a signal-coverage distribution shift is independent
corroboration of §103b's coverage account for FRAP**, which this project had flagged
as well-supported but unproven. Also added: X-Light (IJCAI 2024), cross-city TSC,
previously missing.

### Addendum: the inventory count in the paper was wrong, and it understated us

The paper said "thirty interventions ... twenty-one null or negative." **The table it
calls "the complete inventory" has 42 data rows.** Counted directly from the table
source: 1 reference condition (plain FedAvg) + **41 interventions**, of which **32
null or negative**, 4 inconclusive and 5 at threshold ($32+4+5=41$). By category:
aggregation 10 (incl. the reference), architecture 11, algorithm 5, loss 5, state 1,
procedure 5, data 1, test-time 4 --- which already summed to 42 in the paper's own
category paragraph while the headline said thirty, so the two halves of the section
disagreed with each other.

"Thirty" appears to be a stale early estimate that stopped tracking the table as it
grew. Corrected throughout the paper (abstract, contribution 3, table caption, section
opening, bucket counts, and the "thirty independent hypotheses" argument). **Note this
makes the floor-effect argument stronger, not weaker** --- 41 orthogonal interventions
returning null is a sharper distribution than 30.

**Do not confuse this with the claim ledger's "~20 prior interventions were floor
effects."** That refers specifically to the §73-§95 corpus; the paper's 41 spans the
whole project. Both are right at their own scope, and the ledger wording should say
which scope it means.

### What the audit did NOT find: the numbers are sound

Of 80 result-shaped numbers in the paper, 79 appear in this document. The single
exception, the `y3` indexed final-round mean of $-9705.49$, was **re-derived from the
six raw `federated_history.json` files and is correct** --- it had simply never been
written down, the same §100 process gap as before. Recording it here now, with the
whole arm:

| `environments_y3`, 6 seeds | best | final |
|---|---:|---:|
| indexed | $-9411.88$ | $-9705.49$ |
| phase-relational | $\mathbf{-0.16}$ | $\mathbf{-0.20}$ |
| \|diff\|/SE | 47.23 | 39.34 |

The headline `rescofull` table was re-derived the same way as a spot check and
reproduces exactly ($-0.13$/$-0.16$ against $-8525.72$/$-8965.09$, 23.63/30.93). Both
arms additionally carry **`is_true_holdout=True` on all twelve runs**, so §25's
silent-fallback artifact did not touch the paper's central result. Per-seed
phase-relational best rounds: $-0.16, -0.10, -0.12, -0.10, -0.12, -0.16$ --- no seed
carries the mean.

## 108. Training-topology diversity: a REAL null this time — §104's saturation is fixed

**2026-09-24.** §104 tested whether adding synthetic irregular grids to the training
roster helps the phase-relational head, and returned a null that **could not be
believed**: the two arms differed by 0.008 on a scale whose floor is 0.0, so the test
had no power to detect an effect if one existed. CLAUDE.md flagged it as
not-citable-as-a-null, and the paper's Limitations conceded a failed measurement.

Re-run with **only the evaluation scenario changed** (`--eval_base_dir
environments_dense`, §97's triple-demand `grid4x4`): identical training rosters,
identical seeds, identical budget, so this is a single-variable change from §104 and
not a new experiment. Both arms verified on `city_5_holdout` with
`is_true_holdout=True` --- no §25 fallback. 3 seeds, 10 rounds, all six runs exit=0.

| measure | base (3 cities) | div (3 + 4 synthetic) | \|diff\|/SE | div better |
|---|---:|---:|---:|---|
| best round | $-0.267$ | $-0.267$ | **0.03** | 1/3 |
| final round | $-0.417$ | $-0.388$ | **0.48** | 1/3 |
| mean | $-0.418$ | $-0.485$ | **1.28** | **0/3** |

**Null on all three measures, and the direction is not even consistent** --- `div`
nominally ahead on final, nominally behind on best and mean, base ahead on the
measure with the largest statistic. Per-seed best rounds ($-0.250\rightarrow-0.254$,
$-0.292\rightarrow-0.238$, $-0.258\rightarrow-0.310$) scatter in both directions.

### Why this null is believable and §104's was not

**The scenario now has power, and it is measurable rather than asserted.** Across all
60 round-evaluations the rewards span $-1.320$ to $-0.238$, **a dynamic range of
1.082 --- 135x the 0.008 that separated §104's arms.** Working from the observed
between-seed spreads, the smallest difference this design could have called
significant at the project's $\ge2$ bar is about **0.041 on best-round, i.e.\ under
4% of the scenario's dynamic range.** An effect of any practical size would have been
seen. It was not.

Corroborating that the scenario is doing work: §97's reference points on it are
`max_pressure` $-0.640$ and `fixed_time` $-170.51$, and **both arms here beat
`max_pressure`** on best-round and mean while sitting far off the $0.0$ ceiling.
Neither ceiling nor floor.

### Standing and consequence

**Screen, not a confirmation --- 3 seeds**, per this project's own rule, and the rule
exists because five interventions here produced clean unanimous 3-seed results that
reversed at six. But it is a *powered* screen, which §104 was not, and all three
measures agree. Escalating to 6 seeds is the obvious next step and would upgrade it.

**Consequence for the paper:** the Limitations sentence conceding a failed measurement
can be replaced with a reported null. **`environments_dense` is 2 s yellow**, so this
is an internal comparison only and needs its own row in the provenance table.

**Consequence for the project:** this is the third independent line pointing at the
same conclusion --- §70's random-init control, §71's roster diversity under the
indexed readout, and now §108 under the corrected readout with verified power. Adding
training-topology diversity does not measurably improve cross-topology generalisation
here. **The §71 null was doubly uninterpretable** (indexed readout, plus the
holdout-leak of §95a); this one carries neither defect.

## 108b. §108 escalated to 6 seeds: CONFIRMED — training-topology diversity does not help

**2026-09-26.** Seeds 17/21/25 finished 2026-09-24 15:33, all six runs exit=0, every
run on `city_5_holdout` with `is_true_holdout=True`. Identical protocol to §108.

| measure | base (3 cities) | div (3 + 4 synthetic) | \|diff\|/SE | max over drop-one | div better |
|---|---:|---:|---:|---:|---|
| best round | $-0.283$ | $-0.297$ | **0.58** | 1.77 | 2/6 |
| final round | $-0.402$ | $-0.411$ | **0.20** | 1.30 | 2/6 |
| mean | $-0.417$ | $-0.470$ | **1.60** | **2.22** | **1/6** |

Per-seed best, base $\rightarrow$ div: s3 $-0.250\rightarrow-0.254$, s7
$-0.292\rightarrow-0.238$, s11 $-0.258\rightarrow-0.310$, s17 $-0.374\rightarrow-0.324$,
s21 $-0.250\rightarrow-0.358$, s25 $-0.276\rightarrow-0.300$.

### Verdict

**"Diversity helps" is confirmed null.** No measure favours it, at most 2 of 6 seeds
do on any measure, and at 6 seeds the direction has *stabilised* against it --- `div`
is nominally worse on all three measures, where at 3 seeds (§108) the direction was
inconsistent. Detectable effect ($2\times$SE) is 0.049 on best-round, 0.066 on mean
--- about 4.5--6% of the scenario's 1.082 dynamic range --- so any effect of
practical size would have shown.

**"Diversity hurts" is NOT established, and must not be claimed.** Mean reward is at
1.60. It crosses 2 in exactly one family of drop-one variants: removing **seed 17
from the base arm** (base's single worst seed, mean $-0.495$) gives 2.02 (dropped from
both arms) / 2.22 (base only). A result that exists only when one arm's worst seed is
removed is precisely the fragility the drop-one guard is there to catch. The honest
statement: *no benefit; a weak, non-robust hint of harm on mean reward that does not
reach threshold.*

**Plausible reading, untested:** the diverse roster adds four synthetic irregular
grids with 2--4-phase junctions to a holdout that is an 8-phase regular grid. More
training mass on geometry *unlike* the target could dilute rather than help. That
would predict harm scaling with how unlike the target the added cities are --- not
tested, and only worth testing if someone wants to claim harm.

### Consequences

- **Paper:** the diversity paragraph moves from "three seeds, a screen" to a
  six-seed confirmation, and its "direction is not consistent" sentence is now false
  and is replaced. Limitations drops the screen caveat and keeps the real scope
  limit: this tests *topological* diversity from synthetic grids, not demand-pattern
  diversity.
- **Claim ledger:** "training-topology diversity does not measurably improve
  cross-topology transfer" is now a **fully supported** claim, the first time in this
  project that question has had an interpretable answer (§71 was doubly
  uninterpretable, §104 saturated, §108 underpowered in seeds).

## 109. Rule-based references on the 3 s holdout: "beats max_pressure zero-shot" is now MEASURED at benchmark timing

**2026-09-26.** Every `max_pressure` / `fixed_time` holdout number in this study had been
measured on the **2 s** holdout. The paper's 3 s zero-shot block (`y3`, `rescofull`)
compared the readouts only against each other, and the claim ledger's "phase-relational
beats `max_pressure` zero-shot, 6 seeds × 5 configurations" was therefore **unmeasured at
the benchmark's own signal timing** for the two configurations that matter most externally.
`analyse/run_holdout_baselines.sh`: eval-only, same `HoldoutEvaluator`, 5 episodes, same
`eval_sumo_seed` as the RL arms, `--pad_to_true_holdout`.

Both runs resolved to `city_5_holdout` with `is_true_holdout=True`, no fallback warning.
`y3` and `rescofull` share the identical holdout (grid4x4 net, `grid4x4_1.rou.xml`, 3 s
yellow), so their references coincide, as they must.

| controller (3 s holdout) | reward | std over 5 ep. | mean wait | arrived / 1473 departed |
|---|---:|---:|---:|---:|
| `max_pressure` | $-0.380$ | 0.000 | 2.833 s | 1461 (99.2%) |
| `fixed_time` | $-2.730$ | 0.000 | 6.971 s | 1439 (97.7%) |

Against these, from the six raw `federated_history.json` files of each arm:

| arm | best | final | beats `max_pressure` | one-sample \|diff\|/SE (best / final) | final completion | final wait |
|---|---:|---:|---|---:|---:|---:|
| `rescofull` phase-relational | $-0.128$ | $-0.161$ | **6/6 best, 6/6 final** | 26.12 / 9.37 | 98.9% | 0.255 s |
| `y3` phase-relational | $-0.158$ | $-0.197$ | **6/6 best, 6/6 final** | 15.41 / 11.50 | 98.8% | 0.312 s |
| `rescofull` indexed | $-8525.72$ | $-8965.09$ | 0/6 | --- | **19.5%** | 1782.8 s |
| `y3` indexed | $-9411.88$ | $-9705.49$ | 0/6 | --- | **16.4%** | 1816.1 s |

**The ledger claim now holds at benchmark timing, cleanly:** every seed of both
benchmark-timed rosters beats `max_pressure`, at best *and* final round, **at matched
throughput** (98.9% vs 99.2% completion --- 5 vehicles) and with ~11x lower mean waiting
time. The |diff|/SE here is one-sample (the rule-based reference is deterministic, std 0
across episodes), so it measures seed spread only; the 6/6 count is the more robust
statement.

**New and worth putting in the paper:** the indexed readout's zero-shot failure is not
merely a bad reward, it is **gridlock** --- it completes only 16--20% of departed traffic,
with mean waiting times near 30 minutes. That completion number is what makes "four orders
of magnitude" physically interpretable.

Note: `fixed_time` gives exactly $-2.73$, the same value previously quoted for the 2 s
holdout. It replays the network's own signal program, whose yellow durations are fixed in
the `.net.xml` and not set by our `yellow_time`, so the yellow setting cannot affect it ---
consistent, not a bug.

## 105b. §105 escalated to 6 seeds: the fine-tune reversal is CONFIRMED

**2026-09-26.** Seeds 17/21/25 from the remaining §100 checkpoints (seed labels verified per
run from each `training.log` args dict). All 12 runs exit=0.

| arm | zero-shot | adapted | \|diff\|/SE | seeds improved | mean wait (zero-shot → adapted) |
|---|---:|---:|---:|---|---|
| 1 round | $-0.123$ | $-0.250$ | **4.44** | **0/6** | 0.29 s → 0.67 s (worse on 6/6) |
| 2 rounds | $-0.123$ | $-0.205$ | **3.75** | 1/6 | 0.29 s → 0.48 s |

Per seed (zero-shot → 1 round / 2 rounds): s3 $-0.12\rightarrow-0.31/-0.22$, s7
$-0.07\rightarrow-0.24/-0.23$, s11 $-0.12\rightarrow-0.21/-0.23$, s17
$-0.08\rightarrow-0.16/-0.20$, s21 $-0.14\rightarrow-0.30/-0.15$, s25
$-0.21\rightarrow-0.28/-0.20$.

**Confirmed: target adaptation on synthetic demand degrades the phase-relational policy.**
The screen's "0 of 6 runs improve" becomes 1 of 12 at six seeds --- seed 25's two-round run,
by $+0.02$, within noise --- and the statement in §105 that every individual round of every
two-round run sat below its baseline no longer holds for that seed. Both must be corrected
wherever cited.

**The exception is the most informative data point in the experiment.** Seed 25 has by far
the worst zero-shot start ($-0.21$). Across the six seeds of the 2-round arm, the correlation
between zero-shot reward and the change adaptation produces is **$r=-0.91$**: the worse the
starting policy, the less adaptation hurts, and at the worst start it helps slightly. This is
the deficit-recovery account of §105 --- adaptation helps in proportion to the deficit there
is to recover, which under the indexed readout was enormous and under the corrected readout
is nearly nil --- visible *within* one experiment rather than only across readouts. $n=6$ and
the 1-round arm shows it only weakly ($r=-0.36$), so: consistent with, not proof of.

### A latent bug found while extracting this, which did NOT contaminate the numbers

`finetune_on_holdout.py` derives its default `--checkpoint_dir` from the checkpoint's
basename --- `results/finetune_holdout_global_round_005` for **every** §105 run, since all
six checkpoints are named `global_round_005.pth`, while two runs executed concurrently. The
directory is read back only on the two-phase path (`phase2_rounds > 0`), which this
protocol never takes (`--phase1_rounds = --rounds`), and evaluation runs on the in-memory
model (`ParallelFederatedServer` calls `evaluator.evaluate(self.global_model)`). **So every
reported number stands; only the checkpoint artifacts and the `training.log` /
`federated_history.json` saved in that directory are clobbered and must not be used.** The
per-run stdout logs in `results/finetune_dose/` are separate and are what was parsed. The
synthetic route variants are also in a shared directory, but were generated on 2026-09-09,
before either batch, so both batches only read them. Fixed:
`analyse/run_finetune_dose.sh` now passes a per-run `--checkpoint_dir`.

## 109b. CORRECTION to §109: the max-pressure win is on WAITING, not on delay

**2026-09-27.** §110's trip-level measurement of the same six `rescofull` checkpoints on the
same 3 s holdout (every row through `eval_paper_metrics.run_episode`, re-derived by me from
the per-episode JSON) splits §109's claim by metric:

| metric (grid4x4 holdout, 3 s) | phase-relational (6 seeds) | `max_pressure` | seeds better |
|---|---:|---:|---|
| study reward (§109) | $-0.161$ final | $-0.380$ | 6/6 |
| waiting time, tripinfo | 18.8 s | 22.8 s | **6/6** |
| **average delay** | **41.4 ± 0.7 s** | **40.2 s** | **3/6** (z = 1.72, tie) |
| trip time | 153.4 s | 152.1 s | --- |
| completion | 98.8% | 99.2% | --- |

**"Beats `max_pressure` zero-shot at benchmark timing" holds for waiting time and the
waiting-based reward, and does NOT hold for average delay, where the two are tied.** Delay
(SUMO `timeLoss`) also counts time lost while moving slowly; the reward counts only
stopped vehicles, and the policy optimises what it is trained on. This matches §100b's
in-distribution picture (tie on Cologne delay).

The abstract sentence added on 2026-09-26 ("beats max pressure on every seed at matched
throughput") was an overclaim by omission --- no metric was named. Corrected in the paper
to "beats max pressure on waiting time on every seed at matched throughput, while tying
it on average delay", and the Results text now gives both numbers. **Rule going forward:
any "beats X" sentence names its metric.**

## 110. Braun (arXiv:2607.21831) on the RESCO-exact roster: his PPO loses to his own max-pressure, and to us — a screen

**2026-09-27.** Concurrent work cited in Related Work, run as code rather than cited as a
claim. His repo pinned at `ea47985` (no LICENSE: run from
`/home/deea/external/GNN-Traffic-Signal-Control-ea47985...`, nothing vendored). Adapters in
`baselines/braun/` (committed), results in `results/braun/` (gitignored). Run by a
delegated agent; headline numbers re-derived by me from the per-episode files.

**Measurement.** Every row, his and ours, goes through `eval_paper_metrics.run_episode`
exec'd verbatim plus SUMO tripinfo, with the same SUMO seeds (grid4x4 12345, cologne3 and
ingolstadt7 42). A 5 s `reset()/step()` shim drives his runtime unchanged, and it
reproduces his own `run_evaluation_episode` exactly (cologne3 synthfb s3: 106.94 / 144.43 /
2762). **Pipeline validation from our side: it reproduces the paper's `tab:indist` ---
phase-relational Cologne 21.4 / 58.9 s, Ingolstadt 35.3 / 79.2 s; `max_pressure` 22.36 /
60.15 / 2817 exactly as §103b.**

**Setup.**
- Two arms. `synthfb`: his synthesized phases, which is his method as published. `native`:
  RESCO's existing program.
- His synthesis loads RESCO nets. Two adaptations were needed. tlLogic ids are remapped
  from junction id to TLS id (5 TLS). Ingolstadt7/gneJ210 keeps RESCO's program, because
  his synthesizer leaves links 6–9 green in no phase: an atomic group with internal SUMO
  foes is dropped, and his docs say such junctions "must be inspected".
- Phases, synthesized vs existing: grid4x4 **17 vs 8**; arterial4x4 6 vs 5; cologne3
  4–6 vs 3–4; ingolstadt7 3–4 vs 2–3.
- His native settings: 10 s decisions (ours 5 s), 20 s minimum green, 3 s yellow,
  throughput reward, PPO, 10 workers.
- Budget: iteration 85 is **85× ours in simulated seconds**; iteration 1 is budget-matched.
- Initial occupancy and demand scaling were disabled. On RESCO route files both would have
  been silent no-ops or discarded vehicles.
- Inference: sampled (his protocol, 5 episodes) and greedy (1 episode).

**Results, iteration 85, 3 training seeds** (delay s / completion %):

| controller | grid4x4 (zero-shot) | cologne3 | ingolstadt7 |
|---|---|---|---|
| Braun synthfb, sampled | 293.0 ± 7.8 / 94.4 | 88.0 ± 8.9 / 96.9 | 89.0 ± 6.9 / 95.5 |
| Braun synthfb, greedy | 137.2 ± 24.7 / 96.3 | 112.4 ± 11.3 / 91.0 | 74.1 ± 12.0 / **49.5** |
| Braun native, sampled | 183.6 ± 14.9 / 96.3 | 47.8 ± 5.6 / 95.3 | 61.1 ± 2.1 / 96.9 |
| his max-pressure, synthfb | 79.2 / 98.4 | 67.7 / 96.7 | 42.4 / **44.1** (gridlock) |
| his max-pressure, native | 90.9 / 95.4 | 26.4 / 98.6 | 41.1 / 97.5 |
| **ours, phase-relational** | **41.4 ± 0.7 / 98.8** | **21.4 ± 0.4 / 91.2** | **35.3 ± 0.8 / 95.4** |
| our `max_pressure` | 40.2 / 99.2 | 22.4 / 98.6 | 26.6 / 88.5 |
| RESCO published | --- | IPPO 22.13, IDQN 23.99 | IDQN 31.19 |

**|Δ|/SE on delay, Braun synthfb sampled vs ours:** 32.1 (grid4x4), 7.45 (cologne3), 7.70
(ingolstadt7). The budget-matched iteration-1 checkpoint is worse still (318 s on grid4x4).

**What it establishes.**
1. **On this benchmark his learner is below his own max-pressure** on delay, in both action
   spaces, on every scenario, at 85× our budget. The gap to us is therefore not "a richer
   action space beats a fixed one."
2. **The synthesized action space is itself mixed.** It helps max-pressure on grid4x4 (79
   vs 91 s), hurts it on cologne3 (68 vs 26 s), and gridlocks it on ingolstadt7 (44%). His
   trained policy completes 95.5% there, so it at least learned to avoid that failure.
3. **This does NOT refute his paper**, and must not be quoted as "Braun is weak."
   - He reports throughput, which saturates near demand here: his policy completes 94–97%,
     on a par with the rule-based controllers, at 2–7× their delay.
   - His cities were built and pruned for his pipeline.
   - His sampled policy stayed near-uniform (normalized entropy ≈ 0.9; training reward
     0.09 → 0.13).
   - Quote it as: *on RESCO nets, in delay, under his native settings.*
4. **Survivorship cuts both ways (rule 1).** On cologne3, Braun synthfb completes *more*
   traffic than ours (96.9% vs 91.2%, |Δ|/SE 1.04, n.s.), so our delay win there is not
   free of the arrival caveat. Braun greedy often strands traffic, so low delay at low
   completion is not good.
5. **Not RESCO-comparable.** `synthfb` uses a different action space. The `native` rows
   keep RESCO's phases but not its timing (10 s decisions, 20 s minimum green). Our holdout
   rows include our standard comm dropout; his have none.

**Rigor and status.** Iteration-85 rows are 3 training seeds per arm: a screen. As of
2026-09-27 17:00, `synthfb` seeds 17, 21 and 25 have **finished (exit=0)** but are not yet
evaluated or aggregated. `native` seed 17 is training, with 21 and 25 queued (ETA ≈ 22:00).
To complete it: `baselines/braun/run_eval_braun.sh {grid4x4,cologne3,ingolstadt7}` then
`python3 baselines/braun/aggregate.py`. Both are skip-or-resume.

## 111. CORRECTION to §99: a 2 s yellow gives one extra second of green per change, not 50% more

**2026-09-27.** §99 (and the paper, twice) stated that at a 5 s action interval a 2 s
yellow leaves 3 s of usable green per phase change against 2 s at the benchmark's 3 s,
"50% more". **That ignored the minimum-green rule.** From
`sumo_rl/environment/traffic_signal.py::set_next_phase`: a decision is taken every
`delta_time` = 5 s; choosing the current phase keeps it green; a switch is honoured only if
`time_since_last_phase_change >= yellow_time + min_green`, otherwise the request is ignored.
No config sets `min_green`, so sumo-rl's default **5 s** applies (`sumo_rl/environment/env.py`).

Consequence: with decisions on 5 s boundaries the shortest phase lasts 10 s (a switch at t,
blocked at t+5, allowed at t+10) under both 2 s and 3 s yellow, carrying **8 s vs 7 s of
green**. The real difference is one second of lost time per phase change, about 14% at the
shortest phase and less for longer ones.

**What stands:** 2 s-yellow results still must not be set beside published 3 s numbers; the
direction of the effect (2 s is more permissive for every controller) is unchanged, and so
is every within-study comparison. **What is corrected:** the magnitude. Fixed in
`paper/main.tex` (setup section and artifact 4).

## 110b. Braun at SIX seeds: the comparison is confirmed, and stronger

**2026-09-27.** The queue finished 22:41 (all 12 runs exit=0). Iteration-85 checkpoints of
seeds 17/21/25 for both arms evaluated with `baselines/braun/run_eval_it85.sh` (same protocol:
sampled 5 episodes / greedy 1, SUMO seed 12345 grid4x4, 42 elsewhere); 0 errors. Table from
`baselines/braun/table_it85.py` (per-episode JSON, one pipeline), delay s / completion %:

| controller | grid4x4 (unseen) | cologne3 | ingolstadt7 |
|---|---|---|---|
| Braun, own phases, sampled (6) | 294.1 / 94.5 | 86.6 / 96.9 | 84.9 / 95.5 |
| Braun, own phases, greedy (6) | 135.2 / 96.3 | 99.7 / 91.3 | 68.8 / 51.3 |
| Braun, RESCO phases, sampled (6) | 188.2 / 96.3 | 59.5 / 93.3 | 66.8 / 96.5 |
| Braun, RESCO phases, greedy (6) | 271.0 / 39.9 | 152.1 / 72.2 | 47.1 / 70.0 |
| his max pressure, own phases | 79.2 / 98.4 | 67.7 / 96.7 | 42.4 / 44.1 |
| his max pressure, RESCO phases | 90.9 / 95.4 | 26.4 / 98.6 | 41.1 / 97.5 |
| **ours, phase-relational (6)** | **41.4 / 98.8** | **21.4 / 91.2** | **35.3 / 95.4** |

|Δ|/SE on delay vs ours: own phases 46.12 / 11.39 / 12.39; RESCO phases 14.63 / 5.81 / 8.87 (was
32.1 / 7.45 / 7.70 at three seeds). **§110's conclusions hold at six seeds**: ours beats his
method on delay everywhere, and his learned policy stays below his own max pressure. Caveats of
§110 unchanged (throughput is his metric; his own-phase arm is not RESCO-comparable; on cologne3
he completes more traffic than ours).

## 112. Unseen-network test of the trained checkpoints (launched 2026-09-30)

**Question.** Do the already trained `environments_rescofull` checkpoints transfer beyond the
one holdout (`grid4x4`) they were selected against? Evaluation only, no training.

**Networks** (`environments_unseen/`, RESCO evaluation window, 3 s yellow, otherwise the
rescofull holdout config). Overlap with the training networks was checked by traffic-light
ID and by position in the shared projection, since our vendored cologne3 had junctions renamed:

| network | signals | green phases | overlap with training |
|---|---:|---|---|
| `cologne1` | 1 | 6 | none, nearest cologne3 signal 685 m |
| `cologne8` | 8 | 2 to 6 | none, about 4.4 to 5.7 km from cologne3 |
| `ingolstadt21` | 21 | 2 to 6 | 7 coincide with ingolstadt7 signals, 14 new |
| `grid_{3x3,5x5,6x6}_drop20`, `grid_4x4_drop30` | varies | 2 to 4 | synthetic, never in rescofull training |
| `ingolstadt1` | 1 | 4 | **excluded**: its only signal is an ingolstadt7 training signal |

6-phase intersections exceed the training maximum (5), so the indexed head has untrained
rows there as well as the collision.

**Controllers.** The six §100 phase-relational checkpoints and the six indexed ones (final
round), max pressure, fixed time; 5 episodes, eval seed 12345; `baselines/braun/eval_ours.py`
(new `--config` option, otherwise unchanged) so every row uses the paper's trip pipeline.
Run: `bash analyse/run_unseen_eval.sh <network>...` (skip-or-resume). Caveat stated up front:
ingolstadt21 is only partly unseen and must be reported as such.

## 112b. Unseen-network results: transfer holds on 6 of 7 networks; ingolstadt21 and max pressure set the limits

**2026-09-30.** All 98 controller runs complete (82 via `analyse/run_unseen_parallel.sh`, all
rc=0; every result file has 5 episodes). Final-round §100 checkpoints, no selection on these
networks. `python analyse/unseen_table.py`. Delay s / completion % / tripinfo wait s; learned
rows are six-seed means:

| network | phase-relational | indexed | max pressure | fixed time |
|---|---|---|---|---|
| cologne1 (new) | 26.2 / 97.8 / 11.7 | 59.9 / 62.1 / 41.8 | **20.9** / 99.1 / 9.2 | 38.3 / 99.2 / 26.6 |
| cologne8 (new) | **27.5** / 98.2 / **9.5** | 89.6 / 62.4 / 69.0 | 27.8 / 98.0 / 14.4 | 49.2 / 97.5 / 31.4 |
| ingolstadt21 (14/21 new) | 130.7 / 77.6 / 76.6 | 200.7 / 38.8 / 157.4 | **86.0** / 89.0 / 48.2 | 137.1 / **93.8** / 94.4 |
| grid_3x3_drop20 | 42.5 / 97.6 / 24.5 | 195.7 / 11.3 / 186.4 | **39.8** / 97.8 / 25.3 | 93.9 / 96.3 / 75.4 |
| grid_4x4_drop30 | 53.0 / 96.9 / 29.5 | 185.2 / 12.3 / 172.7 | **45.8** / 97.1 / 28.2 | 116.7 / 94.8 / 93.9 |
| grid_5x5_drop20 | 54.6 / 96.6 / 29.3 | 288.4 / 8.5 / 275.1 | **46.3** / 96.8 / 28.3 | 148.5 / 93.8 / 123.4 |
| grid_6x6_drop20 | 62.1 / 96.0 / 32.7 | 293.6 / 7.4 / 277.0 | **44.9** / 96.2 / 25.1 | 178.8 / 92.3 / 149.0 |

**Findings.**
1. **Against the indexed readout, phase-relational wins on every network.** Completion is the
   clean measure: 96 to 98% against 7 to 62% on six networks (|Δ|/SE 2.4 to 87.1). The delay
   comparison (|Δ|/SE 2.0 to 4.4) understates it, because the indexed delay is over the few
   vehicles that arrive (e.g. cologne1 seed 25: 26.2 s delay at 7.4% completion).
2. **Against fixed time, lower delay on all seven networks.**
3. **Against max pressure the picture is mixed.** On **cologne8**, the most informative network
   (real, eight signals, fully unseen), phase-relational ties on delay (27.5 against 27.8,
   4/6 seeds lower), has lower waiting on 6/6 seeds (9.5 against 14.4 s) and equal completion;
   it is also very stable across seeds (delay 25.7 to 28.9, completion 98.2 to 98.3%). On
   cologne1 and the four grids max pressure has lower delay by 3 to 17 s at equal completion.
4. **ingolstadt21 is a real limitation.** All six seeds are weak (completion 70.6 to 85.3%,
   delay 109 to 154 s), so it is not an outlier seed. Max pressure (89.0%) and fixed time
   (93.8%) complete more trips. It is the largest and most loaded network (21 signals) and is
   only partly unseen, so this is a scale or demand limitation rather than a topology one;
   not investigated further yet.

**Standing.** Zero-shot transfer beyond grid4x4 is confirmed in the sense that matters most
here: the policy does not collapse on unseen real or synthetic networks (96 to 98% completion
on six of seven) and beats fixed time everywhere. It does **not** match max pressure on delay
in general, consistent with §109b. Do not generalise §109's grid4x4 waiting-time win to all
unseen networks; it holds on cologne8 and not on cologne1 or ingolstadt21.

## 113. One-episode fine-tune on the unseen real networks (launched 2026-09-30)

**Question.** §112b: on ingolstadt21 the zero-shot policy completes only 77.6% of trips. §105b
found fine-tuning *hurts* when the zero-shot policy is already near-optimal (grid4x4) and
hurts least where the deficit is largest ($r=-0.91$). ingolstadt21 has a real deficit, so the
deficit-recovery account predicts adaptation should help there and not on cologne8.

**Protocol.** Six §100 phase-relational checkpoints; exactly one training episode per network
(`--rounds 1 --local_episodes 1 --n_variants 1`) on SYNTHETIC randomTrips demand, never the
evaluation route file; then the 5-episode trip evaluation of §112. `analyse/run_unseen_finetune.sh`.

**Two fixes to `diagnostics/finetune_on_holdout.py` found while setting this up.**
1. *Empty training episodes on late-starting networks.* Synthetic trips depart in [0, 3600) but
   variant configs inherited the real `begin_time` (cologne 25200 s, ingolstadt 57600 s), so SUMO
   would have dropped every synthetic vehicle. Variants now start at 0. §105/§105b ran on
   grid4x4, which starts at 0, and are unaffected.
2. *Demand level.* The synthetic rate was a fixed 1470 veh/h tuned for grid4x4. New
   `--match_real_demand` sets it to the real window's departures: cologne1 2015, cologne8 2046,
   ingolstadt21 4281 veh/h. Default behaviour unchanged.

## 113b. BUG: finetune_on_holdout.py never evaluated on --holdout_config (affects §105/§105b provenance)

**2026-09-30.** Launching §113 printed "HOLDOUT TOPOLOGY LEAK ... Using 'city_2' as evaluation
city (compatibility fallback)". The script built its evaluator with
`make_holdout_evaluator("environments", ...)`, which ignores `--holdout_config`:

- when the checkpoint's action width fits the default roster's holdout (§105: width 8), it
  evaluated on `environments/city_5_holdout`: grid4x4, `grid4x4_1.rou.xml`, **2 s yellow**;
- otherwise (§113: ingolstadt21's width) it fell back to a *training* city of that roster.

**Consequence for §105/§105b.** Fine-tuning itself ran on the intended network at 3 s (training
variants are built from `--holdout_config`), but every reported zero-shot and adapted number was
evaluated on grid4x4 at **2 s** yellow, not on the rescofull 3 s holdout. Zero-shot and adapted
were measured identically, so the reversal is a valid internal comparison and stands; what was
wrong is the stated provenance ("evaluated at 3 s"). Paper corrected (Analysis text and
`tab:config` row now "3/2 s, no"). The §105 checkpoints cannot be re-evaluated: both batches
wrote into one shared directory (§105b). A clean re-run is possible with the fixed script.

**Fix.** The evaluator is now a `HoldoutEvaluator` built from `--holdout_config` (same
construction as `eval_ours.py --config`). §113 was stopped after about 20 minutes, before any
training, cleaned and relaunched with the fix; its table is evaluated separately with
`eval_ours.py` anyway.

## 113c. One-episode fine-tune on unseen real networks: helps where weak, hurts where strong — nothing significant

**2026-09-30.** All 18 runs (3 networks x 6 seeds) exit 0. `python analyse/unseen_ft_table.py`
-> `results/unseen_ft/summary.json`. Paired by seed against §112b's zero-shot result, same
`eval_ours.py` 5-episode protocol, 3 s yellow.

| network | metric | zero-shot | fine-tuned | \|diff\|/SE | seeds improved |
|---|---|---|---|---|---|
| cologne1 | delay s | 26.2 | 43.3 | 1.40 | 2/6 |
| cologne1 | completion | 97.8% | 93.2% | 0.82 | 3/6 |
| cologne1 | wait s | 11.7 | 25.6 | 1.40 | 2/6 |
| cologne8 | delay s | 27.5 | 28.2 | 0.71 | 3/6 |
| cologne8 | completion | 98.2% | 98.2% | 0.35 | 3/6 |
| cologne8 | wait s | 9.5 | 9.9 | 0.69 | 2/6 |
| ingolstadt21 | delay s | 130.7 | 119.2 | 1.37 | 5/6 |
| ingolstadt21 | completion | 77.6% | 82.2% | 1.05 | 4/6 |
| ingolstadt21 | wait s | 76.6 | 67.7 | 1.19 | 4/6 |

References (deterministic): max pressure 20.9/99.1%, 27.8/98.0%, 86.0/89.0%; fixed time
38.3/99.2%, 49.2/97.5%, 137.1/93.8%.

**Reading.** None reaches 2. Direction matches §105b's deficit-recovery ordering: helps on
ingolstadt21 (weakest zero-shot; delay down on 5/6 seeds), still well below max pressure and
fixed time on completion; neutral on cologne8; hurts on cologne1 (already near max pressure).
**cologne1's mean is dominated by one seed**: seed 7 collapses to 108.5 s / 63.0% completion;
the other five move -5 to +14 s with completion unchanged (~99.2%). ingolstadt21 seed 11 is the
reverse outlier (completion 71.8 -> 64.1%). One episode is a screen of adaptation, not a
dose-response.

**Run notes.** (1) cologne8 seeds 11 and 21 first failed with FileNotFoundError on the temporary
route file: concurrent seeds raced on generating the shared `generated_random_r2046` routes.
Rerun after the file existed; all generated route files verified intact. (2) Synthetic cologne8
realised 1902 veh/h after randomTrips' route validation dropped unroutable trips (target 2046);
cologne1 2015 and ingolstadt21 4281 as targeted. (3) `OMP_NUM_THREADS=1` etc. in the runner: without it
six jobs oversubscribed 12 cores (load 26).

**Paper.** `tab:unseen_ft` added after `tab:unseen` in `paper/main.tex` §VI-G (with a
`tab:config` row, internal only, 3 s) and as `tab:unseen_ft` in `paper/side.tex`; one sentence
linking it from the fine-tuning paragraph in Analysis.

## 113d. Fine-tune dose-response on ingolstadt21: 3 and 10 episodes (launched 2026-09-30)

**Question.** §113c: one episode moved ingolstadt21 in the right direction (delay 130.7 -> 119.2 s,
5/6 seeds; completion 77.6 -> 82.2%) but not significantly, and it stays far below max pressure
(86.0 s / 89.0%) and fixed time (137.1 s / 93.8%). Does more adaptation close the gap, plateau,
or reverse as on the grid4x4 holdout (§105b)?

**Protocol.** Same six phase-relational rescofull checkpoints, same synthetic route file
(`generated_random_r4281/ingolstadt21_random_0`, 4281 veh/h, never the evaluation routes), same
5-episode evaluation. The ONLY change from §113c is `--local_episodes E` with E in {3, 10}: one
round, so one learning rate (5e-5) throughout; epsilon decays over 30% of the E-episode burst
(`compute_eps_decay` scales with rounds x local_episodes). Paired by seed against §112b's
zero-shot and §113c's E=1.
`EPISODES=3 MAX_CONCURRENT=6 bash analyse/run_unseen_finetune.sh ingolstadt21`, then E=10;
outputs `results/unseen_ft_e{3,10}/ingolstadt21/`; table `python analyse/unseen_ft_table.py
--episodes E ingolstadt21`.

**Prediction (deficit recovery).** Gains continue with E, since the zero-shot deficit is large.
A reversal at E=10 would say synthetic-demand adaptation itself is the limit, not the dose.

**Caveat set in advance.** One route file repeated E times: E=10 may overfit that single demand
draw. If E=10 reverses, rerun with `--n_variants` > 1 before reading it as a dose effect.

## 113e. Dose-response result: more episodes do NOT help on ingolstadt21 — gain saturates after one

**2026-09-30.** All 12 runs exit 0, no evaluation fallback, eps_decay 140.7 (E=3) and 469.0
(E=10), exactly 3x and 10x §113c's 46.9. Six seeds, paired by seed against §112b's zero-shot.

| E (episodes) | delay s | completion | wait s | vs zero-shot, \|diff\|/SE (seeds improved) |
|---|---|---|---|---|
| 0 (zero-shot) | 130.7 | 77.6% | 76.6 | — |
| 1 (§113c) | 119.2 | 82.2% | 67.7 | delay 1.37 (5/6), compl 1.05 (4/6), wait 1.19 (4/6) |
| 3 | 135.8 | 83.4% | 81.6 | delay 0.31 (3/6), compl 1.46 (4/6), wait 0.39 (3/6) |
| 10 | 118.6 | 83.9% | 65.6 | delay 1.20 (5/6), **compl 2.11 (5/6)**, wait 1.42 (4/6) |
| max pressure | 86.0 | 89.0% | 48.2 | |
| fixed time | 137.1 | 93.8% | | |

**Between doses nothing differs:** E=10 vs E=1 is 0.06 (delay) / 0.41 (completion) / 0.26 (wait);
E=3 vs E=1 is 1.01 / 0.24 / 1.05. **Reading: fine-tuning buys about +5 points of completion and
up to ~12 s of delay once, and more episodes on the same demand add nothing.** E=3 is the noisiest
arm (delay sd 37.4 vs 15.1 and 20.5): two seeds reach max-pressure-level delay (seed 7: 84.1 s at
88.7% completion; seed 3: 90.6 s but 66.0%), three get worse than zero-shot. Variance, not a dose.

**The one |diff|/SE above 2** (E=10 completion vs zero-shot, 2.11) is one of nine
dose x metric tests and does not differ from E=1 — do not cite it alone as "ten episodes
significantly improves completion". Every arm stays below max pressure and fixed time on
completion and above max pressure on delay: **adaptation on synthetic demand does not close the
ingolstadt21 gap.** Caveat as set in advance: one route file repeated E times; `--n_variants` > 1
not tried. Paper and side: one sentence each after `tab:unseen_ft`, no new table.

## 114. TransferLight code check (2026-09-30): feasible as a baseline, but only the thesis version exists

Fine-tuning on ingolstadt21 closed by the user after §113e. Next target (user's call): the
TransferLight comparison the paper's Limitations admits is missing. Checked the code, no compute.

- **Paper** (arXiv:2412.09719, Schmidt, Dreyer, Hashimi, Stober; AAAI workshop MALTA): says "our
  open-sourced code" but gives no URL. **Official repo `johSchm/TransferLight` is EMPTY** — a
  106-byte README, created 2024-12-23, nothing else.
- **`franky3er/TransferLight`** (Frank Dreyer, the paper's 2nd author) = his MASTER'S THESIS code,
  last commit 2024-06-24 (`8833665482`). Complete: training, testing, domain-randomization
  generator, **released checkpoints** (`results/TransferLight-{DQN,A2C}-random/checkpoints/`,
  every 100 steps to 2100, plus `best.pt`; one training run each, so no seed variance), and CSV
  test results on arterial/cologne3/cologne8/ingolstadt7/random scenarios. **NO LICENSE** — same
  rule as Braun: download to `/home/deea/external/`, import through adapters, never copy into repo.
- **It is NOT the workshop paper's method.** The paper adds a log-distance reward, a hierarchical
  heterogeneous directed GNN and state-transition priors; the thesis has message passing on an
  intersection graph + domain randomization. Any comparison must be labelled "TransferLight, thesis
  implementation [Dreyer 2023]", and the thesis needs its own verified citation.
- **Action space is comparable to ours**: it keeps the network's own program — green phases =
  non-yellow, non-all-red phases of the tlLogic (`src/rl/environments.py` l.138-147,
  `src/sumo/net.py::get_phases`). Unlike Braun, no synthesized phase sets.
- **Timing differs**: 10 s action, 3 s yellow + 2 s all-red (`src/params.py`). Evaluate at its
  native timing and say so, as for Braun.
- **Environment**: py3.10, torch 1.13, pyg 2.1 (+scatter/sparse/cluster), SUMO/libsumo/traci
  1.15. Local: SUMO 1.27, torch 2.12, py3.13, no pyg — needs its own venv (like `bpy.sh`).
- **Overlap**: it trains only on random synthetic networks, so ALL RESCO scenarios are zero-shot
  for it — including cologne3/ingolstadt7, which are training cities for us. Clean zero-shot
  comparison points for both: grid4x4 holdout, cologne1, cologne8, ingolstadt21.

**Plan if approved:** (1) pin commit `8833665482` as a tarball in `/home/deea/external/`; (2) venv
with its pinned deps (CPU torch); (3) adapter that runs `best.pt` (DQN and A2C) on our scenario
configs and writes tripinfo -> `baselines/braun/trip_metrics.py` metrics; (4) optional: retrain
6 seeds with its own code for variance (2000 training steps each); (5) ask the authors for the
workshop-paper code (user action).

## 115. Turn-direction flags were corrupted in every learned run; fixed, 3 s results being re-run (2026-11-30)

**Found while drawing the paper's system figure from a recorded decision** (grid4x4, C1,
t=1895 s): phase descriptor feature 9 (`frac_right`) read 1.0 for phases that release only left
turns.

- **Cause.** `environments/federated_env.py::_infer_turn_direction` scanned EVERY string field
  of traci's `lane.getLinks()` tuple for a direction letter. The tuple is
  `(toLane, hasPrio, isOpen, hasFoe, via, STATE, DIRECTION, length)`, and the signal-state
  character shares letters with direction codes: `'r'` (red) was read as right, `'s'` (stop)
  as straight. Verified on grid4x4: lane `C2C1_2` (a pure left-turn lane, red at t=0) returned
  `is_left=is_right=True`.
- **Consequences.** (1) `is_right` was set for any lane with a red link at that tick, so it
  tracked signal state, not geometry; (2) phase features 7-9 were lane-level (all movements of a
  green lane), not the movements the phase releases; (3) the same flags enter `own_obs` lane
  features, so the **indexed head is affected too**. FRAP (movement pressure + union phase),
  max pressure, fixed time and Braun do not read these flags and are unaffected.
- **Fix.** Direction read by position (index 6) and canonicalized (`t`/`L` -> left, `R` ->
  right); phase features 7-9 now count the direction of each green LINK of the phase
  (`_link_direction`), lane flags remain lane-level but correct. Checked on all four rescofull
  networks: grid4x4 protected-left phases now read (0, 1, 0), through+right phases (0.5, 0, 0.5).
  60 existing tests pass.
- **Every learned number in the paper predates the fix.** Re-run, all skip-or-resume, driver
  `analyse/run_turnfix.sh` -> `results/turnfix/`: rescofull phase + indexed x 6 seeds (exact
  sec-100 flags incl. `--q_entropy_weight 0.05`, which the paper's settings table had wrongly
  attributed only to 2 s runs); trip-level eval on holdout, cologne3, ingolstadt7 and the seven
  unseen networks; y3 roster x 12; unseen fine-tune (1/3/10 ep.); holdout fine-tune dose; ensemble.
  2 s internal experiments (control, triple demand, 20-round budget, curriculum, diversity) are a
  second wave. The 41-intervention inventory cannot be re-run and stays historical (indexed head,
  pre-fix flags) -- say so in the paper.

**Result, stage 1 (2026-11-30 19:47): rescofull training re-run, 6 seeds x 2 heads, all exit 0.**
Test-network (grid4x4, 3 s) reward, mean +- SE over seeds:

| arm | best | final | final seeds better than max pressure (-0.380) |
|---|---:|---:|---:|
| phase, PRE-fix (sec 100) | -0.128 +- 0.011 | -0.161 +- 0.026 | 6/6 |
| **phase, fixed flags** | **-0.220 +- 0.024** | **-0.337 +- 0.068** | **4/6** |
| indexed, fixed flags | ~-8740 | ~-9340 | 0/6 (gridlock, unchanged) |

- **The headline survives**: indexed vs phase is still four orders of magnitude.
- **The fixed flags made the phase head WORSE** (final -0.337 vs -0.161, |diff|/SE 2.43). Against
  max pressure the final round is now a TIE (|diff|/SE 0.64, 4/6 seeds better); every seed's BEST
  round is still better than max pressure. The paper's "beats max pressure on reward on every seed,
  best and final" no longer holds for the final round.
- Hypothesis, UNTESTED: the buggy `is_right` flag was effectively "this lane has a red link now",
  i.e. per-lane current signal state, which the observation otherwise does not carry per lane. The
  correct flags removed that information. Testable by adding per-lane signal state as an explicit,
  correctly-computed feature.
- Trip-level evaluation (delay / waiting / completion) running; claims vs max pressure on delay and
  waiting time must wait for it.


### 115b. Last two re-run stages: curriculum and diversity (finished 2026-12-03 00:48)

All 30 runs exit 0 (drivers `analyse/run_pcft_phase6.sh`, `analyse/run_diversity.sh`; logs in
`results/turnfix/pcft_phase/`, `results/turnfix/diversity_dense/`; PCFT state in
`results/turnfix/pcft_runs/`). Every run evaluated on `city_5_holdout`, `is_true_holdout=True`.
Statistic: |diff|/SE with population std (project convention), 6 seeds (3 7 11 17 21 25).
The other stages' full numbers are in CLAUDE.md's §115 block and `paper/main.tex`.

**Curriculum (repeats §102 on fixed flags).** `environments_c1_4_6`, phase-relational, holdout reward:

| arm | mean best | mean final |
|---|---:|---:|
| plain FedAvg (8 rounds) | -0.161 | -0.191 |
| PCFT reverse | -0.260 | -0.610 |
| PCFT complexity (as proposed) | -1.066 | -1.133 |

| comparison | best | final | seeds (best/final) | drop-1 best | drop-1 final |
|---|---:|---:|---|---|---|
| FedAvg vs complexity | **3.42** | **3.40** | 6/6, 6/6 | 2.69..3.92 | 2.65..3.73 |
| FedAvg vs reverse | 2.25 | 2.35 | 5/6, 6/6 | **1.51**..2.82 | 1.77..2.69 |
| complexity vs reverse (the order) | **3.02** | 1.60 | reverse better 5/6, 4/6 | 2.27..3.57 | 0.90..2.09 |

Per-seed best: FedAvg -0.128 -0.096 -0.132 -0.260 -0.140 -0.212; complexity -0.498 -1.880
-1.652 -1.572 -0.294 -0.498; reverse -0.390 -0.190 -0.132 -0.200 -0.306 -0.344.

- **§102 still holds: PCFT does not help on the phase-relational head.** FedAvg beats the
  proposed order robustly. FedAvg vs reverse clears 2 but, unlike pre-fix (drop-1 floor 2.69), is
  now **single-seed sensitive** (floor 1.51) -- report it with that caveat.
- **Changed from pre-fix: the order is no longer a null.** Reverse order beats simplest-first on
  best round, robustly (3.02, drop-1 floor 2.27). Final round is not significant. So the
  curriculum's own ordering runs *against* the proposal.
- Paper sentence "the two strongest do not survive" is unchanged.

**Diversity (repeats §108b on fixed flags).** base = `environments_c1_4_6` (3 cities), div =
`environments_divwide` (3 + 4 synthetic), 10 rounds, eval on `environments_dense` (triple demand):

| measure | base | div | \|diff\|/SE | div better | drop-1 |
|---|---:|---:|---:|---|---|
| best round | -0.327 | -0.361 | 0.98 | 2/6 | 0.48..1.40 |
| final round | -340.6 | -0.669 | 1.10 | 2/6 | 0.19..1.12 |
| mean over rounds | -38.4 | -0.529 | 1.10 | 4/6 | 0.59..1.12 |

- **base seed 25 collapsed at rounds 9-10** (reward -232.4, then -2040.5; arrived 4362 -> 4321 ->
  4055 of ~4360). It alone drives base's final/mean averages. Excluding it: final -0.577 vs -0.613
  (0.19, div better 1/5), mean -0.531 vs -0.502 (0.59, 3/5). Headline measure is best round.
- **Null confirmed post-fix.** Detectable best-round effect (2 SE) 0.069 on the scenario's 1.082
  range. The pre-fix "nominally worse on all three measures" no longer applies (mean now favours
  div 4/6); "does not measurably help" is the claim.

**Paper:** both `% TODO(turnfix)` blocks filled (`paper/main.tex` §VII-A curriculum, §VII-B
diversity); compiles, 9 pages. **§115 re-run is complete.**

**Driver bug fixed:** `run_pcft_phase6.sh::pcft_done` read the hardcoded `results/pcft_runs`, not
`$RUNS`, so a relaunch with `RUNS=results/turnfix/pcft_runs` could have skipped jobs as "complete"
on the strength of the pre-fix runs. Did not trigger this time (all 12 PCFT logs show full
training). Now honours `$RUNS`.

## 116. Two OpenStreetMap city test networks: Cluj-Napoca and Timisoara (2026-12-08/09)

**Why:** the user's teacher asked for testing on new cities with different topologies. Built as
unseen test networks only (no training). Full detail, build commands and scripts:
`sumo_rl/nets/romania/README.md`; configs `environments_unseen/{cluj,timisoara}/config.yaml`.

**What:** main roads only (motorway..tertiary) of each centre from Overpass. Cluj = parallel
boulevards + cross streets (grid-like), 23 signals; Timisoara = ring boulevards + radials
(circular), 45 signals. Both 2-4 green phases, i.e. never wider than training (arterial4x4 = 5):
these test the representation, not the dead-row defect. Signal programs are netconvert guesses,
demand is synthetic (randomTrips, departures 0-3000 s so the last 10 min are empty, routes with
detour > 2x straight line dropped).

**Layout bugs found (user suspected them; confirmed by `netcheck.py`):**
1. Timisoara: 3 entries reached only 2/25 exits, 1 trap edge -> removed. Cluj: 1 U-turn-only stub.
2. netconvert left 129 (Timisoara) / 45 (Cluj) edges shorter than one car, many 0.2 m. One 4-lane
   0 m edge after a boulevard split jammed max pressure permanently: before the repair max pressure
   stranded 21-34% of vehicles at EVERY demand level (even 600 veh/h; queues waiting > 2000 s)
   while fixed time completed. Fixed by joining the end nodes of every such edge (`joinfix.py`;
   netconvert 1.27 segfaults on some join groups, those are skipped / split into pairs).
3. 26% (Cluj) / 13% (Timisoara) of random routes looped > 2x the straight-line distance (side
   streets removed) -> dropped.

**Calibration (1 episode, eval_ours.py):**

| network | dep. | max pressure | fixed time |
|---|---|---|---|
| Cluj (chosen, -p 0.7) | 3174 | 68.5 s, 100.0% | 147.9 s, 98.3% |
| Timisoara (chosen, -p 2.5) | 1047 | 73.4 s, 96.8% | 110.1 s, 100.0% |
| Timisoara -p 1.5 (rejected) | 1734 | 66.9 s, 92.8% | 113.4 s, 98.8% |

Both satisfy the scenario rule (mp functional, >= 95%; fixed time clearly worse). Timisoara mp still
leaves 3.2% unfinished, from one remaining jam inside `cluster_1978199620_1984971622`.

**Paper:** networks added to Setup (`tab:networks`, two rows), *Unseen* setting, `tab:config` row
(internal), rule-based reference in sec:unseen, limitation (guessed signals, synthetic traffic).
Learned results pending: `% TODO(romania)` in `paper/main.tex`.

**Next:** `bash analyse/run_romania_eval.sh` (12 final-round rf_phase/rf_idx checkpoints + mp + ft,
5 episodes, out `results/turnfix/eval/{cluj,timisoara}/`), then fill the TODO. Never compare these
numbers with RESCO or published results (synthetic signals and demand).

### 116b. Learned checkpoints on Cluj and Timisoara (finished 2026-12-09 ~08:00)

`analyse/run_romania_eval.sh`: 6 rf_phase + 6 rf_idx final-round checkpoints, 5 episodes, tripinfo
delay over arrived vehicles, completion against departures.

| | Cluj delay | Cluj compl. | Timisoara delay | Timisoara compl. |
|---|---|---|---|---|
| phase-relational (6 seeds) | 86.5 +- 3.8 | 100.0% | 59.0 +- 2.0 | 99.9% |
| indexed (6 seeds) | 215.5 +- 40.8 | 36.2 +- 5.6% | 256.9 +- 57.6 | 39.0 +- 7.4% |
| max pressure | 68.8 | 100.0% | 73.7 | 96.8% |
| fixed time | 148.2 | 98.3% | 110.4 | 100.0% |

- phase vs indexed completion: 11.35 (Cluj), 8.27 (Timisoara); indexed seeds 14-62%. Indexed fails
  although no signal is wider than training (as in sec 98's four-phase control).
- phase vs fixed time delay: 6/6 seeds lower in both (16.03, 26.14).
- phase vs max pressure: Cluj mp better (4.61, 0/6 seeds below mp, drop-1 3.70).
  **Timisoara: phase LOWER delay than mp (59.0 vs 73.7, 7.46, 6/6, drop-1 6.05) and higher completion.**
  Not claimed as beating max pressure in general: mp leaves 3.2% stuck at one merged junction of
  this network (cluster_1978199620_1984971622, residual layout artifact), signals and demand are
  synthetic. Paper says exactly this. Claim ledger unchanged: "comes close to max pressure" stays
  the general statement; Timisoara is a caveated exception.
- Paper updated (abstract sentence, sec:unseen "Result, cities", Answer, limitation); TODO(romania) removed.

### 116c. FRAP and Braun on Cluj and Timisoara; city figure (2026-12-12)

Driver `analyse/run_romania_baselines.sh` (no training on the cities). Six seeds each, 5 episodes.

| arm | Cluj delay | Cluj compl. | Timisoara delay | Timisoara compl. |
|---|---|---|---|---|
| phase-relational | 86.5 +- 3.8 | 100.0% | 59.0 +- 2.0 | 99.9% |
| FRAP (rescofull 5-round, AUTO tables) | 93.8 +- 4.6 | 94.4 +- 3.3% | 95.4 +- 8.9 | 81.9 +- 2.9% |
| Braun synthfb it85 (sampled) | 245.8 +- 13.9 | 64.4 +- 8.4% | 339.5 +- 29.6 | 68.0 +- 6.6% |
| Braun native it85 (sampled) | 207.5 +- 18.4 | 66.1 +- 10.0% | 262.7 +- 35.6 | 83.2 +- 4.1% |
| indexed | 215.5 +- 40.8 | 36.2 +- 5.6% | 256.9 +- 57.6 | 39.0 +- 7.4% |

- phase vs FRAP: **Cluj tie** (1.22 delay / 1.66 completion; 4 FRAP seeds >99%, 2 near 84%);
  Timisoara phase better (4.01 / 6.19; no FRAP seed above 93.1%).
- phase vs Braun: better on both measures in both cities and both phase sets (>= 3.40); no Braun
  seed reaches 99%.
- IPPO/IDQN: not runnable (per-network training, no transferable policy; published numbers only).

**FRAP adaptation (must be stated with any FRAP city number):** RESCO never authored movement
tables for these nets, so `diagnostics/build_frap_config_osm.py` derives them
(`configs/resco_frap/osm_cities.json`): link -> compass movement from lane headings (90-degree
sectors), phase -> the union pair it releases most. 130/175 phases contain a full pair, 43 only one
movement of a pair (mapped to the best-overlapping pair), 2 none (unselectable); 17 phases share a
pair with another phase of the same signal. Wiring: city cfg key `frap_config` ->
`MultiAgentFederatedWrapper(frap_config=...)` -> `MovementPressureExtractor(config_path=...)`;
`eval_ours.py --frap_config` and sets `movement_pressure` for FRAP heads on `--config` networks
(it did not before -- FRAP had never been run through `--config`). 60 FRAP tests pass.

**Braun adaptation:** `build_resco_scenarios.py cluj timisoara` (new CLI keys; feasibility in
`results/braun/feasibility_cluj_timisoara.json`). netconvert's joined TLS span several junctions;
Braun's builder writes one tlLogic per junction, so those (1 in Cluj, 3 in Timisoara) keep the net's
program, the same rule as synthfb's fallback. His runtime controls all 23 / 45 signals.

**Figure:** `fig:cities` (`diagrams/src/fig_cities.py` -> `paper/figures/fig_cities.pdf`), full
width, in Setup. Paper: "Result, cities, other learned methods" paragraph in sec:unseen, Answer
updated, `tab:config` Cities row names the figure. Still 10 pages.

## 116d. Heavy-demand city scenarios — all arms zero-shot (2026-12-13)

**Why.** At normal demand max pressure and the phase head both complete ~100% in Cluj, so the
city test may be too easy to separate methods. User asked for a heavy version of both cities.

**Calibration** (one episode, step-polled `delay`; same nets, `make_routes.py <city> <period>
3000 2.0 _heavy`; candidates deleted):

| city, period | departures | max pressure | fixed time | verdict |
|---|---|---|---|---|
| Cluj 0.5 | 4450 (1.4x) | 142.1 s / 98.9% | 210.4 s / 79.4% | **chosen** |
| Cluj 0.4 | ~5550 | 163.7 s / 71.1% | 182.3 s / 54.1% | gridlock-ish |
| Cluj 0.3 | ~7400 | 29.3% | 34.4% | gridlock |
| Timisoara 1.2 | 2164 (2.1x) | 60.4 s / 90.2% | 115.6 s / 100% | **chosen** |
| Timisoara 1.5 | ~1730 | 66.9 s / 92.8% | 113.4 s / 98.8% | |
| Timisoara 1.8 | ~1450 | 66.2 s / 99.2% | 110.1 s / 100% | too close to normal |

Rule: the heaviest level at which one rule-based controller still completes almost everything
and the other clearly does not. In Timisoara it is max pressure that drops (traced in §116e:
mostly a gridlock loop between three merged junctions, not the §116b junction).

**Results** (`python3 analyse/summarize_cities.py cluj_heavy timisoara_heavy`; 6 seeds x 5 ep,
`delay` field, completion vs departures; configs `environments_unseen/*_heavy`, evals
`results/turnfix/eval/*_heavy/`, Braun `results/braun/eval_cities/braun_*_heavy_*`):

| arm | Cluj heavy delay / compl | Timisoara heavy delay / compl |
|---|---|---|
| phase-relational | 193.2±7.3 / 92.4±2.5 (81.9–98.3) | 61.3±1.9 / 99.6±0.2 |
| indexed | 221.2±41.6 / 25.7±3.5 | 235.9±46.5 / 35.1±5.1 |
| FRAP (derived tables) | 202.4±18.0 / 74.4±3.1 | 93.5±4.4 / 77.1±4.3 |
| Braun synthfb | 274.5±6.7 / 50.0±8.1 | 347.6±34.9 / 65.8±6.6 |
| Braun native | 216.0±22.7 / 49.2±7.1 | 256.8±34.0 / 83.3±3.4 |
| max pressure | 142.1 / 98.9 | 60.4 / 90.2 |
| fixed time | 210.4 / 79.4 | 115.6 / 100.0 |

|Δ|/SE vs phase — Cluj heavy: mp delay 6.99, compl 2.58 (0/6 seeds below mp); ft compl 5.18,
delay 2.36 (5/6 lower); FRAP compl 4.56 (delay tie 0.48); Braun compl ≥5.01; indexed 15.57.
Timisoara heavy: mp delay tie (0.45, 2/6 below) but mp completes 90.2% vs 99.6% (38.66);
ft compl tie (1.44), delay 29.34; FRAP 5.19 / 6.79; Braun ≥4.85; indexed 12.65.

**Reading.** The learned-method ordering holds under heavy traffic (phase > FRAP > Braun >
indexed on completion, both cities). Cluj heavy is the head's **largest gap to max pressure**
in the study — reinforces "comes close, does not beat". Timisoara heavy: no delay win over mp
any more (tie), completion advantage only because mp strands 9.8% (traced in §116e: a gridlock
loop around one block between three merged junctions). Paper: tab:networks rows, setup sentence on heavy calibration, "Result,
cities, heavy traffic" paragraph, Answer, abstract clause, max-pressure limitation; fig:results
now 10 panels (bottom row ingolstadt7 + four city panels). Internal only.

## 116e. Where max pressure strands traffic in heavy Timișoara (2026-12-13)

**Why.** §116d/paper had said "again the merged junction" without tracing it. One traced
max-pressure episode (deterministic: all five eval episodes give 90.2%), same config and
seed as the eval; script wraps `eval_ours.py`, samples per-edge halting every 300 s and dumps
every vehicle still in the net at t=3600 (`diagnostics/trace_stranded.py`, usage in its
docstring).

**Result.** 213 unfinished = 203 in the net (all stopped, accumulated wait ≥1000 s) + 10 never
inserted. **They are not mainly at `cluster_1978199620_1984971622`** (only 19, inside its
interior). The main cause is a **circular gridlock**: a 160 m loop of six edges around one block
(`427621919#0 → 427621922#0 → 231455200#0 → 197172651#0 → 186906801#0 → 718867556`, lengths
44/11/21/9/63/12 m) passing three netconvert-merged signals
(`cluster_1976530827_…`, `cluster_1976530845_…`, `cluster_1976531023_…`). Each edge's queue waits
for the next; the loop holds 32 vehicles and **111 more are queued on edges that lead into it**
within three edges (e.g. `-427766421` 34, `427621916` 18, `186904972#0` 10). 143/213 = 67%.
Queues start growing ~1200–1800 s. ~~Max pressure releases vehicles into 9–12 m exit edges it
cannot see filling~~ — **this mechanism was a guess; §116f tests it and finds a different one.**

**Paper:** heavy-traffic paragraph now says two thirds of max pressure's unfinished trips are in
or behind one gridlocked 160 m loop around a block between three merged junctions.

## 116f. Heavy Timișoara: the gridlock mechanism, max pressure vs the phase head (2026-12-13)

**Question (user):** check exactly that §116e is what happens, max pressure vs our head.
**Tool:** `diagnostics/trace_gridlock.py` (wraps `eval_ours.py`; every 5 s: vehicles/halted on
the six loop edges, signal states of the three loop signals, network-wide count of green links
whose exit lane has no room for one more car ((n+1)·7.5 m > length); end-of-hour blocker detail
per stuck vehicle: leader, next signal, junction foes). `MP_VARIANT=guard` = max pressure in
which a movement into a full exit adds no pressure (the causal test). Same config and SUMO seed
as the eval; one episode each.

| controller | completion | loop halted @20/40/60 min | green into full exit, loop signals / other | signal A: green share of the loop approach, by 20-min third |
|---|---|---|---|---|
| max pressure | 90.2% | 14 / 31 / 32 | **13.2%** / 3.7% | 0.20 / 0.02 / **0.00** |
| max pressure + full-exit guard | 86.8% | 1 / 0 / 0 | 0.2% / 3.7% | 0.28 / 0.29 / 0.20 |
| phase head s3 | 100.0% | 1 / 1 / 0 | 0.4% / 3.8% | 0.44 / 0.43 / 0.34 |
| phase head s25 | 100.0% (95.1% in an earlier identical run) | 0 / 3 / 0 | 0.4% / 4.1% | 0.42 / 0.46 / 0.51 |
| phase head s7–s21 (first pass) | 100.0% | loop max 3–6 halted, empty at end | — | — |

**The mechanism (verified).** Signal A = `cluster_1976530827_…` (netconvert-merged). Its approach
`-427766421` (lane 1: 34 cars) exits into `718867556`, 11.7 m long, which holds one car; that car
is blocked behind a vehicle inside priority junction `1976530823`, entering loop edge
`427621919#0` (6 cars, waiting at signal B). Max pressure's pressure for that phase is ≈ 2×34 − 1
= 67 (the implementation counts the in-lane once per link) against ≈ 36 for the loop approach
`186906801#0` (21 cars): a one-car exit can never show high downstream occupancy, so the blocked
movement keeps the highest pressure and keeps the green. The loop approach's green share falls
0.20 → 0.02 → 0.00; its front cars wait at A's red with the `-427766421` cars as junction foes.
The cycle closes: `186906801#0` (red at A) ← `197172651#0` ← … ← `427621922#0` ← `427621919#0`
← `718867556` (blocked) ← A's held green. Teleport is off (`time_to_teleport -1`, RESCO
default), so it never clears. One link stays unexplained: the front cars of `427621922#0` stop at
its end with a green ahead, no leader and no junction foes reported.

**Causal test.** The full-exit guard removes the loop gridlock completely (loop empty, no trip
stranded on or behind it) — confirming the mechanism — but jams elsewhere (86.8%, delay 103.8 s),
so it is not a better controller. The phase head spreads A's green (34–51% to the loop approach
throughout) and gives green into a full exit at the loop signals 0.4% of the time vs 13.2%.

**Caveat on the phase head:** seed 25 gave 95.1% (15 stuck on the loop) in one run and 100% in an
identical rerun — the learned policy's eval is not bit-reproducible here, and it too can lock the
loop. Paper: heavy paragraph now says max pressure "holds the green on a queue whose one-car exit
is blocked" at the loop's merged junctions.

## Open questions / next steps

**RESTORED 2026-09-05: this section's own header was accidentally deleted by an earlier edit
this session (the numbered list below and every cross-reference to it elsewhere in this document
survived intact -- only the header line itself was lost). Re-added here, at the same position
relative to the still-intact numbered list, so the `#open-questions--next-steps` anchor (used at
the top of this document) resolves again.**

**NEW, 2026-09-05, queued per direct user request -- implement and validate in this exact order,
one at a time, before moving to the next:**

20. ~~Replay-buffer reset on detected lock-in.~~ **DONE, §78: null (|diff|/SE 0.30 best-round, 0.38
    mean).** Distinct from `--epsilon_reset_every` (§41/§42, also tested, also null) -- that resets
    *exploration*, this cleared the *replay buffer* itself when a lock-in is detected (reusing the
    existing std<50 5-episode screen, §49/§50), testing the specific hypothesis that a locked policy
    keeps generating self-reinforcing transitions that perpetuate the lock via TD-bootstrapping off
    increasingly homogeneous data. Mechanism verified firing correctly on real training; clearing
    the buffer just didn't change outcomes.
21. ~~SWA-style checkpoint averaging/ensembling at eval time.~~ **DONE, §79: real but not
    deployable -- conditional on volatility, not identifiable in advance.** The only eval-time-only
    lever tried in this document. On a volatile window, averaging/ensembling 5 consecutive round
    checkpoints reliably recovered near-best-checkpoint performance, confirmed at 30-episode rigor.
    On a stable window (different run/seed/architecture) it did nothing useful (SWA) or actively
    hurt (ensemble, worse than every individual member). Telling the two cases apart in advance
    needs the same per-round eval sweep that would let you just pick the best round directly, so
    the original "near-best without knowing which round" value proposition doesn't hold up.
22. ~~Potential-based reward shaping using `max_pressure`'s own formula.~~ **DONE, §80: CONFIRMED
    at 6-seed rigor -- |diff|/SE 2.53 (best-round), 2.49 (mean), 5/6 seeds favor it, 1 near-tie.**
    Unlike the ad hoc `--reward_shaping_wait_weight`/`--reward_shaping_stopped_weight` (§44,
    inconclusive single pilot, arbitrary weights), potential-based shaping (Ng, Harada & Russell
    1999) is mathematically guaranteed not to change the optimal policy -- injecting
    `max_pressure`'s exact pressure signal this way isolates a *learning-dynamics* effect from a
    *different-optimal-policy* effect. **The first item-2X training-time lever to confirm as a real,
    non-outlier-driven win** -- modest (~4-7.5% better, not close to closing the baseline gap) but
    genuine. `--potential_shaping_weight`/`--potential_shaping_gamma` in
    `experiments/federated_training.py`.
23. ~~Recurrent policy (LSTM/GRU over recent ticks).~~ **DONE, §81: inconclusive, not confirmed --
    |diff|/SE 1.63 (best-round), 1.98 (mean) at 6 seeds, 4/6 seeds favor it but 2/6 actively worse.**
    Every architecture tested in §73-76 (wider, deeper, more attention layers) was still a purely
    reactive function of one tick's snapshot -- a GRUCell-based hidden state (stored-state DRQN,
    `agents/recurrent_dqn.py`, `--algo recurrent`) gave the network actual temporal memory, a
    genuinely different axis (time, not space/capacity). Doesn't reliably help or hurt at this
    budget; costs real extra compute (a forward pass on every intersection every tick, no skip-on-
    explore shortcut). Closed as inconclusive, not a confirmed finding.
24. ~~Meta-learning aggregation (Reptile/MAML-style) instead of plain FedAvg.~~ **DONE, §83:
    confirmed null at 6-seed rigor, |diff|/SE 0.82 (best-round), 0.07 (mean) -- essentially zero
    effect.** Already implemented in this codebase (`--fedavg_blend`, the exact Reptile damped-
    update rule) and already tried once at §72 pilot C under a stale protocol; re-tested here under
    the current protocol and the null held up cleanly, not just deprioritized on a single old seed.
    The theory (fine-tuning is what works, §66-70, so optimize for fine-tune-ability directly) was
    sound but doesn't move this task's numbers.
25. ~~Evolution strategies (gradient-free policy optimization).~~ **DONE, §84: inconclusive, not a
    confirmed miss.** OpenAI-ES (`diagnostics/evolution_strategies.py`), no Q-values/TD-bootstrapping
    at all -- a population of policies perturbed and selected by total episode reward. First pilot
    (population=8, 5 generations, 1 seed) showed one generation genuinely beat random init (-6581 vs
    -8586, ~23% better) then relapsed -- the same "reachable but not retained" signature as §51-53's
    gradient-based training, interesting negative-space evidence the instability may be task-level
    rather than TD-learning-specific, but 8 individuals x 1 episode is genuinely under-powered by ES
    standards (published implementations use hundreds of episodes/generation) -- this screen can't
    tell "doesn't work" from "too small to see it work." Would need a substantially larger population
    to actually resolve.

**Why this order:** roughly cheapest/most diagnostic first, most novel/expensive last -- #20-22 are
each small, targeted code changes reusing existing infrastructure (the lock-in screen, the
evaluator, the reward-shaping wrapper) and answer a specific mechanistic question each; #23-24 are
real architecture/training-paradigm changes; #25 is close to a from-scratch reimplementation of the
training loop. Each gets implemented, smoke-tested, and validated (matching this session's own
now-hard-learned standard -- at least 3 seeds before trusting any result, given §73/§76's repeated
few-seed mirages) before moving to the next.

1. ~~**Run-to-run non-determinism (the big open one).**~~ **Resolved — see §5, confirmed with a
   real multi-seed run in §6.** Parallel workers were never seeded; fixed and verified
   deterministic 2026-08-04, then verified on a real 3-seed/20-round run: per-city training loss
   is now consistently well-behaved across seeds (§6). Runs from before the fix (everything in
   §3, and the `no_federation_vs_federated_comparison.md` A/B pair) should still be read as "one
   sample from an unseeded process," not as reproducible results.
1b. **New from §6: holdout-reward volatility persists even with the fix**, but the 2-city cheap
   roster used to test this has a scale mismatch (train on 3+7-intersection cities, eval on a
   16-intersection holdout) that's a plausible full explanation on its own. Before concluding
   there's a second, distinct instability source: rerun the same multi-seed check with a roster
   whose training cities are closer in scale to the holdout (e.g. swap in city_3 or city_7
   alongside city_4/city_6), or evaluate against a smaller holdout that's actually representative
   of what a 2-small-city model was trained for.
2. ~~**Validate the city_1 swap.**~~ **Done properly — see §7.** The `no_federation_vs_federated_comparison.md`
   run predated the seeding fix; §7's 3-seed/20-round run with the fix in place is the real
   answer: city_1's persistent-high-loss failure mode is gone, confirmed across 3 seeds.
2b. **Round-20-style reward regression — mechanism confirmed (weight deltas), but "clusters at
   16-18" was a small-sample artifact.** §12 found seed5's best round is round 5, not 16-19 —
   fix_on can swing to a near-optimal *or* a badly-degraded policy at any point in training, not
   specifically at "the end." The ~2.2-2.3x-faster-movement-on-specialized-rows mechanism (§11,
   still valid) explains the *volatility*, not a specific "always regresses near round 20" claim,
   which should be dropped.
3. ~~**Phase 1 masked-head ablation.**~~ **Done with 5 seeds — see §11 (3 seeds) then §12
   (correction with 2 more). Final result: ambiguous on mean reward** (not statistically
   distinguishable, |diff|/SE≈0.68), **with a real, mechanistically-understood volatility
   tradeoff**: masked-head aggregation usually reaches a better peak (better median best-round,
   4/5 seeds) but has a real chance of an outright failure fix_off never produces (seed4). Not a
   basis for "fix wins" in a paper claim — report as a genuine conditional/negative result per the
   plan's own guidance for this decision-gate outcome, rather than scaling to Phase 2 or running
   further seeds on this same question. `fix_on` seed4's specific failure (reward degrades over 20
   rounds despite healthy-looking local loss) is a new, separate open item — see below.
3b. ~~**`fix_on` seed4's failure mode.**~~ **Minimally reproduced and localized to federation
   itself — see §13.** `city_1` alone (same seed) is stable and near-optimal; `city_1`+`city_4` (2
   cities, the minimum possible federation) reproduces severe instability immediately, more
   violently than the original 3-city case. Confirms the cause is aggregation/client-drift, not
   something specific to `city_1`'s own training or to the particular 3-city combination. `city_1`
   +`city_4` is now the standing cheap test bed for any fix aimed at this (e.g. FedProx below).
4. ~~**FedProx proximal term.**~~ **Tested 2026-08-06 — negative result, see [§14](#14-fedprox-swept-across-mu-and-a-3rd-city-no-stabilizing-effect).**
   Swept mu in {0, 0.01, 0.03, 0.1} plus a 3-city generalization check; no stabilizing effect at
   any strength, mu=0.1 measurably worse. Not the fix.
   ~~**Dueling network head.**~~ **Tested 2026-08-06/07 — clean, generalizing win, see
   [§15](#15-dueling-network-head-the-first-intervention-that-actually-helps).** ~26-35% better
   mean reward, 5-8x better best round, on both the 2-city and 3-city rosters. The first
   intervention this session that's a structural win rather than a wash or tradeoff.
   ~~**Server-side momentum.**~~ **Tested 2026-08-06/07 — modest, mixed benefit, see
   [§16](#16-server-side-momentum-fedavgm-style-modest-mixed-benefit).** ~9-10% better mean on
   both rosters, but damps peaks along with crashes (worse best-round on 2-city). Weaker than
   dueling.
   ~~**Dueling + momentum combined.**~~ **Tested 2026-08-07/09 — net-negative, see
   [§18](#18-dueling--momentum-combined-net-negative-interaction-confirmed-on-both-rosters).**
   Dueling alone always beats dueling+momentum on mean and best round, on both rosters. A hard
   CLI check now blocks this combination (`experiments/federated_training.py`).
   ~~**n-step returns, pseudo-gradient clipping, EMA eval snapshot.**~~ **All tested 2026-08-09/10,
   alone and combined with dueling — see
   [§19](#19-three-more-new_ideeas-alone-and-combined-with-dueling-n-step-is-the-new-headline-result).**
   **`dueling+n_step` is the new best-known config** — a genuine synergy, #1 on mean and best
   round on both rosters, superseding "use dueling alone." gradclip and ema_eval (alone or with
   dueling) are unconvincing — gradclip's fixed threshold doesn't transfer across roster sizes,
   ema_eval only compresses reported variance without improving training (by design — it's
   eval-only). **Current recommendation: `--dueling --n_step 3`.**
5. ~~**`baseline_max_pressure`'s implausible numbers**~~ **Investigated — see
   [§24](#24-major-bug-found-while-starting-phase-2-the-fixed_time-rule-based-baseline-never-actually-ran-fixed-time-control--every-fixed_time-number-in-this-projects-historyis-invalid).**
   `max_pressure` itself was fine; `fixed_time` was the actually-broken one (three-layer
   attribute-forwarding + missing multi-agent guard bug), and fixing it revealed the DQN currently
   loses to both rule-based baselines on 7-city holdout. Bigger finding than the original flag.
6. ~~**Bring 7-city Phase 1 ablation from 2 to 5 seeds.**~~ **Done — see
   [§23](#23-7-city-phase-1-ablation-brought-to-5-seeds-the-fixs-mean-reward-benefit-doesnt-just-shrink-with-roster-size-it-vanishes--but-the-best-round-win-survives-at-every-scale-tested).**
   Mean-reward benefit is fully gone at 7-city (|diff|/SE=0.23); best-round win persists (gap 1722,
   fix-on still clearly better). All three roster sizes now have 5 seeds each — Phase 1 is
   complete, no more seeds needed on this question. (§22's `MAX_CONCURRENT=1` caution for 7-city
   turned out to be conservative — §23 ran this batch at `MAX_CONCURRENT=2` successfully, ~7h vs
   the ~12h sequential estimate.)
7. **NEW, most important open item: does the trained federated DQN actually beat simple rule-based
   control?** §24 found `fixed_time` (-2.73) and `max_pressure` (-0.34) both dramatically
   outperform the 7-city trained DQN (mean -6918.4, best-round -2182.0) on the same holdout city,
   once `fixed_time` was measuring real fixed-time control instead of a broken degenerate policy.
   This was invisible before today. Needs: (a) multi-seed rule-based baseline numbers (currently
   single-episode, deterministic, §24 flagged this as not yet done), (b) the same check on
   2-city/3-city rosters, (c) a decision on whether this blocks/reshapes Phase 2's strategy
   comparison — comparing aggregation strategies against each other is less interesting if none of
   them currently beat a simple heuristic. Don't scale up Phase 2 compute assuming the trained
   model is competitive until this is checked.
8. ~~**Is mean-pooling actively worse than no-neighbor-info, or was that one lucky/unlucky
   seed?**~~ **Resolved (as "it was one lucky/unlucky seed") — see
   [§31](#31-30s-5-seed-follow-up-the-single-seed-story-doesnt-replicate--no-clean-win-for-c-no-clean-loss-for-d-bcd-are-statistically-indistinguishable-from-each-other).**
   §30's one-seed finding was seed3-driven noise on both sides: D's catastrophic seed3 (best round
   -836.87) doesn't recur in seeds 1/2/4/5 (all between -19.58 and -49.87), and C's excellent seed3
   was its best of five, not typical. At 5 seeds, B/C/D are pairwise statistically indistinguishable
   on best-round (all |diff|/SE ≤ 0.73). Two real, narrower signals survived: C beats `fixed_time`
   on best-round (|diff|/SE=2.97) but not `max_pressure`; B is significantly *worse* than
   `max_pressure` on final-round (|diff|/SE=2.28). The code split (`--disable_head_fix` vs
   `--disable_neighbor_attention`, committed in `23c38c1`) is confirmed functionally real (C
   and D produce visibly different trajectories) — that part of §30 holds even though the
   attention-vs-pooling performance conclusion doesn't. Not run at 3-city/7-city — deprioritized,
   the 2-city signal is too weak to justify the compute right now.
9. **NEW from §32: weight-divergence/gradient-conflict is ruled out as the mechanism, not
   confirmed as it.** §28 flagged this as the priority diagnostic before trying more
   hyperparameters; run against 3 existing runs' checkpoints (`diagnostics/weight_divergence.py`,
   new and reusable). Neither cross-city cosine similarity nor weight-delta magnitude predicts a
   round's reward swing — correlations are weak and flip sign across runs, both whole-network and
   head-only. One real but non-predictive structural finding: the two cities' updates are
   persistently mildly opposed in the shared backbone (mean cos_sim -0.06 to -0.08, negative in
   16-18/19 rounds every run) but not in the output head (-0.02 to +0.05) — a constant background
   tension, not a crash signal. Since the obvious weight-space explanation is ruled out, the next
   candidate mechanisms are downstream of the weights: (a) small weight changes flipping the greedy
   action at a handful of pivotal intersections, amplified by SUMO's traffic dynamics into large
   queue swings, or (b) eval-episode/SUMO-seed noise being mistaken for policy regression in the
   first place.
   ~~(b)~~ **Rejected — see
   [§33](#33-32s-hypothesis-b-tested-and-rejected-the-crashes-are-real-reproducible-policy-failures-not-eval-noise--they-survive-6x-more-episodes-almost-unchanged).**
   Re-evaluated 3 checkpoints (1 "good" round, 2 "crashed" rounds) at 30 episodes instead of 5;
   both crashed rounds reproduced their bad reward almost exactly (round 20: -4089→-4095 mean,
   every one of 30 different SUMO seeds landing in the same narrow bad band). Genuine policy
   failures, not sampling noise.
   ~~(a)~~ **Refined and substantiated via Q-gap, not action-distribution diffing — see
   [§34](#34-33s-action-flip-hypothesis-a-tested-via-q-gap-crashed-rounds-show-a-genuinely-degenerate-near-seed-independent-policy--and-its-confidence-not-uncertainty-thats-the-signature-of-the-failure).**
   Crashed-round checkpoints show a genuinely degenerate policy (18/30 and 13/30 episodes producing
   byte-identical rewards across 30 *different* SUMO seeds), and `min_gap` correlates -0.884 with
   reward within the one checkpoint whose episodes span a real gap range — the network gets
   confidently locked into a bad repeating action, and rare low-confidence episodes are what let it
   escape. **New standing next step:** test whether softmax/stochastic action selection at
   eval/deployment time (instead of pure argmax) reliably breaks this lock-in — untested, needs a
   new evaluator policy branch (`federated/evaluator.py:132` currently hardcodes
   `explore=False`).
   **First direct test of the aggregation-vs-generic-instability question — see §48, corrected by
   [§49](#49-48s-5-seed-follow-up-and-a-correction-no-federation-training-does-show-the-same-confident-lock-in-as-federated-training-once-checked-properly--the-single-seed-read-was-an-artifact-of-trusting-a-5-episode-std-as-sufficient).**
   §48's single-seed pilot found no round with a training-time 5-episode std near the ~0.07-2 range
   federated crashed rounds show, tentatively reading that as evidence the lock-in was
   aggregation-specific. **§49 (5 seeds) reversed this**: a 30-episode `reeval_checkpoint.py` check
   on the lowest-std no-federation round found (5.64 at 5 episodes) landed on the exact same
   confident-lock-in signature as federated crashed rounds — 30 different SUMO seeds producing only
   two near-identical reward values. **The lock-in is not aggregation-specific** — independent,
   never-aggregated single-city DQN training shows it too, reframing §28's original question (it
   isn't "why does aggregation cause this," the lock-in looks like it predates aggregation
   entirely). ~~Still open: whether aggregation changes the lock-in's *frequency or severity* even
   though it isn't the root cause — not yet measured.~~ **Measured — see
   [§50](#50-49s-open-follow-up-answered-aggregation-does-not-measurably-change-the-confident-lock-ins-frequency--federated-and-no-federation-show-statistically-indistinguishable-lock-in-rates).**
   Matched, threshold-confirmed lock-in rate: federated 7/100 model-rounds (7.0%), no-federation
   12/200 model-rounds (6.0%), |diff|/SE = 0.34 — no statistically supportable difference.
   Aggregation neither causes nor measurably changes the frequency of this failure mode.
10. **NEW from §35: two concrete, cheap, literature-motivated experiments this project has never
    run.**
    (a) Train against `sumo_rl`'s built-in `pressure` reward instead of the default
    `diff-waiting-time` — PressLight/MPLight both train against pressure specifically because it's
    theoretically tied to throughput maximization (max-pressure control theory), and this project
    currently only uses pressure as a rule-based eval baseline, never as the training signal.
    ~~**In progress**~~ **Confound fixed and rerun — still doesn't beat `diff-waiting-time`, see
    [§37](#37-35s-experiment-a-pilot-result-pressure-reward-looks-worse-than-diff-waiting-time--but-reward_clip100-is-hardcoded-and-almost-certainly-destroys-most-of-pressures-signal)
    and
    [§38](#38-37s-fix-applied-pressure_norm-pilot-rerun-properly-scaled--still-doesnt-beat-diff-waiting-time-and-shows-the-same-degenerate-lock-in-signature-from-34).**
    §37's raw-`pressure` pilot was clip-saturated (confirmed empirically: 26% of ticks exceed the
    hardcoded `reward_clip=10.0` under random actions). Added `pressure_norm` (§38,
    `sumo_rl/environment/traffic_signal.py`, confirmed 0% clip-saturation) and reran — best round
    472.61s vs `diff-waiting-time`'s 3.20s, still two orders of magnitude worse, on one seed. Also
    surfaced an unplanned finding: 6/20 rounds show the same eval-episode-std~0 degenerate-lock-in
    signature §34 found in crashed `diff-waiting-time` rounds, suggesting that failure mode isn't
    specific to the default reward. Single seed only — not a settled verdict on pressure reward,
    would need the same multi-seed treatment as everything else here before trusting the direction.
    ~~(b)~~ **Tested — see
    [§36](#36-35s-experiment-b-softmax-eval-on-crashed-checkpoints-a-good-policy-is-reachable-from-the-exact-same-weights--pure-argmax-just-never-finds-it).**
    Softmax(Q/0.2) at eval time recovers near-optimal episodes (reward -36 to -104, on par with
    this doc's best results anywhere) from a checkpoint that pure argmax never once escaped in 30
    seeds — direct proof a good policy is reachable from the same weights. Not a clean win though:
    roughly a wash on mean reward (the non-escaped episodes get worse, not just neutral), so this
    is evidence of the mechanism, not yet a deployable fix. Next candidates, none tried: multi-
    sample-and-select at deployment, temperature annealing, or checking whether more training-time
    exploration (epsilon is ~0.05 by round 16-20) would let training itself find this branch
    instead of needing an eval-time patch.
11. **From the §36 discussion — two training-time (not eval-time) follow-ups on "would training
    with more exploration find the good branch on its own?"**
    ~~(a)~~ **Tested — a real but not uniform fix, see
    [§39](#39-item-11as-recovery-finetune-test-a-short-burst-of-reset-exploration-reliably-walks-locked-checkpoints-out-of-the-bad-regime--the-strongest-positive-result-in-this-document)
    and the relapse-risk follow-up,
    [§40](#40-relapse-risk-check-on-39s-recovery-durable-for-the-moderately-locked-checkpoint-not-durable-for-the-fully-locked-one--the-fix-isnt-uniform).**
    5-round recovery bursts (epsilon reset to 1.0, not `--resume`) reached a good round on both
    crashed checkpoints (§39). Extending to 15 rounds (§40) showed this only *durably* fixes the
    moderately-locked checkpoint (round 16: 9/10 good rounds in the back half, real convergence) —
    the fully-locked one (round 20, 0/30 escapes under pure argmax in §33) keeps relapsing through
    round 15, including a fresh crash to -4114.05 at round 14. Severity-dependent, not a universal
    one-shot cure.
    ~~(b)~~ **Cheap variant built and now fully tested (5/5 seeds) — clean null, not turning it on
    by default. Invasive variant still not worth building on this evidence.** `--epsilon_reset_every
    N` (periodic epsilon-greedy reset) tested first on the worst seed alone (§41: seed 5, no
    meaningful change) then across all 5 seeds of §21's validation set
    ([§42](#42-41-brought-to-all-5-seeds-epsilon_reset_every-5-is-a-clean-null-across-the-full-2-city-validation-not-just-the-worst-seed)):
    |diff|/SE = 0.07 (mean), 0.18 (best round) — both far below this project's ≥2 significance bar,
    mixed-sign per-seed deltas consistent with pure noise. Combined with §40's checkpoint-level
    result (durably fixes a moderately-locked case, doesn't durably fix a severely-locked one), the
    picture is now consistent and reasonably complete: exploration resets are a *targeted* tool for
    an already-detected locked/degenerate round, not a standing training-schedule improvement.
    Replacing epsilon-greedy with softmax(Q/T) as the exploration policy itself (needing a new code
    path in `agents/dqn.py`) remains untested, but §42's clean null on the cheaper variant makes it
    a lower-priority next spend than the still-open §28 aggregation-dynamics question.
12. ~~NEW, top priority from §43: the 2-city "best-round beats baselines" claim (§21, §29) does not
    survive a genuine holdout~~ **Resolved — see
    [§45](#45-43-brought-to-full-5-seed-rigor-2-city-plus-a-3-city-true-holdout-check-the-cleanest-most-statistically-overwhelming-result-in-this-entire-document).**
    (a) 5-seed 2-city confirmation: |diff|/SE = 5.05 (best-round), 13.79 (mean) vs `max_pressure` —
    the cleanest, most decisive result in this document, every seed's best round 3-4 orders of
    magnitude worse than either baseline. (b) 3-city pilot lands in the same range, doesn't change
    the picture. (c) correction notes added to §21, §29, §31. **At every roster size and every seed
    tested with a true holdout, the trained DQN loses decisively to both rule-based controllers.**
    Not yet done: 3-city multi-seed (low priority — nothing suggests it would tell a different
    story), and the B/C/D neighbor-attention conditions (§30/§31) haven't been re-run with
    `--pad_to_true_holdout` specifically, only flagged with a caveat.
13. **From §44: reward shaping's first pilot (7-city, `wait_weight=0.001`, 1 seed) looked worse
    than the unshaped baseline, not better — inconclusive (weight may just be too conservative),
    not a rejection.** Same degenerate-lock-in signature (§34/§38) showed up again under yet a
    third reward design. Worth a follow-up at a larger `wait_weight` (and/or `stopped_weight`)
    before concluding the idea doesn't work, but given §43's much bigger finding, probably lower
    priority than re-auditing existing claims and extending the true-holdout check to 3-city.
14. **NEW from §56: §55's z=2.71 lock-in-rate reduction for `--q_entropy_weight=0.05` is not
    reliable as reported — the std<50 screen has substantial false negatives on both the baseline
    and qew=0.05 arms.** A targeted near-threshold check (4 rounds per side) found 3/4 qew=0.05
    "clean" rounds and 4/4 baseline "clean" rounds were actually genuine confident lock-ins at
    30-episode rigor. Corrected minimum-bound counts (11/99 baseline, 3/100 qew=0.05) give z=2.24 —
    still above this project's bar, but a much weaker and less clean number, and only a *lower*
    bound since just 4 of each side's ~95-96 remaining non-flagged rounds were checked. **Not yet
    done: a full 30-episode recount of every non-flagged round on both sides** (~190 checkpoints,
    multi-hour batch) — the only way to get the real corrected rate and know whether the qew=0.05
    lock-in-reduction effect survives at all. Also from §56: phase-switch rate and dominant-action
    fraction on a non-locked checkpoint are essentially the same as `max_pressure`'s, ruling out
    switching behavior as the primary driver of the baseline gap — the open "what's the primary
    driver" question (§51) narrows further but is still unanswered.
15. **NEW from §57: reward-clip saturation ruled out (0.00% of ticks on the true holdout, even for
    a maximally-locked checkpoint) — the real failure is a small, persistent, whole-episode
    per-tick reward deficit (mean -0.899 vs `max_pressure`'s ~0.0000) that compounds toward the end
    of the episode (2.3x worse in the second half than the first) — and it's present essentially
    from round 1 of training, not something that grows in.** Three candidate mechanisms (lock-in
    §51, switching behavior §56, reward-clip saturation §57) are now ruled out as the primary
    driver. The open question has sharpened to: **why can't this architecture/observation design
    ever learn `max_pressure`-level moment-to-moment reactivity, at any point in training** — worth
    checking next whether the DQN's observation actually contains what `max_pressure` uses
    (approach/exit queue counts) with the fidelity `max_pressure` gets by computing its action
    directly from that signal, since the DQN only ever sees it indirectly through reward. This is
    the most promising concrete next step for the primary-driver search.
16. **NEW, top priority from §58/§59: the "trained DQN loses to baselines by 3-4 orders of
    magnitude" framing does not hold once training budget and evaluation protocol are matched to
    what RESCO's own published DQN numbers use — the single most important correction in this
    document, supersedes the framing (not the mechanism findings) of §43 onward.** A budget-matched
    (240 episodes vs. the standard 40), in-distribution (matching RESCO's own protocol, not the
    true-holdout generalization task), single-city (`environments_c4_only`, cologne3/Cologne
    Corridor, `--no_federation`) run reaches reward=-2.01/waiting_time=37.4s at its best checkpoint
    — 6.2x better than `fixed_time` (230.6s) and within 1.4x of `max_pressure` (27.3s), vs. RESCO's
    own published IDQN number for the identical scenario (8.5s) landing about 4.4x off. Round-to-
    round volatility (confident lock-in, §32-34/§51-53) is still fully present and unexplained, but
    the *ceiling* this run reaches is categorically different from anything in §43-§57's true-holdout
    numbers. **Single seed, single scenario, single budget point — needs 5-seed replication before
    trusting the magnitude, per this document's own standing pattern (§11→§12, §30→§31, §46→§47).**
    Next steps, in order: (a) 5-seed replication of this exact run, (b) the federated 2-city version
    at the same extended budget (does federation-with-adequate-budget also close most of the gap?),
    (c) revisit whether Phase 2 scaling should still be on hold given this changes why the baseline
    gap exists.
17. **NEW from §60/§61: item 16(b) done — the federated true-holdout gap improves significantly
    with more training budget (|diff|/SE 2.38 best-round, 2.43 mean) but stays enormous (~6700-
    17700x vs `max_pressure`), categorically unlike §59's near-total in-distribution closure.**
    Confirms the two comparisons this document has run (in-distribution vs. true-holdout) are not
    interchangeable — training budget was nearly the whole story in-distribution, but the
    cross-topology generalization penalty is real and budget-resistant on the true holdout. Not yet
    done: (a) ~~a robust 15+-episode re-evaluation of the standout checkpoint (seed3 round 50/59,
    launched, pending as of §61)~~ **done, see §61's own update**; (b) ~~the symmetric
    no-federation-at-63-rounds comparison~~ **done, see §64 — still no significant difference,
    |diff|/SE 1.78/1.43, extending §49/§50's finding to the new budget (3-seed, scoped down, see
    §60's addendum)**; (c) a real budget-vs-performance curve (more than the 2 points now available: round 20, round
    63) before trusting any extrapolation about how much more training would close the remaining
    true-holdout gap, or whether it's asymptoting well short of baseline performance.
18. **NEW from §62: the first intervention actually targeted at the true-holdout generalization gap
    (rather than training-instability symptoms) — added `max_pressure`'s exact input signal
    (outgoing-lane pressure/density, confirmed structurally absent from the DQN's observation, not
    just underused) to `own_obs`.** `own_dim` 115→117. Pilot launched matching §60/§61's exact
    protocol (seed 3, `environments_c1_4`, `--pad_to_true_holdout`, 63 rounds) for a clean
    before/after comparison against that seed's known result (best=-327.10). Result pending. Given
    this is a genuine architecture change (`own_dim` changed), no existing checkpoint can be resumed
    into it — every run from here trains fresh.
19. **NEW from §63: the pressure-feature pilot result is in — worse than baseline on this seed
    (best -3844 vs -327, mean(21-63) -5116 vs -2906), not better.** Single seed, and not a perfectly
    matched pair even at the same nominal seed (`own_dim` change shifts the whole downstream RNG
    stream — see §63 for why). Genuinely uncertain, not a confirmed refutation. **Not yet decided:
    whether to run multi-seed replication of this specific feature, or deprioritize it now in favor
    of the other discussed levers (clustered federation — code already exists, cheapest; few-shot
    calibration; wider/more diverse training roster) — open decision point for next session.**
