# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research pipeline for **federated reinforcement learning of a single shared traffic-signal
policy** across multiple SUMO-simulated cities (intersections of different topologies: 3x3/4x4
grids, RESCO cologne3/ingolstadt7/grid4x4/arterial4x4). One DQN architecture — a
foundation model — controls every intersection in every city; topology differences (3-way vs
5-way, missing neighbors, etc.) are expressed entirely through `action_mask` / `neighbor_mask`,
never through per-topology code paths. `PROJECT_FLOW.md` has a detailed module-by-module trace
of the `--parallel` execution path (call hierarchy, class responsibilities, data flow) — read it
before making non-trivial changes to the federated training path.

## Setup

Requires SUMO installed with `SUMO_HOME` set:

```bash
export SUMO_HOME=/usr/share/sumo
export PYTHONPATH="$SUMO_HOME/tools:$PYTHONPATH"
pip install .            # or: pip install .[rendering] for pyvirtualdisplay support
```

`bash setup_wsl.sh` does a one-time WSL/Ubuntu setup (apt SUMO packages + pip deps).

## Common commands

Federated training (parallel = one worker process per city, recommended):
```bash
python -m experiments.federated_training --parallel --rounds 10 --local_episodes 2 \
    --aggregation_strategy fedavg --lr 3e-4 --lr_decay 0.97 --min_lr 1e-5
```

Each run creates a timestamped directory under `results/run_<timestamp>/` with the global model
checkpoint and `federated_history.json`.

**Default way to run any multi-run experiment batch** (seed sweeps, flag ablations, cheap
validation matrices — the `environments_c1_4`/`environments_c1_4_6` style small-batch testing
used throughout `fidings/divergence_investigation.md`): `analyse/run_concurrent_batch.sh`, not a
one-off sequential script. Runs jobs with bounded concurrency (default 3 at a time) instead of
one-at-a-time — empirically CPU is not the bottleneck for a single run (each city worker uses
~13-15% of one core; SUMO/libsumo per-tick stepping is the real constraint), RAM is (~2.5-3.5GB
per run). See the script's header for usage and the `run_dir` PID-suffix fix in
`experiments/federated_training.py::main()` it depends on for concurrent launches to not collide.


## Architecture — gotchas only (the code documents the rest)

- `--parallel` (`federated/parallel_server.py`) is the real training path: one persistent worker
  process per city, warm SUMO env + replay buffer across rounds. `federated/server.py`
  (sequential) rebuilds every env every round — debugging only.
- One network serves every city: topology differences live only in `action_mask` /
  `neighbor_mask` (contract documented in `agents/networks.py`, built by
  `environments/federated_env.py::MultiAgentFederatedWrapper`). Never add per-topology code paths.

- `phase_feats (A_MAX, 10)` — per-candidate-phase descriptor from
  `environments/federated_env.py::PhaseFeatureExtractor` (pressure, queue, wait, occupancy, lane
  count, is-current, elapsed green, straight/left/right shares). Turn directions come from the
  link record's direction field via `_link_direction` (never the state char — §115 bug).
- Output heads: default = indexed (one row per phase number); `--phase_relational` = one shared
  scorer over `[h ‖ φ(k)]` (the paper's method); `--frap_head` = ported MPLight/FRAP baseline.

Paper headline command (§100/§115; `--q_entropy_weight` defaults to 0 so it must be passed):
```bash
python -m experiments.federated_training --parallel --pad_to_true_holdout --rounds 5 \
    --local_episodes 2 --eval_every 1 --eval_episodes 5 --lr 3e-4 --q_entropy_weight 0.05 \
    --aggregation_strategy fedavg --base_dir environments_rescofull --phase_relational --seed 3
```

### City configs and the holdout
Each city is a directory under `environments/` (`city_1` … `city_7`, `city_5_holdout`) holding a
`config.yaml` that points at a SUMO `.net.xml`/`.rou.xml` pair under `sumo_rl/nets/` plus
sim params (`delta_time`, `num_seconds`, `k_max`, `max_hops`, `use_libsumo`, ...).
`city_5_holdout` is auto-excluded from training and reserved for `HoldoutEvaluator` **only when its
action space (width 8) fits within the roster's global `action_dim`** — `make_holdout_evaluator`
(`experiments/federated_training.py`) silently falls back to the first compatible *training* city
otherwise (logged as `"Using '<city>' as evaluation city ... (compatibility fallback)"`). Confirmed
2026-08-13 (`fidings/divergence_investigation.md` §25) that every 2-city (`environments_c1_4`) run
in this project has actually been evaluating on `city_1`, one of its own two training cities, not a
true holdout — check the run's log for that warning before trusting any "generalizes to unseen
city" framing on a reduced roster; the 7-city (`environments`) roster does use the real holdout.
`environments_phase0/` and `environments_city1/` are alternate rosters made of symlinks back into
`environments/*` (selected via `--base_dir`) — used to scope which cities a given experiment run
sees, not separate environment implementations. `configs/default.yaml` holds the historical
default hyperparameters (rounds/lr/batch_size); most of these are now overridden via CLI flags in
`experiments/federated_training.py`.

## Research plan status

`PROJECT_NEXT_STEPS.md` is the phased plan; `fidings/` holds dated write-ups — read the latest
one before trusting any past run's numbers. The 2026-08-02 Phase-0 audit (what is already
implemented; the seed-42 run-to-run non-determinism) is in `fidings/project_history.md`.

## RESUME HERE (as of 2026-12-09 — check this is still current before trusting it)

Everything is committed and pushed to `origin/next_phases`; `git pull` first. **Nothing is
running. The §115 re-run is complete** — every stage, including curriculum and diversity
(finished 2026-12-03, written up in fidings §115b and in `paper/main.tex`; no
`% TODO(turnfix)` remains).

### City test networks (§116/§116b, 2026-12-09) — done, in the paper

The teacher asked for new cities. Cluj-Napoca (grid-like, 23 signals) and Timișoara
(ring/radial, 45 signals) built from OpenStreetMap main roads: `sumo_rl/nets/romania/`
(README has build steps, layout repairs, calibration), configs `environments_unseen/{cluj,timisoara}/`,
driver `analyse/run_romania_eval.sh`, results `results/turnfix/eval/{cluj,timisoara}/`. Signals
are netconvert guesses, demand is synthetic → *internal only*, never set against RESCO. Max 4
phases, so no untrained rows. Phase-relational 100.0%/99.9% completion vs indexed 36.2%/39.0%
(11.35/8.27); 42%/47% lower delay than fixed time (6/6). Max pressure: better in Cluj (68.8 vs
86.5 s, 4.61); **in Timișoara the head has LOWER delay than max pressure (59.0 vs 73.7 s, 7.46,
6/6, drop-1 6.05) and higher completion (99.9 vs 96.8%)** — but mp strands 3.2% at a
netconvert-merged junction (`cluster_1978199620_1984971622`). Lesson: OSM→SUMO nets need
`netcheck.py` (reachability, traps, sub-car-length edges) before calibration; a 0 m edge
made the first Timișoara build jam max pressure at every demand level.
**§116d (2026-12-13):** heavy versions (`environments_unseen/{cluj,timisoara}_heavy`, 4450 /
2164 departures). Phase-relational 92.4% / 99.6% completion vs indexed 26% / 35%, FRAP 74% /
77%, Braun ≤83%. **Cluj heavy is the head's largest gap to max pressure (193 vs 142 s, 92.4 vs
98.9%, 6.99)**; Timișoara heavy delay ties mp (61.3 vs 60.4, 0.45), mp completes only 90.2%
(§116e: 67% of its unfinished trips are in/behind a 160 m gridlock loop around one block
between three netconvert-merged signals — not the §116b junction; §116f: verified cause = mp holds green
on a 34-car queue whose 11.7 m exit is blocked — a one-car exit keeps pressure highest; a full-exit
guard removes the loop jam; phase head 5/6 seeds keep it clear, s25 not reproducible 95–100%). Paper city numbers use the `delay` field (Timișoara normal 58.7 vs 73.4 s,
7.45); the 59.0/73.7 figures below are tripinfo `ti_delay`. `fig:results` is now 10 panels.
**§116c (2026-12-12):** FRAP and Braun also run zero-shot on both cities
(`analyse/run_romania_baselines.sh`), figure `fig:cities` in the paper. Phase beats Braun in both
cities (both phase sets, ≥3.40) and FRAP in Timișoara (81.9% vs 99.9%, 6.19); **Cluj vs FRAP is a
tie** (1.22/1.66). FRAP's city tables are DERIVED automatically
(`diagnostics/build_frap_config_osm.py`, `configs/resco_frap/osm_cities.json`) — always say so
beside a FRAP city number. IPPO/IDQN cannot be run on new networks (per-network training).

### THE TURN-FLAG FIX (§115) — every learned number before 2026-11-30 is superseded

`_infer_turn_direction` read the link's signal-state char as a direction (`'r'` = red → right
turn), corrupting φ features 8–10 and the own-lane turn flags of BOTH heads. Fixed in
`057bde0`. All learned results were re-run under `results/turnfix/` (drivers
`analyse/run_turnfix.sh`, `analyse/run_turnfix_wave2.sh`; markers in
`results/turnfix/markers/`, trip evals in `results/turnfix/eval/<scenario>/`). FRAP was not
re-run (its input is movement pressure + current phase only). The 41 pre-phase interventions
(`tab:inventory`) were not re-run and are reported as recorded. **Where the historical tables
further down disagree with this block, this block wins.**

- **Hold:** headline vs indexed (grid4x4 98.7% vs 21% completion; 18.7–67.8 SE across five
  settings, 6/6); §98 dead-rows control (indexed −9450 four-phase vs −9187 grid4x4, 0.40);
  budget (indexed still 4 orders behind at 20 rounds, 10.24/15.53); phase beats FRAP best-round
  6/6 (2.68), final tie (1.38); Braun 2.2–6.1x lower delay, every seed; cologne3 delay 21.7 s
  ≈ RESCO IPPO/IDQN (22.1/24.0) at 94.9% completion.
- **Lost:** any win over `max_pressure`. grid4x4 delay 47.9 vs 40.2 s (3.81, 0/6), waiting
  tied (24.0 vs 22.8, 0.87); reward best-round better 6/6 but final tie (−0.337 vs −0.380,
  0.64). cologne1/cologne8: mp lower delay too (1.95/2.52). **Say "comes close to max
  pressure", never "beats".**
- **Curriculum / diversity (§115b):** PCFT still does not help (FedAvg beats the proposed
  order 3.42/3.40, 6/6; beats reverse 2.25/2.35 but drop-1 floor 1.51). The order is no longer a
  null: reverse beats simplest-first on best round (3.02, robust), i.e. against the proposal.
  Diversity still a null (best round 0.98; base seed 25 collapsed at the last two rounds, so
  final/mean averages are unusable — quote best round).
- **Changed:** fine-tuning on the test network no longer *reverses* — it is a null (−0.317 →
  −0.282, 0.65; r=−0.97, deficit recovery); unseen-network fine-tune and dose: all ≤1.89 SE.
  Ensemble vote no longer matches its best member (−0.24 vs member mean −0.317, 1.43). SWA
  still collapses (−2.16). ingolstadt21 still the failure case (136.2 s at 82.0%).
- **Open hypothesis, untested:** the bug set a lane's "right" flag whenever it had a red link,
  i.e. it leaked per-lane signal state, which may be why the phase head was *better* before the
  fix (final −0.161 vs −0.337, 2.43). Testing it means adding a proper "red now" feature and one
  more 6-seed training (~5 h). Optional; the user did not want further re-runs unprompted.

### Braun 2026 — concurrent work (§110, §110b)

Braun, arXiv:2607.21831 (July 2026): same structural commitment as `--phase_relational`, reached
independently; cited and distinguished in Related Work. **His code (pinned `ea47985`, under
`/home/deea/external/GNN-Traffic-Signal-Control-ea47985...`) has no LICENSE file — never copy it
into this repo**; adapters in `baselines/braun/` import from that path. Arms and evaluation
paths: `paper/CLAUDE.md`.

### THE HEADLINE, in one paragraph (post-fix)

The action representation is the binding constraint on cross-topology generalization.
`--phase_relational` (a phase-relational read-out whose phase features are computed from the
simulator) beats a positionally-indexed head by four orders of magnitude zero-shot on an unseen
topology, **at 6 seeds on five configurations**, and beats it in-distribution too. It comes
close to `max_pressure` but does not beat it (lower delay for mp on every unseen RESCO
network), and it is not a novel architecture — see the claim ledger.

Pre-fix results table (2026-09-09 → 09-16, superseded by §115): `fidings/project_history.md`.

### The claim ledger — what can and cannot be said

**CAN claim (fully supported, post-fix):** the action representation is the binding constraint
(§98's dead-rows control: indexed still gridlocks with every usable row fully trained); the gap
to the indexed head holds on five configurations at 6 seeds, in-distribution too, and survives
4x budget (§103/§115); FRAP also transfers (independent confirmation); phase-relational beats
fixed time on the unseen Cologne networks (30–34% lower delay) and on the Cluj/Timișoara city
networks (42/47%, 6/6, completion 100/99.9% vs indexed 36/39%); has 2.2–6.1x lower delay than
Braun 2026's released code (not RESCO-comparable for his synthesized-phase arm); is far more
stable across seeds (cologne3 per-seed delay 19.9–23.4 vs indexed 29.5–188.5); the two
strongest pre-phase interventions (curriculum, fine-tuning) do not survive on the new head
(both confirmed post-fix); seven evaluation/implementation errors, each of which
produced a plausible wrong number (§25, §95a, §95b, §99, §100b, §101b, §115).

**CAN claim with the caveat in the same sentence:** "we require no per-intersection configuration
where the closest prior art does" — this is a **capability** claim; §103's best-round win over FRAP
is the parity evidence, but §103's final-round comparison does **not** clear the bar.
**Timișoara (§116b): lower delay than max pressure (59.0 vs 73.7 s, 7.46, 6/6)** — only with, in
the same sentence, "max pressure strands 3.2% at a netconvert-merged junction; signals and demand
are synthetic". It is a caveated exception, **not** "beats max pressure"; the general statement
stays "comes close".

**CANNOT claim:** better than SOTA; a novel architecture (FRAP 2019, AttendLight 2020); novel
zero-shot transfer (MuJAM 2022, TransferLight Dec 2024); novel federated TSC or clustered
aggregation (HFRL 2025); PCFT as a contribution (ICCV 2023 owns client curricula, and §102 shows it
hurts); **beating `max_pressure` in general** (post-fix: comes close only; the one exception is
caveated Timișoara above);
that the ensemble beats its members (post-fix 1.43); any absolute Ingolstadt number without
§101b's missing-phase disclosure.

### Three rules that must survive

1. **Never report trip time or delay without `arrived` beside it.** `eval_paper_metrics.py`
   computes both over ARRIVED vehicles only, so stranding traffic *improves* them. This produced a
   wrong headline once already (§100b).
2. **A citation written from memory is a draft, not a reference.** §107 caught
   `TransferLight` attributed to an author who does not exist, `hfrl` with no authors
   at all, and two more with wrong author order — all written from memory in one
   pass. Verify authors and venue against the source before a bibliography is done,
   and drop volume/issue numbers you cannot verify rather than guessing.
3. **Never quote a number from `environments_c1_4_6` against RESCO.** That roster still carries
   §99's three mismatches. Only `environments_rescofull` is RESCO-exact. This is the error that
   retracted §59.

### New this stretch, and reusable

- **`--frap_head`** — MPLight's FRAP ported from RESCO's source as a baseline arm, with its
  competition mask asserted equal to their `build_comp_mask` verbatim. 60 tests.
- **`/priorart` skill** — the claim-level counterpart to `/benchmark`. Would have saved a week.
- `/lever`, `/launch`, `/runstatus` extended with this session's bugs (see their own docs).
- `environments_divwide`, `environments_wide_clean` — leak-free diversity rosters.
- `analyse/`: `run_resco_validation.sh`, `run_diversity.sh`, `run_rescofull_frap.sh`,
  `run_budget_sensitivity.sh`, `run_pcft_phase6.sh` — all skip-or-resume, safe to stop and relaunch.
  `OUT`/`RUNS`/`CKMAP`/`ARMS` env overrides were added for §115.
- `analyse/run_turnfix.sh` + `run_turnfix_wave2.sh` — the §115 re-run. They run concurrently:
  global `pgrep`-based throttles (eval 10, train 5) plus a RAM guard (`MIN_FREE_GB=6`). Lesson:
  sequential stage gates left the 12-thread / 23 GB machine half idle for hours — chain only
  stages that actually depend on each other. Also: `pkill -f "^bash analyse/run_turnfix.sh"`
  kills the driver's job subshells too (same cmdline), so their done-flags never get written.

### THE PAPER — `paper/main.tex` is the current deliverable

Complete IEEEtran draft, 10 pages (since §116's city networks), post-fix numbers throughout. **Do not start a new paper file —
extend this one.** **Every new result must be placed in the Settings paragraph's provenance groups (benchmark / no published counterpart / 2 s internal) — `tab:config` was removed 2026-12-13.** Structure, figures,
writing style and the 2s-yellow decision: `paper/CLAUDE.md` (loads when working under `paper/`).

### NEXT, in priority order

1. **Optional, user's call:** test the red-signal hypothesis (§115 block above) — a proper
   per-lane "red now" feature, one 6-seed training of the phase head. Do not launch unasked.
2. **The paper needs no other compute.** §101's positioning stands: mechanism +
   evaluation-artifacts paper, phase-relational as constructive validation, not a performance
   claim. Do NOT chase TransferLight or max pressure.
3. Open and untested: why phase-relational beats FRAP (§103 suggests *stability*); §103b's
   pressure-coverage hypothesis is supported but unproven. Ensemble replication on a disjoint
   seed group (§93/§106) has never been run.

---

---

## Strategic context (2026-08-27/29)

Verdict on record: the project is not garbage — **do not start over in a new repo**; the paper is a
mechanism + evaluation-artifacts paper. Full reasoning and the clustered-federation stopping rule:
`fidings/project_history.md`.
