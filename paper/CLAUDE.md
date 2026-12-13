# paper/ — guidance for working on the paper

Moved here from the root CLAUDE.md on 2026-12-08 (loads only when working under `paper/`).
The root file's claim ledger and three rules still apply.

### Braun 2026 — concurrent work, compared at six seeds (§110, §110b)

**Braun, "A graph-based control interface for traffic signals on heterogeneous road
networks," arXiv:2607.21831, July 2026.** A shared graph network scores individual movements;
each junction converts them into its own legal phase set, so parameter shapes are independent
of junction action count — the same structural commitment as `--phase_relational`, reached
independently, two months earlier. It does not scoop the contribution (different learner and
construction, **no counterpart to §98's dead-row control**), but omitting it would look
negligent; cited and distinguished in Related Work. Its sensitivity to signal coverage
corroborates §103b's coverage account for FRAP. Also cited: X-Light (IJCAI 2024).

Braun's code is pinned at `ea47985`, downloaded to
`/home/deea/external/GNN-Traffic-Signal-Control-ea47985...` — **it has no LICENSE file, so it
must never be copied into this repo**; adapters in `baselines/braun/` import from that path. He
synthesizes phases as every maximal conflict-free movement set (`synthfb`, 17 phases on grid4x4
vs 8); `native` restricts him to the network's own program. Paper headline uses `synthfb`
(the method as published), `fig:results` plots `native` (his stronger arm). Evaluations:
`.claude/worktrees/rescofull-writeup/results/braun/eval/braun_<net>_<arm>_s*_it0085_sample.json`.

### THE PAPER EXISTS — `paper/main.tex`, and it is the current deliverable

A complete IEEEtran draft, **10 pages** (9 before the city networks, §116), written in **plain, explicit, short sentences** (user's
request, 2026-11-04). Since 2026-11-30 (user: "too many tables", "don't I need visual
results?") results are mostly FIGURES, all generated from `diagrams/src/` and copied to
`paper/figures/`: `fig:arch` = `fig_overview.pdf` (the whole system drawn from one recorded
decision, `snapshot_state.py` → `fig_overview.py`; 7.0 in wide, included at natural size —
never scale it), `fig:results` (delay vs completion, six networks, `RESULTS=turnfix python
fig_results.py`), `fig:traffic` (grid4x4 snapshot + halted series, `rollout_trace.py` →
`fig_traffic.py`), `fig:zeroshot` (`paper/figures/plot_zeroshot.py --turnfix`). Pre-fix figure
data is kept in `diagrams/src/data/prefix/`. Tables: `tab:networks`, `tab:cities`,
`tab:zeroshot`, `tab:indist`, `tab:inventory`; the control, unseen, budget, Braun, curriculum
and hyperparameter tables were folded into text. As of `cb25cb7` (2026-12-01) the paper
carries the post-fix numbers; the turn-flag bug is evaluation error 7 in §VII, not an
implementation note. Since 2026-12-04 curriculum and diversity carry post-fix numbers too.
Order: Introduction, Related Work, Problem Formulation, Method, Experimental Setup (incl. named
*settings*: Benchmark, Benchmark timing, Internal, Four-phase control, Triple demand, Diversity,
Unseen), Results, Analysis, Discussion and Limitations, Conclusion. Results = six questions,
each Test / Result / Answer: §VI-A cause of failure, §VI-B unseen test network
(`tab:zeroshot`, `fig:zeroshot`, `fig:traffic`), §VI-C other unseen networks + fine-tuning + the two city networks (Cluj-Napoca, Timișoara;
"Result, cities"; Timișoara is the one caveated win over max pressure — keep the caveat in the
same sentence),
§VI-D training networks (`tab:indist`), §VI-E longer training + FRAP, §VI-F Braun. Method arms
are named Indexed / Phase-relational / FRAP. 31 verified references; compiles clean
(`pdflatex` twice from `paper/`).
Title: *Phase-Relational Q-Learning: Configuration-Free Traffic Signal Control Across
Heterogeneous Intersection Topologies*. It also carries the setup/provenance tables, the
41-intervention inventory, the evaluation-errors section and the limitations. **Do not start a
new paper file** — extend this one.

Structural rules it already follows, which must be preserved:
- **Provenance lives in the Settings paragraph (`sec:settings`), not in a table.** The user
  removed `tab:config` on 2026-12-13 (it read as out of place). That paragraph names which results
  may be set beside published numbers (Benchmark), which use benchmark settings with no published
  counterpart (unseen RESCO networks, cities), and which are 2 s-yellow internal comparisons. **A
  new result must be placed in one of those three groups there.** Table 1 has no coverage
  column any more (also removed 2026-12-13); coverage is defined in `sec:frapcov` only.
- Only `tab:zeroshot` (its upper, 3 s block) and `tab:indist` are ever set against published
  figures. Everything else is fenced in its own caption as an internal comparison.
- Every delay/trip-time figure is accompanied by a completion percentage against the departure
  total, because the metric is computed over arrived vehicles only (rule 1 below).

### Paper decision, 2026-09-20: the 2s-yellow results STAY

User's call, asked and answered. Deleting all 2s content would have removed the
dead-rows control (§98 — the single strongest piece of evidence for the central
claim), the budget table (§103), the curriculum reversal (§102), the triple-demand
result (§97) and the entire 30-intervention inventory. They are kept and fenced
instead: the Settings paragraph (`sec:settings`) lists every 2 s result as compared only
within the study (it replaced the old `tab:config` table on 2026-12-13). Rule 3 above is
unaffected — fencing is what makes keeping them legitimate, and any NEW result must be
placed in the Settings paragraph's groups.

