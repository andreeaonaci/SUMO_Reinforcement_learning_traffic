---
name: paperreview
description: Review and correct paper/main.tex (and its PDF) the way the supervisor and a referee would — broken refs/cites ("??"), unsupported assumptions, missing related work, unexplained city topologies, repetition, claims beyond the claim ledger — then fix what is safe to fix. Use whenever the paper is written, extended or about to be sent, or when asked to "review the paper", "check the paper", "compact the text".
---

# paperreview — supervisor + referee review of the paper

Sources: the supervisor's review of an earlier paper (2026-12), the project's three rules and
claim ledger (root `CLAUDE.md`), `paper/CLAUDE.md`, and the research-desk `paper-critique` and
`citation-check` methods. The paper is `paper/main.tex`; compile from `paper/`.

## The supervisor's rules (non-negotiable)

1. **Writing order.** Abstract, Introduction and Conclusion are written (or rewritten) first,
   then the body, then the whole paper is reviewed. When reviewing, read in that order too: the
   abstract/intro/conclusion must promise exactly what the body delivers.
2. **Explain the different city topologies.** Every network the paper uses (training, test,
   control, OSM cities) must be described: shape (grid, arterial, ring/radial, irregular),
   number of signals, phases per signal, demand, and *why it is in the study* (what property it
   tests). `tab:networks` + `sec:scenarios` + `fig:cities` must agree.
3. **What others did before.** Related Work must say, for every line of prior work the paper
   touches (phase-invariant heads, zero-shot transfer, federated TSC, curricula, max pressure,
   RESCO, Braun), what they did and what this paper adds. No contribution may be claimed that
   the claim ledger lists under CANNOT.
4. **No "??" and no dangling pointers.** Every `\ref`, `\eqref`, `\cite` resolves to something
   in the PDF; every table and figure is referenced in the text; every bibitem is cited.
   "It was done by ??" or "Table ??" is a blocker.
5. **Write more first, compact at review.** At review time: delete passages that say nothing,
   merge sentences that repeat a point already made, keep every number and every caveat.
   Compacting must never remove a completion figure, an SE value, or a caveat the claim ledger
   requires in the same sentence.
6. **Every assumption is argued with logic and numbers.** Any "because", "this shows",
   "this suggests", design choice or threat-to-validity dismissal needs the experiment and the
   number (with |Δ|/SE and seed count) that supports it, or it is rewritten as a hypothesis or
   deleted.

## Project rules the review also enforces

- **Rule 1:** never a delay/trip time without completion (`arrived`) beside it.
- **Rule 2:** a citation written from memory is a draft. Verify authors, title, venue, year
  against the source (reference-lookup tools `verify_reference` / `verify_bibtex` when
  available, otherwise the publisher or arXiv page). Drop unverifiable volume/issue numbers.
- **Rule 3:** nothing from `environments_c1_4_6` set against RESCO. Only `tab:zeroshot` (3 s
  block) and `tab:indist` may be set beside published numbers; everything else is fenced.
- **Claim ledger:** "comes close to max pressure", never "beats" (Timișoara only with its caveat
  in the same sentence); no novelty claim for the architecture, zero-shot transfer, federated
  TSC or curricula; FRAP city numbers always with "tables derived automatically".
- **Provenance:** every result is placed in the Settings paragraph (`sec:settings`): benchmark (may be set beside published numbers), benchmark settings without published counterpart, or 2 s internal. There is no `tab:config` table any more.
- **Metric consistency:** delays come from `delay` (eval_paper_metrics), not `ti_delay`, unless
  the text says tripinfo. Numbers must match their source JSON / fidings section — spot-check at
  least five per section (`analyse/summarize_cities.py`, fidings tables).

## Procedure

1. **Mechanical pass:** `bash .claude/skills/paperreview/check.sh` (compiles twice; lists page
   count, LaTeX errors, undefined refs/cites, visible "??", unreferenced or missing labels,
   uncited bibitems, cites without bibitem, overfull boxes, TODOs). Unreferenced *section*
   labels are harmless; unreferenced tables/figures are not.
2. **Promise check:** read abstract → intro (contributions list) → conclusion. List every
   claim. For each, find the section, table or figure that delivers it and the number. Flag
   claims with no delivery, deliveries the abstract misstates, and numbers that differ between
   places.
3. **Referee pass (paper-critique):** for each claim: is the evidence sufficient (≥6 seeds,
   |Δ|/SE ≥ 2, drop-1 robust, per-seed direction)? Missing baseline or control? Confound
   (holdout fallback §25, eps decay, metric over arrived only)? Statistical weak point? Rank by
   severity: blocker / major / minor.
4. **Topology and related-work pass:** rules 2 and 3 above.
5. **Citation pass (citation-check):** each bibitem real and correct (rule 2); each `\cite`
   actually supports the sentence it is attached to.
6. **Compaction pass:** rule 5. Mark repeated statements (same number or same claim stated in
   more than two places outside abstract/intro/conclusion) and filler sentences.
7. **Fix, then report.** Apply fixes that are mechanical or wording-only and keep meaning
   (refs, repetition, number mismatches with a verified source, missing completion figures,
   missing caveats). Do NOT change a result, add a claim, delete a caveat, or run experiments.
   Recompile with `check.sh`; it must show no errors, no undefined refs and no "??".

## Output

A ranked list — **Blocker / Major / Minor** — each item: location (`paper/main.tex:L…` or
section), what is wrong, the evidence (number, source file), and either "fixed" (with the
change in one line) or the fix the author must make. Then: page count before → after, and what
was not checked.
