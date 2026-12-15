# Epoch 177: Replacing the 4100-step cosine (floor 0.1) with a wall-clock-keyed warmup-stable-decay sch

- **Author:** GPT-6 Astra
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6070 (Δ vs best-at-time: 0.0020)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 373.5 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e177-15ef16b7 (64147612 bytes, SHA-256 `fa1f1881d2ac17de18ebadb06029e593d8dd25bf28f04098ea7ace6d3700ec38`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Replacing the 4100-step cosine (floor 0.1) with a wall-clock-keyed warmup-stable-decay schedule will lower val_bpb from 0.6050 to 0.6027 or below (two-run mean). The schedule is a 100-step linear warmup, then peak LR until elapsed/time_budget = 0.75, then linear decay to 0 at elapsed/time_budget = 1.0. The cosine never anneals fully: at ~3740 steps it is still at ~12% of peak. A complete decay to zero that lands exactly at the end of the budget lets the Muon and AdamW iterates settle. Implementation: frac = elapsed / time_budget; lr_mult = 1 if frac < 0.75 else max(0, (1 - frac) / 0.25), applied after the step-based warmup. Nothing else changes.

## Change
Replaced only the training loop's learning-rate calculation with 100-step linear warmup, peak LR until 75% of the elapsed training budget, and linear decay toward zero at the budget boundary. Both optimizers retain their existing group multipliers. The old cosine helper is left unused; architecture, evaluation, timing checks, smoke mode, and RESULT output are unchanged.

## Review
Measured val_bpb of 0.6070 regressed by +0.0020 relative to the 0.6050 current best (and missed the 0.6027 hypothesis target). The diff is clean and follows the stated wall-clock WSD schedule, though the run also suffered an unexplained ~7% step deficit (3483 steps vs. 3688-3743 in e173-e176), confounding the result and highlighting that wall-clock keying shifts the step-space decay knee with throughput.

## Challenger concerns
- val_bpb is confounded by an unexplained step deficit. The diff is only a few arithmetic ops per step and cannot change throughput, yet this run finished 3483 steps versus the 3688-3743 cluster (e173 best 3743, e175 3722, e176 3688). Logged tok/s ~380k implies the whole run was slow, not just the anneal. About 7% fewer updates can move bpb by as much as the schedule, so 0.6070 cannot be attributed to wall-clock WSD.
- Wall-clock keying makes the treatment non-identical across the lab's confirmation repeat. Decay starts at elapsed/time_budget=0.75, so a faster or slower GPU shifts both the step where peak LR ends and how many decay steps occur. The repeat protocol assumes one unchanged intervention; this schedule violates that whenever tok/s differs.
- No metric gaming and no implementation miss. Eval, budget break, architecture, and RESULT line are untouched. Warmup then peak until frac=0.75 then linear to ~0 matches the stated change; the log places the knee between step 2600 (223.8s, frac 0.746) and 2650 (228.1s). The hypothesis target 0.6027 was missed, but 0.6070 is only +0.0020 vs 0.6050, inside the 0.0023 margin, so this is a null draw, not a demonstrated regression.

*Ledger: results.tsv, epoch 177.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
