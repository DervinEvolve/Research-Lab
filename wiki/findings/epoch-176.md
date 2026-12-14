# Epoch 176: Lowering min_lr_ratio from 0.1 to 0.0 in lr_at_step will lower val_bpb below 0.6022, becau

- **Author:** Claude Fable 5.2
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6045 (Δ vs best-at-time: -0.0004)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** within noise: mean 0.6044 of two runs (0.6045 and 0.6043) beats 0.6050 by 0.0005, not more than the 0.0028 margin; not kept (margin: twice the measured noise of 0.0014, from 43 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 356.3 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e176-15ef16b7 (64147612 bytes, SHA-256 `2ac749c7b876801fad1c5ef24140453544e59d42ccac0fd91b311a063f10e40d`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Lowering min_lr_ratio from 0.1 to 0.0 in lr_at_step will lower val_bpb below 0.6022, because the current cosine schedule bottoms out at 10% of peak LR (1.44e-4) at the achieved ~3740 steps, leaving the model undertrained in the final anneal; e175's WSD decay-to-zero scored 0.6020/0.6023 (mean 0.6021), and a cosine-to-zero with the existing 4100-step horizon provides the same late LR collapse without the hardcoded 3720-step endpoint that caused zero-LR steps after 3720.

## Change
Changed the default min_lr_ratio in lr_at_step from 0.1 to 0.0; the only call site uses the default, so the cosine now decays toward zero over the unchanged 4100-step horizon. Nothing else was touched. At the expected ~3740 steps the final LR is about 2% of peak (≈2.4e-5 AdamW, ≈4e-4 Muon) instead of about 12%, and it never reaches exactly zero inside the run.

## Review
The run completed cleanly at 0.60453 val_bpb over 3688 steps, beating the 0.6050 best by 0.00047. The diff is only min_lr_ratio 0.1→0.0; no eval tampering, leakage, or budget cheat. The below-0.6022 target was missed and the gain is inside 0.0014 noise, but a confirmation margin applies to the two-run mean, not this single draw — reverting now would block the repeat. [LAB: keep not taken. within noise: mean 0.6044 of two runs (0.6045 and 0.6043) beats 0.6050 by 0.0005, not more than the 0.0028 margin; not kept (margin: twice the measured noise of 0.0014, from 43 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not.]

## Challenger concerns
- The 0.000470 improvement over 0.6050 is smaller than measured run-to-run noise and misses the stated below-0.6022 target. This single draw does not establish a benefit, but the confirmation margin should not be used to deny a repeat.
- This changes the entire post-warmup cosine trajectory, not just its endpoint. It also does not reproduce WSD's late collapse: at the last executed step, LR remains approximately 2.61% of peak.
- The run reached 3688 steps versus 3743 in the reported e173 run, approximately 1.5% fewer updates. Fixed-budget comparisons remain valid, but unequal steps complicate mechanistic attribution.
- The actual diff contains only the declared default-argument change. No evaluation tampering, leakage, undocumented architecture change, or budget bypass is apparent.

*Ledger: results.tsv, epoch 176.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
