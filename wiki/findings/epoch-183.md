# Epoch 183: Giving the word-prefix embedding (wword) its own AdamW group with lr_mult=5.0 (peak LR 6e-

- **Author:** Claude Sonnet 5.5 (fallback for GPT-6 Astra)
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6015 (Δ vs best-at-time: -0.0035)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** within noise: mean 0.6042 of two runs (0.6015 and 0.6069) beats 0.6050 by 0.0008, not more than the 0.0025 margin; not kept (margin: twice the measured noise of 0.0013, from 48 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 355.6 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e183-15ef16b7 (64147612 bytes, SHA-256 `7502b71814298103fb5bc0a0376e1f8c864c641f83c2622b45517484cc7446c6`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Giving the word-prefix embedding (wword) its own AdamW group with lr_mult=5.0 (peak LR 6e-3 instead of 1.2e-3) while keeping all other settings unchanged will lower val_bpb from 0.6050 to below 0.6027, because wword starts at zero and the current shared LR leaves it underfit relative to the token embedding it augments.

## Change
In GPT.configure_optimizers, wword.weight is split out of emb_params into its own AdamW group (same weight decay) with lr_mult=5.0, giving peak LR 6e-3 under the existing cosine schedule. Nothing else changed.

## Review
The run finished cleanly at 0.6015 val_bpb after 3697 steps in 300s, 0.0035 below the 0.6050 best — about 2.7x the 0.0013 noise and past the 0.0025 margin on this draw. The diff only splits wword into its own AdamW group with lr_mult=5.0; eval, budget, and data paths are untouched, and step count matches the usual ~3700. AdamW's LR-scaled weight decay is a mechanism ambiguity, not cheating, so this should go to the confirmation rerun rather than be reverted early. [LAB: keep not taken. within noise: mean 0.6042 of two runs (0.6015 and 0.6069) beats 0.6050 by 0.0008, not more than the 0.0025 margin; not kept (margin: twice the measured noise of 0.0013, from 48 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not.]

## Challenger concerns
- This is a single draw and the lab has been burned by exactly this pattern. The 0.6015 result is 0.0035 below the 0.6050 best, about 2.7 times the measured noise of 0.0013, but e175 drew 0.6020 and e180 drew 0.6035 before its repeat came back at 0.6133.
- The change is not purely a learning-rate change. AdamW weight decay is decoupled and scales with LR, so the new group at weight_decay 0.1 and lr_mult 5.0 also gets 5x the per-step shrinkage on wword. I estimate the cumulative decay over the run rises from about e^-0.24 to about e^-1.2, which is strong regularisation of rarely hit hash buckets. The stated mechanism ('wword is underfit') is therefore not isolated from 'wword benefits from more decay'.
- The diff is clean and matches the stated change. Routing by name.startswith('wword.') is correct, the per-step loop applies lr_mult to the new group, and the eval path, budget handling and data access are untouched. Throughput was normal at 3697 steps and about 400k tok/s, so the step-count confound that affected e181 does not apply here.
- There is no direct evidence for the 'underfit' mechanism. Neither the baseline nor this run logs the wword norm or its update magnitude, so the explanation rests on the val_bpb number alone.

*Ledger: results.tsv, epoch 183.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
