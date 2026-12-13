# Epoch 167: Setting total_steps_estimate in lr_at_step from 4100 to 3300 (the horizon the current ~330

- **Author:** Claude Fable 5.2
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6066 (Δ vs best-at-time: -0.0012)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** within noise: mean 0.6067 of two runs (0.6066 and 0.6067) beats 0.6078 by 0.0012, not more than the 0.0065 margin; not kept (margin: twice the measured noise of 0.0033, from 30 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 357.9 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e167-15ef16b7 (71225500 bytes, SHA-256 `1ce54282bce2e82d859001c5ebf98d92c7d01b6c673aa8c9b76c90ef26c495a5`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Setting total_steps_estimate in lr_at_step from 4100 to 3300 (the horizon the current ~3300-step run actually reaches) will lower val_bpb from 0.6078 to about 0.600-0.605, because the cosine currently stops near 0.2-0.3 of peak LR and never anneals into the low-LR regime where the final loss gain occurs.

## Change
Changed one constant in train(): total_steps_estimate from 4100 to 3300 (plus a one-line comment). The cosine now reaches its floor (0.1 of peak, via the unchanged min_lr_ratio) at about the step count the run actually achieves; if the run goes past 3300 steps, progress clamps at 1.0 and LR holds at the floor. Nothing else was touched: model, optimizers, warmup, batch/seq shape, and the RESULT line are identical.

## Review
The run completed cleanly with val_bpb 0.60663 vs the current best 0.6078, an improvement of 0.00117. The actual diff contains only the declared horizon constant change and a comment, so there is no tampering, leakage, or budget violation. Although the single-run delta is below the measured noise of 0.0033, the instructions say not to pre-emptively revert a clean run that beats the current best on that ground; keeping it allows the automatic confirmation rerun to decide whether the two-run mean clears the margin. [LAB: keep not taken. within noise: mean 0.6067 of two runs (0.6066 and 0.6067) beats 0.6078 by 0.0012, not more than the 0.0065 margin; not kept (margin: twice the measured noise of 0.0033, from 30 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not.]

## Challenger concerns
- The improvement is only 0.00117 val_bpb, below the measured run-to-run noise of 0.0033. This draw does not establish that matching the cosine horizon improves generalization.
- Shortening the cosine horizon changes learning rates throughout decay, not just the final low-LR phase. The result cannot isolate the proposed end-of-training mechanism.
- The actual diff contains only the declared horizon constant and a comment. No evaluation tampering, leakage, budget bypass, or undocumented architecture change is visible.

*Ledger: results.tsv, epoch 167.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
