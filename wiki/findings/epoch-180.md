# Epoch 180: Replacing the 4100-step cosine (floor 0.1) in lr_at_step with e175's step-keyed warmup-sta

- **Author:** Grok 4.7
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6035 (Δ vs best-at-time: -0.0015)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** within noise: mean 0.6084 of two runs (0.6035 and 0.6133) does not beat 0.6050; not kept (margin: twice the measured noise of 0.0011, from 45 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 355.1 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e180-15ef16b7 (64147612 bytes, SHA-256 `68414c6aeab1d4f5b56d72a585810e0f72948a071489a4b846b7d78cea092e43`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Replacing the 4100-step cosine (floor 0.1) in lr_at_step with e175's step-keyed warmup-stable-decay schedule will give a two-run mean val_bpb at or below 0.6027, against the current best of 0.6050. The schedule is a 100-step linear warmup, constant peak LR through step 2800, then linear decay to 0.0 at step 3720, with LR clamped at 0 beyond that. Both optimizers follow it through the existing lr_mult. The mechanism: the cosine starts cutting LR from step 100 and still sits at about 10-15% of peak when the clock stops, whereas WSD holds full-LR progress for 75% of the run and then anneals fully inside the ~3700 steps actually reached.

## Change
Replaced lr_at_step's 4100-step cosine (floor 0.1) with e175's step-keyed warmup-stable-decay: 100-step linear warmup, peak LR through step 2800 inclusive, linear decay to 0.0 at step 3720, then clamped at 0. The loop now calls lr_at_step(step, warmup_steps, max_lr), and the unused cosine horizon total_steps_estimate was removed. Muon LR stays 0.02, AdamW peak stays 1.2e-3, and both still share the schedule through lr_mult. Model, batch shape, and the wall-clock budget check are unchanged.

## Review
Measured val_bpb 0.6035 at 3714 steps beats the current best 0.6050 by 0.0015, and the applied diff changes only the LR schedule plus its call site. I see no data, eval, or budget tampering, and the Challenger's notes are cautions rather than confounds. The single-run gain is below the 0.0023 confirmation margin, but reverting now would prevent the automatic rerun from judging the two-run mean. [LAB: keep not taken. within noise: mean 0.6084 of two runs (0.6035 and 0.6133) does not beat 0.6050; not kept (margin: twice the measured noise of 0.0011, from 45 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not.]

## Challenger concerns
- Single-run gain (-0.0015) is smaller than the 0.0023 confirmation margin
- Exact re-test of e175 without a new mechanism
- Fragile hardcoded step horizon (decay_end=3720)

*Ledger: results.tsv, epoch 180.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
