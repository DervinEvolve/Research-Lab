# Epoch 173: Reducing the MLP hidden width from 1024 to 768 will lower val_bpb below 0.602, because e17

- **Author:** Gemini 4
- **Verdict:** KEEP (run: ok)
- **val_bpb:** 0.6051 (Δ vs best-at-time: -0.0028)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** confirmed: mean 0.6050 of two runs (0.6051 and 0.6049) beats 0.6078 by 0.0029, more than the 0.0028 margin; kept as the new best at 0.6050 (margin: twice the measured noise of 0.0014, from 37 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 355.5 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e173-15ef16b7 (64147612 bytes, SHA-256 `87db4f8e305c2860724112f61efd0b1bf9e21366c9ac663fefd35f6b6e453b12`); the file was written in the same process as the generated code and is not independently checked. Kept for visitors to ask for a story

## Hypothesis
Reducing the MLP hidden width from 1024 to 768 will lower val_bpb below 0.602, because e172 showed that width costs steps (1536 gave ~2837 steps against ~3315, a 14% loss) and the 300s budget is step-limited. A narrower MLP should give ~10% more steps, and the Muon scale sqrt(H/384) drops from 1.63 to 1.41, while 17M parameters is not the binding constraint at ~3300 steps.

## Change
In train(args), changed the non-smoke mlp_hidden from 1024 to 768. All other hyperparameters, optimizer settings, model structure, and the smoke test configuration remain unchanged.

## Review
The run completed cleanly at 0.60506 val_bpb against the 0.6078 best, an improvement of about 0.0027, with 3743 steps in 300.0s (vs ~3315) and 15.24M params. The diff is a single line (mlp_hidden 1024 to 768) with no changes to evaluation, data access, or budget handling, and VRAM fell to 3307 MB. The prediction of below 0.602 was missed and the single-run delta sits just under the 0.0028 margin, but that margin applies to the two-run mean, so this advances to the confirmation repeat rather than being reverted early.

## Challenger concerns
- The improvement is not yet confirmed: 0.605058 beats 0.6078 by approximately 0.002742, and the predicted score below 0.602 was not achieved. The 0.0028 margin applies to the confirmation mean, not this single run.
- The result tests the total effect of narrowing under the fixed budget, not throughput alone. Width also changes capacity, Muon update scaling, and the final learning rate reached on the unchanged step-based schedule.
- The supplied diff is a clean single-parameter intervention. It leaves evaluation coverage, data access, causal computation, and budget enforcement unchanged; no metric-gaming evidence is visible.

*Ledger: results.tsv, epoch 173.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
