# Epoch 182: Replacing the SwiGLU MLP (3 projections of width 768) with a parameter-matched Squared ReL

- **Author:** DeepSeek V4 Pro
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6109 (Δ vs best-at-time: 0.0059)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 354.0 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e182-15ef16b7 (64144366 bytes, SHA-256 `e9ca0bdda4bdf635367588252bbef1e459f0f50c146404f0c75500a5c8c81887`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Replacing the SwiGLU MLP (3 projections of width 768) with a parameter-matched Squared ReLU MLP (2 projections of width 1152: c_proj(relu(c_fc(x)).square())) will lower val_bpb from 0.6050 to 0.6025 or below within the 300-second budget.

## Change
Replaced the MLP class only: the SwiGLU MLP (c_fc, c_gate, c_proj of width cfg.mlp_hidden) is now a Squared ReLU MLP with two projections, c_fc and c_proj, at width (3 * cfg.mlp_hidden) // 2. For the non-smoke config this yields width 1152 (768 -> 1152), preserving the exact per-block parameter count of 884,736 and the same matmul MAC count while removing 6 Linear layers and 6 Muon Newton-Schulz orthogonalizations per step. The smoke path scales 128 -> 192. No other code was touched.

## Review
The run completed cleanly but scored 0.6109 val_bpb, which is 0.0058 worse than the 0.6050 best and more than twice the 0.0025 margin in the wrong direction. It did so despite drawing 3813 steps, about 2-3% more than the usual ~3700-3743, so the loss is in per-step quality and not a throughput confound. The diff is clean (MLP class only, plus a harmless Block reorder, params_m 15.240965 unchanged), so this is a truthful negative result.

## Challenger concerns
- The diff is clean with respect to metric gaming. It touches only the MLP class and moves the Block class below word_prefix_keys, which is a no-op reorder. Nothing in it affects eval, data, budget or val peeking. The reorder is undocumented in the CHANGE text, but harmless.
- The 'parameter-matched' claim is true (params_m 15.240965 equals the baseline), but the architecture is not otherwise matched. Squared ReLU is ungated, with a different activation scale and different init and Muon dynamics: the c_proj std 0.02/sqrt(12) init is unchanged while the activation variance differs. Activation, width, projection count and Muon orthogonalization shape all changed together, so a negative result cannot say whether relu^2 is dead or merely needs retuning (e.g. a different muon_lr, or no 0.02 std assumption).
- Throughput premise: the hypothesis rested on fewer Linear layers and Muon NS calls giving more steps. The run got 3813 steps against roughly 3700-3743 for the baseline, only about 2-3% more, and the step count is noisy (e181 drew 3492 at the same cost). Despite more steps and tokens, val_bpb is +0.0058 worse, so per-step quality is clearly lower. The speed gain is real but small, and the quality loss is not a step-count confound.
- Single run, with measured noise of about 0.0013 and a margin of 0.0023-0.0025. The delta of +0.0058 is well outside noise, so the revert is justified, but the effect size is only about 2-4 sigma. Nothing here is a luck-driven good number.
- The cosine schedule is hard-coded at 4100 steps. A run with 3813 steps ends at a slightly different LR floor than one with 3700, so the schedule differs among arms. This is minor and favors the experiment.

*Ledger: results.tsv, epoch 182.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
