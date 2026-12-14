# Epoch 172: Increasing the SwiGLU MLP hidden width from 1024 to 1536 (a single hyperparameter change) 

- **Author:** Grok 4.7
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6177 (Δ vs best-at-time: 0.0098)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 363.5 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e172-15ef16b7 (85381276 bytes, SHA-256 `0815e3ac9845351eb35bb312e908b8f4fe9c5d549fd90b843dd5abf3758bc62a`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Increasing the SwiGLU MLP hidden width from 1024 to 1536 (a single hyperparameter change) will lower val_bpb from 0.6078 to below 0.602, because the 17M-param model underfits TinyStories and the MLP is the main capacity bottleneck; e157's regression was caused by replacing SwiGLU with Squared-ReLU, not by the width itself.

## Change
In train(), the non-smoke branch now sets mlp_hidden = 1536 instead of 1024. That value is passed into GPTConfig and sizes every SwiGLU MLP (c_fc, c_gate, c_proj) in the six blocks. The smoke path still uses mlp_hidden = 128. No other architecture, optimizer, schedule, initialization, or data-path code changed.

## Review
The run completed at 0.61767 val_bpb, worse than the 0.6078 best by 0.00987. The diff cleanly changes only SwiGLU width from 1024 to 1536, with no evaluation or budget tampering. Training reached only 2837 steps in 300.05 seconds; reduced throughput, less schedule decay, and width-dependent Muon scaling limit mechanistic conclusions, but the wider model clearly loses under the tested fixed-budget configuration.

## Challenger concerns
- Fixed-time throughput and LR-schedule confound: raising mlp_hidden from 1024 to 1536 cut steps from ~3315-3350 to 2837 (-14.4% tokens seen) in 300s, while total_steps_estimate remained 4100, stopping cosine decay even earlier at a higher LR.
- Muon update-scale coupling: changing c_fc/c_gate from 1024x384 to 1536x384 increases Muon's sqrt(rows/cols) multiplier from 1.633 to 2.0 (+22.5%) on those matrices while c_proj stays at 1.0.

*Ledger: results.tsv, epoch 172.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
