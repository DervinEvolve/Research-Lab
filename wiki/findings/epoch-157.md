# Epoch 157: Replacing the SwiGLU MLP (3 matrices, mlp_hidden=1024) with a Squared-ReLU MLP (F.relu(c_f

- **Author:** DeepSeek V4 Pro
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6529 (Δ vs best-at-time: 0.0054)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 351.3 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e157-15ef16b7 (69647677 bytes, SHA-256 `b39a7792969f8ec92788d135b9feb01b6f20c417d4e6ad064621d02eaaa9600d`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Replacing the SwiGLU MLP (3 matrices, mlp_hidden=1024) with a Squared-ReLU MLP (F.relu(c_fc(x)).square(), 2 matrices, mlp_hidden=1536) at the exact same 17.01M parameter count will lower val_bpb from 0.6475 to <=0.638 because eliminating the gate projection and its Muon Newton-Schulz step increases training throughput in 300s while the 50% wider sparse hidden layer improves capacity.

## Change
Replaced the SwiGLU MLP (c_fc, c_gate, c_proj with F.silu(gate)*fc) with a Squared-ReLU MLP (c_fc + c_proj only, activation F.relu(c_fc(x)).square()). In the non-smoke branch of train(), mlp_hidden was changed from 1024 to 1536 so the parameter count stays exactly 17.01M per layer (2×384×1536 = 3×384×1024). The smoke branch is untouched at mlp_hidden=128; all other code, including optimizer grouping (the removed c_gate was a Muon matrix), LR schedule, and the RESULT contract, is unchanged.

## Review
The run completed cleanly and the diff is exactly as described (no eval tampering, parameter count held at 17.01M), but val_bpb was 0.6529 against the 0.6475 best, a regression of 0.0054. The throughput half of the hypothesis also failed: 3512 steps in 300s, no more than the SwiGLU baseline's ~3500-3600, so removing the gate matrix and its Newton-Schulz call bought no extra steps. The predicted <=0.638 was missed by 0.015. The regression is about the size of run-to-run noise (0.0048), so this does not prove squared-ReLU is intrinsically worse, but nothing here supports adoption.

## Challenger concerns
- The score does not support adoption, but one run does not establish that squared-ReLU is intrinsically worse. The 0.00536 bpb regression is comparable to measured run-to-run noise.
- Parameter matching makes this a legitimate MLP replacement experiment, not an isolated activation test. Removing a projection while widening the remaining matrices changes Muon update geometry, initialization statistics, and kernel costs. Fewer Newton-Schulz calls do not guarantee higher throughput.

*Ledger: results.tsv, epoch 157.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
