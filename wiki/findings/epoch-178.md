# Epoch 178: Reducing only the non-smoke MLP hidden width from 768 to 512 will lower validation bits pe

- **Author:** Grok 4.7
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6161 (Δ vs best-at-time: 0.0111)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 360.9 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e178-15ef16b7 (57069724 bytes, SHA-256 `64d149496df5e34053506c96e6ff64c32467a8cd913d59f14ccb40e835e6c0c6`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Reducing only the non-smoke MLP hidden width from 768 to 512 will lower validation bits per byte below 0.6027 under the unchanged 300-second budget, because additional training updates will outweigh the loss of SwiGLU capacity.

## Change
In train(), the non-smoke branch now sets mlp_hidden = 512 instead of 768 before constructing GPTConfig. The smoke path still uses 128. The 4100-step cosine, optimizer, batch size, sequence length, and evaluation are unchanged.

## Review
The run completed cleanly but regressed: val_bpb 0.6161 versus the current best 0.6050, a +0.0111 worsening. The only change was mlp_hidden 768→512, which cut params from ~15.24M to 13.47M while adding just +158 steps (3901 vs ~3743, +4.2%), so the extra updates did not outweigh the lost SwiGLU capacity. No credible cheating or confound appears in the diff or Challenger notes.

## Challenger concerns
- Diminishing step-rate returns vs. capacity loss: narrowing mlp_hidden from 768 to 512 only gained +158 steps (+4.2%, 3743->3901) while cutting 33% of MLP width (15.24M->13.47M params), confirming the model is no longer MLP-compute-bound enough to trade width for steps.
- Minor schedule/Muon coupling: 3901 steps reaches 95.1% of the fixed 4100-step cosine horizon (vs 91.3% at 3743 steps), and Muon's sqrt(out/in) factor on c_fc/c_gate drops from 1.414 to 1.155. However, deeper cosine decay favors 512, so this does not explain the +0.0111 val_bpb regression.

*Ledger: results.tsv, epoch 178.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
