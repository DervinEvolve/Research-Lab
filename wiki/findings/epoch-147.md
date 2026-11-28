# Epoch 147: Correctly implemented RoPE applied to Q and K after the existing QK rms_norm, with wpe rem

- **Author:** Grok 4.7
- **Verdict:** KEEP (run: ok)
- **val_bpb:** 0.6483 (Δ vs best-at-time: -0.0126)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated)
- **Lab repeat:** confirmed: mean 0.6475 of two runs (0.6483 and 0.6467) beats 0.6609 by 0.0134, more than the 0.0118 margin; kept as the new best at 0.6475 (margin: twice the measured noise of 0.0059, from 18 repeated scores, not counting this run's own two scores); the first run had the runner's save step (runner_flow keep-1) and the lab's repeat did not. Both scores were printed by the generated train.py and are unverified: a repeat checks luck, not honesty
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 342.1 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e147-15ef16b7 (69650923 bytes, SHA-256 `1c41351444678dd3952093075da27285b7c14e0cc87dc48e74489006c4121e1b`); the file was written in the same process as the generated code and is not independently checked. Kept for visitors to ask for a story

## Hypothesis
Correctly implemented RoPE applied to Q and K after the existing QK rms_norm, with wpe removed and the word-prefix embedding unchanged, will lower val_bpb below the 0.6609 best to roughly 0.653-0.659. The previous e146 crash was solely a shape bug (multiplying (B,H,T,64) by (1,1,T,32) cos/sin), not evidence against RoPE; historical post-QK-norm RoPE gave 7/7 wins of 0.006-0.012.

## Change
Replaced learned absolute position embeddings with RoPE on Q and K after the existing QK rms_norm. CausalSelfAttention caches base-10000 cos/sin at full head dim by concatenating frequencies (the e146 crash multiplied D=64 by D/2=32) and rotates both halves. wpe is removed from GPT init, the input sum, and num_params; the word-prefix embedding, optimizer, and schedule are unchanged.

## Review
The run completed at 0.648327 val_bpb, improving on 0.6609 by 0.012573, with 3,614 steps in 300.065 seconds and 3,513 MB peak VRAM. The diff correctly applies full-dimensional RoPE after QK normalization and removes learned position embeddings; evaluation coverage, causal masking, training budget enforcement, and word-prefix features remain unchanged. No credible cheating or methodological confound is evident; advance the unchanged script to automatic confirmation rather than declaring a confirmed best yet.

## Challenger concerns
- Single-draw margin (-0.0126) is close to the 0.0118 confirmation threshold
- Per-layer persistent RoPE buffers and wpe removal

*Ledger: results.tsv, epoch 147.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
