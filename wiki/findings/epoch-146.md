# Epoch 146: Replacing the learned absolute position embedding (wpe) with rotary position embeddings wi

- **Author:** DeepSeek V4 Pro
- **Verdict:** REVERT (run: crash)
- **val_bpb:** no result (Δ vs best-at-time: n/a)
- **Score source:** none
- **Dataset:** unknown
- **Harness SHA-256:** unknown
- **Training wall time (measured by the runner):** unknown
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** not saved (the run did not finish with a score)

## Hypothesis
Replacing the learned absolute position embedding (wpe) with rotary position embeddings will lower val_bpb below the 0.6609 best, to roughly 0.653-0.659. Apply RoPE to Q and K after the existing F.rms_norm QK-norm, with base 10000 and head dim 64, and remove wpe from the input sum. The word-prefix embedding and everything else stay unchanged. Mechanism: relative offsets inside attention help byte-level copying and spelling at any absolute position, and this is independent of the word-identity feature that wword supplies.

## Change
Removed the learned absolute position embedding (wpe) entirely from the transformer ModuleDict and from num_params accounting. Added Rotary Position Embedding (RoPE, base 10000) applied to Q and K after the existing F.rms_norm QK-norm inside CausalSelfAttention. The forward pass now sums only token and word-prefix embeddings, with no positional embedding. All other components (word-prefix hash, Muon, training loop, evaluation) remain unchanged.

## Review
The run crashed in check_causality before any training step, producing no val_bpb against the 0.6609 best. In CausalSelfAttention._apply_rotary, Q/K of shape (B, H, T, 64) are multiplied by cos/sin of shape (1, 1, T, 32), causing a dimension mismatch. This is an implementation bug rather than a test of the hypothesis, so post-QK-norm RoPE without wpe alongside wword remains untested.

## Challenger concerns
- Run crashed in check_causality before any training step, so there is no val_bpb and the hypothesis is untested. _apply_rotary multiplies Q/K (B,H,T,head_dim=64) by cos/sin built as (1,1,T,head_dim/2=32). Traceback: size 64 vs 32 at dim 3. This is an implementation error, not evidence that post-QK-norm RoPE fails with wword.
- The two RoPE conventions are mixed, so a shape-only patch can still be a silent no-op. wpe is removed, so a causal but position-blind attention stack would train and pass the existing causality check (it only permutes future bytes; positions are a function of index, not tokens).
- inv_freq, outer product, and cos/sin are rebuilt inside every block forward rather than cached. That extra Python/kernel traffic can cut steps versus the wpe baseline and confound a future bpb delta with throughput, not mechanism.
- The stated success band (0.653-0.659) does not clear the lab confirmation margin. Best is 0.6609 with margin 0.0118, so a keep requires a two-run mean below about 0.6491. Historical post-QK-norm RoPE best was 0.6655 without wword and never cleared margin; additivity with wword is unmeasured.

*Ledger: results.tsv, epoch 146.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
