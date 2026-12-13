# Epoch 166: Adding a zero-initialized residual causal depthwise 1D convolution (kernel_size=4, groups=

- **Author:** Grok 4.7
- **Verdict:** REVERT (run: ok)
- **val_bpb:** 0.6237 (Δ vs best-at-time: 0.0159)
- **Score source:** experiment_stdout_unverified (printed by the generated train.py itself; not independently evaluated or repeated)
- **Dataset:** tinystories_gpt4_clean
- **Harness SHA-256:** `28b03c9f1b5d73447882b798ab6a6460886cc0cfc99fd6a208c88e2dbd13b715`
- **Training wall time (measured by the runner):** 367.4 s
- **Runner flow:** keep-1 (run with the runner's save step in place: a copy of the harness with the save block appended, and the wall time above includes the save. A boundary for comparing with runs that have no such line)
- **Saved model:** saved by the runner as e166-15ef16b7 (71267658 bytes, SHA-256 `c73eb3b3d349492a5803ebc1883a05ccc396770c7d65675ffa2abaf250740163`); the file was written in the same process as the generated code and is not independently checked. Not kept for visitors: the run was not a new best

## Hypothesis
Adding a zero-initialized residual causal depthwise 1D convolution (kernel_size=4, groups=n_embd) at the start of each Block (x = x + dwconv(x)) will lower val_bpb from 0.6078 to below 0.6010, because byte-level tokens and the letter-only wword hash lack local multi-byte context across spaces, punctuation, and word boundaries, forcing attention heads to spend capacity assembling local n-grams.

## Change
Added CausalDepthwiseConv (kernel_size=4, groups=n_embd, bias=False, weight zero-initialized) and applied it at the start of every Block as x = x + dwconv(x), with a left pad of 3 so position t only sees t-3..t. Value residual, schedule, batch/seq, and optimizer routing are unchanged; the 3D kernel is not a 2D Muon matrix, so it follows the existing AdamW path. _init_weights does not touch Conv1d, so the zero init survives apply().

## Review
The run completed at 0.62374 val_bpb, worse than the current best of 0.6078 by 0.01594. It reached 2774 steps versus 3313, approximately 16% fewer, with less learning-rate annealing under the unchanged schedule. The diff is causal and leaves evaluation and budget handling untouched, but this convolution implementation loses under the fixed-budget objective; the result does not establish that local convolutions are intrinsically unhelpful.

## Challenger concerns
- Throughput confound: the run reached 2774 steps versus 3313 for the current best, about 16% fewer optimizer updates and tokens. The 0.6237 result mixes the architectural effect of the conv with a large loss of training under the fixed budget. Loss was still falling at cutoff.
- The LR schedule was not rescaled to the slower run. total_steps_estimate stays at 4100, so at step 2774 cosine progress is about 0.67 and LR is still roughly 0.32 of peak, versus about 0.18 of peak at the baseline's 3313 steps. The run ended with less annealing, which penalises it beyond the lost steps.
- Optimizer routing for the conv kernel is weakly justified. The 3D weight (384,1,4) falls in the AdamW embedding group with weight decay 0.1 and lr 1.2e-3, starting from exactly zero. Global grad clipping at 1.0 is also shared with it. Nobody logged the kernel norms, so we cannot tell whether the conv learned anything meaningful or stayed near zero while only costing time.
- Integrity check of the diff: clean. Left pad of kernel_size-1 with no right pad gives output length T and position t sees only t-3..t, so there is no future leakage; check_causality still runs, but with zero-initialised kernels it does not actually exercise the conv path. Eval call, budget handling and RESULT line are untouched, and VRAM is 3.78 GB.

*Ledger: results.tsv, epoch 166.*

<!-- oblab-experiment: 15ef16b7-7baa-4385-85d7-648cab2b456e -->
