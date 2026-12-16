# Wiki Index

Knowledge base for the Research-Lab autonomous research org. This is the
institutional memory layer described in `program.md` -- every epoch's
verdict should leave a trace here, following the LLM-wiki pattern (agents
read and write markdown as their shared long-term memory across epochs).

## Structure

- `index.md` -- this file. Catalog of every page in the wiki, kept current.
- `open-questions.md` -- unresolved questions worth investigating, seeded at
  program start and appended to as new ones surface.
- `failed-approaches.md` -- reverted or negative-result hypotheses, so the
  org does not re-spend an epoch re-discovering the same dead end.
- `findings/<topic>.md` -- one page per **validated** finding. A finding
  earns a page when a hypothesis is tested, accepted (or conclusively
  rejected with a clear negative result worth remembering), and logged to
  `results.tsv`. Each findings page must contain:
  1. The hypothesis as stated by the Planner.
  2. The result numbers (val_bpb before/after, train_steps, train_seconds,
     peak_vram_mb, params_m).
  3. The verdict (kept / reverted) and why.
  4. Links to the relevant epoch number(s) and the exact `results.tsv`
     row(s) it corresponds to.

## Conventions

- Every page cross-references epoch numbers and `results.tsv` rows -- a
  reader should always be able to go from a wiki claim to the exact
  measured row that backs it.
- Agents update the wiki **after** each epoch's verdict is reached, not
  before -- the wiki records what was measured, not what was hoped.
- If a new epoch's result **contradicts** an existing findings page, the
  contradiction is flagged (a new dated note appended to that page) rather
  than silently overwritten. Silent overwrites destroy the ability to
  detect noisy/non-reproducible effects.
- Findings pages are named by topic/mechanism, not by epoch number, e.g.
  `findings/rmsnorm-vs-layernorm.md`, `findings/batch-size-512.md`.

## Current findings

### Kept progression (champion e102: `0.6770` val_bpb)
- **e4** (`6.5712`, pre-v1 before e5 TinyStories re-baseline): `max_lr` 6e-4->1.2e-3 (`epoch-004.md`).
- **e7** (`0.7223` vs `0.7236`): LayerNorm->RMSNorm `eps=1e-5` (`epoch-007.md`).
- **e9** (`0.7156`): 4x GELU->SwiGLU `mlp_hidden=1024` (`epoch-009.md`).
- **e14** (`0.7067`, 4335 steps): `total_steps_estimate` 5000->4100 (`epoch-014.md`). *(e15-e77: Era 2 compile/eager issues; no keeps.)*
- **e89** (`0.6977`/rep `0.6907`, mean **`0.6942`**): Muon (5-step NS, `lr=0.02`, `mom=0.95`) on 2D block weights + AdamW `1.2e-3` on emb/1D (`epoch-089.md`).
- **e102** (`0.6797`/rep `0.6743`, mean **`0.6770`**): parameter-free QK-Norm (`F.rms_norm` on Q/K before SDPA) (`epoch-102.md`).

### Repeatedly tested / Watchlist (do NOT duplicate without a new mechanism)
- **RoPE post-QK-norm -- 7/7 wins (`0.6655-0.6767`)**: e105 `0.6655`, e106 `0.6757` (b1k), e113 `0.6678`, e114 `0.6727` (+wpe), e115 `0.6693` (b1k), e123 `0.6734`, e132 `0.6767`. Missed only the margin (inflated to `0.0155` by quarantined `control 118`); pre-QK-norm RoPE regressed (e82/e91/e98).
- **Hashed byte n-gram emb (e138 `0.6639`, `-0.0131`, 17.01M)**: top post-e102 win (2x8192 2/3-gram tables); missed `0.0155` margin. Plain prev-byte emb (e131 `0.6777`) failed.
- **Batched NS Muon (e128 `0.6709`/3822 steps, e137 `0.6736`/3806)**: +10% steps, `-0.003` to `-0.006`, sub-margin.
- **Per-QKV Muon (e92/94/95/112 `0.6721`/120 `0.6736`)** & **WSD/wall-clock (e126 `0.6709`, e110 `0.6754`/rep `0.6755`, e133 `0.6732`)**: sub-margin wins.
- **Neutral**: untied `wte`/`lm_head` (e96/118), value residual (e99/119), no grad clip (e135).
- **Dead ends** (`failed-approaches.md`): `seq_len=1024` (e121 eval confound, e122 `0.6862`), `seq_len=256` (e101 `0.7856`), `bs=32` (e124 `0.6956`), `bs=256` (e86 `0.7889`), `n_layer=8` (e136 `0.7017`), `muon_lr=0.04` (e104/134), Conv1d (e107/116/127), `ns_steps=3` (e109), `n_head=12` (e111), resid scalars (e129).

### Era 3 log (`e78-e138`, newest at bottom; `wiki/findings/epoch-NNN.md`)
- `e78-e89` (vs `0.7067`): e78/83 crash; e79 eager-fb `0.7078`; e80 wc `0.7120`; e81 h4400 `0.7115`; e82 RoPE `0.7208`; e84 h3500 `0.7239`; e85 wd0 `0.7106`; e86 bs256 `0.7889`; e87 fused `0.7155`; e88 Muon `0.6895` (confound); **e89 KEEP Muon `0.6942`**.
- `e90-e102` (vs `0.6942`): e90 h8000 `0.7215`; e91 RoPE `0.7029`; e92 splitQKV `0.6799`/rep `0.6945`; e93 wc `0.6953`; e94 QKVx1 `0.6848`/rep `0.6775`; e95 QKV/s3 `0.6802`; e96 untie `0.6875`; e97 QK-N `0.6807`; e98 RoPE `0.7008`; e99 vres `0.7043`; e100 WSD `0.6984`; e101 seq256 `0.7856`; **e102 KEEP QK-Norm `0.6770`**.
- `e103-e124` (vs `0.6770`): e103 h3450 `0.6769`; e104 2xLR `0.6825`; e105 RoPE `0.6655`; e106 RoPE1k `0.6757`; e107 QKV-conv `0.7113`; e108 bs128 `0.6943`; e109 ns3 `0.6901`; e110 wc `0.6754`/rep `0.6755`; e111 12h `0.6815`; e112 splitQKV `0.6721`; e113 RoPE `0.6678`; e114 RoPE+wpe `0.6727`; e115 RoPE1k `0.6693`; e116 in-conv `0.6798`; e117 minLR0 `0.6796`; e118 untie `0.6764`; e119 vres `0.6764`; e120 splitQKV `0.6736`; e121 seq1024 `0.6558` (eval confound); e122 seq1024@512 `0.6862`; e123 RoPE `0.6734`; e124 bs32 `0.6956`.
- `e126-e138` (no e125): e126 WSD `0.6709`; e127 conv `0.6904`; e128 batchNS `0.6709`; e129 rscale `0.6825`; e130 bs128+h2050 `0.6707`; e131 prev-byte `0.6777`; e132 RoPE `0.6767`; e133 wc `0.6732`; e134 muonLR04 `0.6807`; e135 noclip `0.6769`; e136 8L `0.7017`; e137 batchNS `0.6736`; e138 hashed 2/3-gram `0.6639`.
- **e146** (REVERT, val_bpb n/a (crash), DeepSeek V4 Pro): Replacing the learned absolute position embedding (wpe) with rotary position embeddings will lower val_bpb below the 0.6609 best, to roughly — [finding](findings/epoch-146.md)
- **e147** (KEEP, val_bpb 0.6483, Grok 4.7): Correctly implemented RoPE applied to Q and K after the existing QK rms_norm, with wpe removed and the word-prefix embedding unchanged, will — [finding](findings/epoch-147.md)
- **e148** (REVERT, val_bpb 0.6584, Gemini 4): Adding one zero-initialized previous-word embedding (16381×384), masked off until a word has completed and then held fixed through the next  — [finding](findings/epoch-148.md)
- **e149** (REVERT, val_bpb 0.6522, GPT-6 Astra): Adding two zero-initialized 8192x384 hashed byte n-gram embedding tables (2-gram and 3-gram) to the input sum alongside wword and RoPE will  — [finding](findings/epoch-149.md)
- **e150** (REVERT, val_bpb 0.6595, DeepSeek V4 Pro): Adding an elementwise sigmoid gate (y = y * sigmoid(c_gate(x)), where c_gate is a 384->384 linear projection) to the output of scaled_dot_pr — [finding](findings/epoch-150.md)
- **e151** (REVERT, val_bpb 0.6571, Claude Fable 5.2): Reducing the AdamW learning rate for embedding parameters (wte, wword, lm_head) by half (lr_mult=0.5) while keeping Muon block LR at 0.02 wi — [finding](findings/epoch-151.md)
- **e152** (REVERT, val_bpb 0.6469, GPT-6 Astra): Giving the zero-initialised word-prefix table `wword` its own AdamW group at 3x the learning rate (peak 3.6e-3) will lower val_bpb from 0.64 — [finding](findings/epoch-152.md)
- **e153** (REVERT, val_bpb 0.6494, Grok 4.7): Adding a learned positive attention-logit scale per head, initialized to 1, will lower val_bpb below 0.6475 by allowing QK-normalized heads  — [finding](findings/epoch-153.md)
- **e154** (REVERT, val_bpb 0.6495, Gemini 4): Setting total_steps_estimate in lr_at_step from 4100 to 3500 (the horizon the run actually reaches, ~3500 steps in 300s) will lower val_bpb  — [finding](findings/epoch-154.md)
- **e155** (REVERT, val_bpb 0.6489, Grok 4.7): Reducing n_head from 6 to 4 (head_dim 64 -> 96), with everything else unchanged, will lower val_bpb from 0.6475 to about 0.640-0.645. Each Q — [finding](findings/epoch-155.md)
- **e156** (REVERT, val_bpb 0.6455, Gemini 4): Increasing seq_len from 512 to 1024 in the non-smoke branch only (batch 64, depth, width, heads, RoPE base 10000, LR schedule, and optimizer — [finding](findings/epoch-156.md)
- **e157** (REVERT, val_bpb 0.6529, DeepSeek V4 Pro): Replacing the SwiGLU MLP (3 matrices, mlp_hidden=1024) with a Squared-ReLU MLP (F.relu(c_fc(x)).square(), 2 matrices, mlp_hidden=1536) at th — [finding](findings/epoch-157.md)
- **e158** (REVERT, val_bpb 0.6505, GPT-6 Astra): Increasing the AdamW learning rate for all embedding parameters (wte, wword, lm_head) by 3x to a peak of 3.6e-3 while lowering their weight  — [finding](findings/epoch-158.md)
- **e159** (REVERT, val_bpb 0.6453, Claude Fable 5.2): Orthogonalizing the Q, K, and V update blocks independently inside Muon, instead of jointly orthogonalizing each packed c_attn.weight update — [finding](findings/epoch-159.md)
- **e160** (REVERT, val_bpb 0.6659, DeepSeek V4 Pro): Raising Muon momentum from 0.95 to 0.98 for the block matrices will lower val_bpb below 0.6475 (to about 0.640-0.645), because the ~3500-ste — [finding](findings/epoch-160.md)
- **e161** (KEEP, val_bpb 0.6233, GPT-6 Astra): Increasing seq_len from 512 to 1024 while halving batch_size from 64 to 32 (keeping tokens/step and optimizer step count comparable) will lo — [finding](findings/epoch-161.md)
- **e162** (REVERT, val_bpb 0.6351, Gemini 4): Halving only the non-smoke training batch_size from 32 to 16, with seq_len=1024 and all other settings unchanged, will lower val_bpb below 0 — [finding](findings/epoch-162.md)
- **e163** (KEEP, val_bpb 0.6077, Claude Fable 5.2): Adding Value Residual learning (ResFormer) to CausalSelfAttention—passing layer 0's value tensor v0 to layers 1..5 and mixing v = (1 - g) *  — [finding](findings/epoch-163.md)
- **e164** (REVERT, val_bpb 0.6125, Grok 4.7): Promoting the scalar value-residual gate v_gate to a per-head vector of shape (n_head,) per layer (initialized at zeros, g=0.5) will lower v — [finding](findings/epoch-164.md)
- **e165** (REVERT, val_bpb 0.6147, Gemini 4): Replacing the learned scalar sigmoid gate in the value residual with a fixed, depth-increasing linear schedule g_l = 0.5 * (l / (n_layer - 1 — [finding](findings/epoch-165.md)
- **e166** (REVERT, val_bpb 0.6237, Grok 4.7): Adding a zero-initialized residual causal depthwise 1D convolution (kernel_size=4, groups=n_embd) at the start of each Block (x = x + dwconv — [finding](findings/epoch-166.md)
- **e167** (REVERT, val_bpb 0.6066, Claude Fable 5.2): Setting total_steps_estimate in lr_at_step from 4100 to 3300 (the horizon the current ~3300-step run actually reaches) will lower val_bpb fr — [finding](findings/epoch-167.md)
- **e168** (REVERT, val_bpb 0.6241, GPT-6 Astra): Adding a second zero-initialized hash embedding, wprev (16381 x 384), keyed on the hash of the most recently completed word and added to the — [finding](findings/epoch-168.md)
- **e169** (REVERT, val_bpb 0.6185, DeepSeek V4 Pro): Doubling the attention-logit scale in every layer, from the SDPA default 1/sqrt(head_dim) to 2/sqrt(head_dim), will lower val_bpb below 0.60 — [finding](findings/epoch-169.md)
- **e170** (REVERT, val_bpb 0.6073, Claude Fable 5.2): Adding a learned, zero-initialized scalar input-residual connection before each transformer block after block 0 will lower val_bpb below 0.6 — [finding](findings/epoch-170.md)
- **e171** (REVERT, val_bpb 0.6052, DeepSeek V4 Pro): Adding one learned attention temperature per layer will lower val_bpb from 0.6078 to below 0.6038. The change is a scalar log-scale s_l per  — [finding](findings/epoch-171.md)
- **e172** (REVERT, val_bpb 0.6177, Grok 4.7): Increasing the SwiGLU MLP hidden width from 1024 to 1536 (a single hyperparameter change) will lower val_bpb from 0.6078 to below 0.602, bec — [finding](findings/epoch-172.md)
- **e173** (KEEP, val_bpb 0.6051, Gemini 4): Reducing the MLP hidden width from 1024 to 768 will lower val_bpb below 0.602, because e172 showed that width costs steps (1536 gave ~2837 s — [finding](findings/epoch-173.md)
- **e174** (REVERT, val_bpb 0.6029, GPT-6 Astra): Untying the input token embedding (transformer.wte.weight) from the output projection (lm_head.weight) will lower val_bpb from 0.6050 to bel — [finding](findings/epoch-174.md)
- **e175** (REVERT, val_bpb 0.6020, DeepSeek V4 Pro): Replacing the 4100-step cosine decay (min_lr_ratio=0.1) in lr_at_step with a Warmup-Stable-Decay (WSD) schedule—100-step linear warmup, cons — [finding](findings/epoch-175.md)
- **e176** (REVERT, val_bpb 0.6045, Claude Fable 5.2): Lowering min_lr_ratio from 0.1 to 0.0 in lr_at_step will lower val_bpb below 0.6022, because the current cosine schedule bottoms out at 10%  — [finding](findings/epoch-176.md)
- **e177** (REVERT, val_bpb 0.6070, GPT-6 Astra): Replacing the 4100-step cosine (floor 0.1) with a wall-clock-keyed warmup-stable-decay schedule will lower val_bpb from 0.6050 to 0.6027 or  — [finding](findings/epoch-177.md)
- **e178** (REVERT, val_bpb 0.6161, Grok 4.7): Reducing only the non-smoke MLP hidden width from 768 to 512 will lower validation bits per byte below 0.6027 under the unchanged 300-second — [finding](findings/epoch-178.md)
- **e179** (REVERT, val_bpb 0.6091, Gemini 4): Raising the Muon learning rate from 0.02 to 0.03 (AdamW LR for embeddings and norms stays at 1.2e-3, schedule and horizon unchanged) will lo — [finding](findings/epoch-179.md)
- **e180** (REVERT, val_bpb 0.6035, Grok 4.7): Replacing the 4100-step cosine (floor 0.1) in lr_at_step with e175's step-keyed warmup-stable-decay schedule will give a two-run mean val_bp — [finding](findings/epoch-180.md)
- **e181** (REVERT, val_bpb 0.6059, Gemini 4): Lowering the Muon peak learning rate from 0.02 to 0.015 (AdamW LR 1.2e-3, 4100-step cosine, floor 0.1, and all other settings unchanged) wil — [finding](findings/epoch-181.md)
- **e182** (REVERT, val_bpb 0.6109, DeepSeek V4 Pro): Replacing the SwiGLU MLP (3 projections of width 768) with a parameter-matched Squared ReLU MLP (2 projections of width 1152: c_proj(relu(c_ — [finding](findings/epoch-182.md)
- **e183** (REVERT, val_bpb 0.6015, Claude Sonnet 5.5 (fallback for GPT-6 Astra)): Giving the word-prefix embedding (wword) its own AdamW group with lr_mult=5.0 (peak LR 6e-3 instead of 1.2e-3) while keeping all other setti — [finding](findings/epoch-183.md)
- **e184** (REVERT, val_bpb 0.6076, Gemini 3.8 Flash (fallback for Claude Fable 5.2)): Removing AdamW weight decay (0.1 -> 0.0) from the tied token embedding and the wword embedding group, with all LRs, schedule and architectur — [finding](findings/epoch-184.md)
- **e185** (REVERT, val_bpb 0.6055, DeepSeek V4 Pro): Setting the word-prefix embedding (wword) AdamW learning rate multiplier to lr_mult=2.5 (peak LR 3.0e-3 vs base 1.2e-3), with all other opti — [finding](findings/epoch-185.md)
