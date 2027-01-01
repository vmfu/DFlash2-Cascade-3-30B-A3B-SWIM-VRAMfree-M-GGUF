---
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
base_model: nvidia/Nemotron-Labs-Cascade-3-30B-A3B
base_model_relation: drafter
pipeline_tag: text-generation
library_name: gguf
tags: [speculative-decoding, dflash2, drafter, draft-model, cascade-3, nemotron, nvidia, swim, vramfree, gguf]
---

# DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-M-GGUF — −25.8 % drafter VRAM at parity

[![License](https://img.shields.io/badge/license-OpenMDW%201.1-blue)](https://huggingface.co/ARRANCORE/DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-M-GGUF/blob/main/LICENSE.md)
[![llama.cpp](https://img.shields.io/badge/runtime-llama.cpp%20%2B%20forks-green)](https://github.com/ggml-org/llama.cpp)
[![GGUF](https://img.shields.io/badge/format-GGUF-lightgrey)](https://huggingface.co/docs/hub/gguf)
[![Target](https://img.shields.io/badge/target-Cascade%203%2030B%20A3B-orange)](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
[![Code](https://img.shields.io/badge/build%20code-GitHub-black)](https://github.com/vmfu/DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-M-GGUF)
[![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FARRANCORE%2FDFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-M-GGUF&query=%24.downloads&label=downloads&color=yellow)](https://huggingface.co/ARRANCORE/DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-M-GGUF?tab=downloads)

<img src="cover.png" alt="Cover slide: −25.8 % drafter VRAM at parity (SWIM-M), x1.19 on code with greedy decoding, quick-start command" width="100%">

<img src="cover.png" alt="Cover slide: −25.8 % drafter VRAM at parity (SWIM-M), x1.19 on code with greedy decoding, quick-start command" width="100%">

A tensor-wise requantization of the [leventct DFlash2 drafter](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2) (528M params, BF16, block 8) for `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`, converted to GGUF and measured on llama.cpp b13724 (stock — the tap is upstream). No training, no new weights: every card is the official body with a per-group allocation (SWIM: Surgical Weight-wise Imatrix Mixed-precision).

**83 MiB of drafter VRAM returned at strict parity** with the plain Q4_K layout (12 pairs, greedy, n_max 7): Δτ −0.6 % (5+/7−) to the reference; −28.1 % vs the official Q4_K_M of the same draft; agent tool-call trajectories −0.4 %; lossless identical to the reference. That is ≈ 14k tokens of f16 context on this target (6 attention layers, 6 KiB per token) or the same amount of MoE compute headroom.

**Speed on the target we measured — a bonus, not the point.** Trunk `netprojects` LayerFit-Q2_0 (2.46 bpw), RTX 4070 Ti SUPER, thinking off, 2 restarts × 4 materials. Under NVIDIA's sampling contract (temperature 1.0, top_p 0.95, top_k −1) the draft gives **no speed-up**: ×0.94 (en-code), ×0.69 (ml-code), ×0.60 (en-prose), ×0.55 (ml-prose). With greedy decoding en-code is **×1.19**, everything else slower. Break-even on this 128-expert MoE target is τ ≈ 2.9 and the drafter reaches 3.6–3.8 only on greedy code (its own card reports 4.02 on a BF16 teacher). Use the draft where it pays — greedy code, or a less quantized target — and use this card to spend 83 MiB less on it.

## Quick start

llama.cpp **b13724 or newer, stock** (`nemotron_h_moe` already records its layer inputs for drafts — no patch). Then:

```bash
llama-server -m Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0.gguf -ngl 99 -c 32768 \
  --model-draft DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-M-GGUF.gguf --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-p-min 0 --n-gpu-layers-draft 99 \
  --temp 1.0 --top-p 0.95 --top-k -1 --min-p 0 --alias cascade-3-30b
```

Two lane notes we measured: `--top-k 20` instead of `-1` makes the trunk 163 → 214 t/s (the top_p chain over 131k logits is a 34 % tax on this target; the pair pays it n+1 times per round); the drafter pays only at τ > 2.9 — check `/metrics` before you keep it on.

*If the card saves you VRAM, tap ♥ on the Hub — it tells us the measurement was worth reading.*

## Pick a card

| Card | Draft VRAM, MiB | saved vs reference | Δτ vs reference |
|---|---:|---:|---|
| ★ DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-M-GGUF — attention output IQ3_XXS; attention q/k/v, fc, conv_proj, selector_hidden IQ4_NL; selectors Q3_K; FFN down IQ2_XXS; FFN gate/up IQ4_NL (all IQ types with an on-policy importance matrix) | 237.8 | −25.8 % | −0.6 % (5+/7−), parity |
| DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-L-GGUF — FFN down Q3_K, gate/up Q4_0 | 285.5 | −11.0 % | −0.2 % (3+/3−), parity |
| DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-candidate-combo3-GGUF — Q3_K/Q4_0 instead of the IQ types | 240.4 | −25.0 % | −0.6 % (4+/6−), parity |
| reference — our Q4_K (llama-quantize fallbacks Q5_0/Q4_0) | 320.7 | — | base |

τ = accepted tokens per verification round including the bonus token; greedy targets and drafts, n_max 7 (the draft's native block 8), thinking off; 12 pairs = 12 materials × 1 restart (greedy τ is deterministic: restarts are identical); «parity» = |Δτ| < 3 % with signs on both sides. Noise is written as noise.

![Drafter VRAM by card](diagrams/vram.svg)

## Why it works

- **MiB = context or compute headroom.** On a 16 GB card the Q2_0 trunk (9265 MiB of weights) leaves room for a 32k window and the drafter; every MiB not spent on the drafter is 14k f16 context tokens here.
- **Mixed precision by measurement.** Each tensor group was lowered alone and kept only at parity; the FFN and attention carry the saving with an importance matrix collected on-policy by the drafter itself in a live speculative session. The block-256 types (Q3_K, IQ2/IQ3) cannot land on this draft's 2688-wide tensors — those groups take IQ4_NL (block 32); the selectors (256-wide) take Q3_K.
- **Profile before quantization.** The trunk alone runs at 163 t/s (contract) / 214 t/s (greedy); a verification round on the 128-expert MoE costs ≈ 2.9 trunk steps, so the draft pays only above τ 2.9. n_max 7 vs 5 vs 3 and `--spec-draft-p-min` were measured (below); cards are compared at n_max 7, greedy.

## What we measured (and what we did not)

Materials: `ml-code` / `ml-prose` are multilingual (non-English) prompts, languages not named; `en-code` / `en-prose` are English prompts; `-2` = the second prompt of that kind.

- Target `netprojects` LayerFit-Q2_0 (sha256 `e380f1c09332118e…`), RTX 4070 Ti SUPER 16 GB, llama.cpp b13724. The reference layout accepts **τ 3.63** on en-code, 2.61 on ml-code, 1.81 on en-prose (greedy, n_max 7) — **−9.7 % vs the 4.02 the drafter's own card reports on a BF16 teacher**: a 2.5-bit target hands the draft features it was not trained on. Every card here is compared with the reference on the same lane.
- Not measured here: a higher-precision target (Q2_0_M, Q8_0, BF16), thinking-on agent sessions at depth, other GPUs.
- Negative results stay in the record: thinking on makes the draft worse (×0.84 on code, ×0.65–0.78 on prose); `--spec-draft-p-min 0.3` costs more than it saves; the second public drafter (latencylabs, 6 taps) is weaker on the same cells (τ 3.30 vs 3.63 en-code greedy).

![Speed-up vs trunk](diagrams/speed.svg)

<details>
<summary>Methodology: profile, sensitivity map, FFN curve, combination, agents, lossless</summary>

### Profile (think off, 400 tokens, 1 restart × 3 materials)

| configuration | en-code | ml-code | en-prose |
|---|---:|---:|---:|
| trunk-s | 164 t/s | 159 t/s | 160 t/s |
| trunk-k20 | 216 t/s | 215 t/s | 216 t/s |
| trunk-greedy | 215 t/s | 214 t/s | 214 t/s |
| n7p | 151 t/s (τ 2.64) | 112 t/s (τ 1.83) | 100 t/s (τ 1.54) |
| n7p-k20 | 267 t/s (τ 3.80) | 123 t/s (τ 1.60) | 118 t/s (τ 1.54) |
| n7g | 265 t/s (τ 3.80) | 196 t/s (τ 2.66) | 139 t/s (τ 1.85) |
| n5g | 265 t/s (τ 3.44) | 203 t/s (τ 2.54) | 154 t/s (τ 1.85) |
| n3g | 249 t/s (τ 2.78) | 196 t/s (τ 2.15) | 156 t/s (τ 1.64) |
| n7g-pmin03 | 211 t/s (τ 3.56) | 160 t/s (τ 3.21) | 104 t/s (τ 1.86) |
| n7p-prob | 160 t/s (τ 2.91) | 106 t/s (τ 1.77) | 111 t/s (τ 1.82) |

### Sensitivity map (one group at a time on the FFN-Q3_K base, greedy, n_max 7, 9 pairs)

| group | what actually changed | MiB | Δτ vs reference | Δτ vs base | class |
|---|---|---:|---:|---:|---|
| FFN Q3_K (base) | ffn_down Q3_K, gate/up Q4_0 | 285.5 | −0.2 % (3+/3−) | — () | base |
| + attention | attn_output Q3_K, q/k/v Q4_0 | 271.1 | −0.4 % (3+/4−) | −0.3 % (2+/5−) | PARITY |
| + fc | fc Q4_0 | 281.2 | −0.9 % (3+/3−) | −0.7 % (2+/5−) | PARITY |
| + conv_proj | conv_proj Q4_0 | 283.3 | −0.6 % (3+/4−) | −0.4 % (2+/4−) | PARITY |
| + selectors | selectors Q3_K | 277.0 | −0.2 % (3+/4−) | 0.0 % (4+/3−) | PARITY |
| + selectors (hold) | selectors Q6_K | 302.0 | −0.3 % (3+/3−) | −0.2 % (2+/3−) | PARITY |
| + selectors (hold) | selectors Q5_K | 293.5 | −0.2 % (2+/3−) | −0.0 % (1+/2−) | PARITY |

### FFN curve with the on-policy importance matrix (9 pairs each)

| FFN | MiB | Δτ vs reference | Δτ vs base | class |
|---|---:|---:|---:|---|
| down IQ3_XXS | 304.2 | −0.2 % (4+/4−) | 0.0 % (4+/4−) | PARITY |
| down IQ2_XXS | 292.7 | −0.3 % (5+/3−) | −0.1 % (3+/5−) | PARITY |
| down IQ2_XXS + gate/up IQ4_NL | 269.7 | −0.1 % (3+/6−) | 0.1 % (4+/4−) | PARITY |
| down IQ3_XXS + gate/up IQ4_NL | 281.2 | −0.4 % (3+/5−) | −0.2 % (4+/4−) | PARITY |
| down IQ2_XS + gate/up IQ4_NL | 272.6 | −0.6 % (3+/5−) | −0.4 % (3+/4−) | PARITY |

### Combination (12 pairs = 12 materials × 1 restart, greedy deterministic), agents, lossless

- vs reference: Δτ −0.6 % (5+/7−), PARITY; per-position acceptance 47.1, 31.1, 22.1, 16.1 vs 47.0, 31.6, 23.0, 16.1.
- agents (tool calls, greedy, once): τ 3.263 vs 3.276 (−0.4 %), decode 243.8 vs 241.9 t/s, 40 vs 40 tool calls — same trajectories.
- lossless (greedy, draft + target vs target alone, thinking on): 4 near-ties, 1 early divergence (EARLY-DIVERGE en-prose) — identical classes and prefix lengths to the reference layout: the one early divergence is the engine's on a quantized target, not the card's.
- tap indexing (HF id + 1 vs HF id vs −1): τ p1 2.77, p0 2.68, pm 2.60 — within noise; the convention of llama.cpp's converters is kept.

### Importance matrix

`lowvram/DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-imatrix-onpolicy.dat`: 48 tensors, 1118509 accumulations, sha256 `3010066a5db03739`; collected by the draft in a live speculative session on the reference card (24 profile requests in 6 materials + two 12.8k-token contexts, on-policy, thinking off).

### Speed vs trunk (think off, 2 restarts × 4 materials)

| mode | en-code | ml-code | en-prose | ml-prose |
|---|---:|---:|---:|---:|
| NVIDIA contract | ×0.94 (154/163 t/s, τ 2.74) | ×0.69 (107/154 t/s, τ 1.76) | ×0.60 (95/158 t/s, τ 1.53) | ×0.55 (67/121 t/s, τ 1.09) |
| contract + top_k 20 | ×0.98 (210/214 t/s, τ 2.92) | ×0.58 (123/212 t/s, τ 1.61) | ×0.57 (120/212 t/s, τ 1.58) | ×0.42 (90/214 t/s, τ 1.13) |
| greedy | ×1.19 (255/214 t/s, τ 3.63) | ×0.90 (192/214 t/s, τ 2.61) | ×0.65 (138/214 t/s, τ 1.81) | ×0.43 (92/215 t/s, τ 1.15) |

</details>

## Files and SHA-256

| file | bytes | SHA-256 |
|---|---:|---|
| DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-reference-GGUF.gguf | 344117728 | `2de9735b6514d2b61c3481ec199a8646e8df8917475ad0073d1104c4d7ac88d0` |
| DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-L-GGUF.gguf | 307238368 | `f621167dd29359477913743bff668620927af39da1ce5f0637cd4ca07333b91a` |
| DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-M-GGUF.gguf | 257274624 | `83ab72feac3a292bc9dbd790d30c22460959502ec06e273ba811d50eea10c0ba` |
| DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-candidate-combo3-GGUF.gguf | 259941120 | `20edb49c1801a52ab51bb589465463b0b3e9193f33eb1920801c8dbc1f289f78` |

Source: leventct `model.safetensors` (sha256 `79bee6fb7c61b70c`); tokenizer copied byte for byte from the target GGUF. Our conversion was cross-checked against an independent GGUF of the same draft (norms equal to 1e-14, all DFlash metadata equal). Build everything yourself with `lowvram/build_cards.py` (converts the safetensors, then quantizes; reproduces the files byte for byte — verified: tensors identical, the only KV difference is the imatrix file name).

Code, measurements and the build script: [github.com/vmfu/DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-M-GGUF](https://github.com/vmfu/DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-M-GGUF).

## License

OpenMDW-1.1 (LICENSE.md). The cards are derivatives of the draft, which is a derivative of the target. Draft: leventct. Target: NVIDIA. GGUF conversion, layouts, importance matrix, measurements and text: ARRANCORE.
