# Changelog

## 1.0.0 (2027-01-01)

- First SWIM release of the leventct DFlash2 drafter for Cascade-3-30B-A3B: GGUF conversion cross-checked against an independent one, reference Q4_K, SWIM-L, SWIM-M (−25.8 %% vs our Q4_K, −28.1 %% vs the official Q4_K_M), a measured candidate.
- Measurements on llama.cpp b13724 (stock), target LayerFit-Q2_0: profile (n_max, p_min, draft sampling, top_k, -ub, KV type), sensitivity map, FFN curve with an on-policy importance matrix, combination (12 pairs = 12 materials x 1 restart, greedy deterministic), agent trajectories (once), lossless, speed vs trunk by mode.
- Honest headline: on this 2.46-bpw target the draft gives no speed-up under NVIDIA's sampling contract (x0.94-0.55) and x1.19 on ml-code with greedy decoding; the card is a VRAM saving at parity.
