# Tensor allocation

Groups: FFN gate/up = blk.*.ffn_{gate,up} (10 tensors, 385M params), FFN down (5, 192M), attention = attn_{q,k,v,output} (20, 126M), fc (1, 72M), conv_proj (10, 18M), selector_hidden (1, 0.7M), selectors = selector_{predecessor,successor} (2, 67M); 1-D norms and conv bases stay F32 (32 tensors).

Types whose block is 256 (Q2_K, Q3_K, IQ2_*, IQ3_*) cannot land on the 2688- and 13440-wide tensors (gate/up, attn k/v, conv_proj, fc, selector_hidden): llama-quantize falls back; those groups take block-32 types (IQ4_NL, Q4_0, Q5_0).

| card | FFN down | FFN gate/up | attn output | attn q/k/v | fc | conv_proj | selectors | MiB | saved vs our Q4_K |
|---|---|---|---|---|---|---|---|---:|---:|
| reference (Q4_K) | q4_k | q5_0 | q4_k | q5_0 | q5_0 | q5_0 | q4_k+q5_0 | 320.7 | — |
| SWIM-L | q3_k | q4_0 | q4_k | q5_0 | q5_0 | q5_0 | q4_k+q5_0 | 285.5 | −11.0 % |
| candidate-combo3 | iq2_xxs | iq4_nl | q3_k | q4_0 | q4_0 | q4_0 | q3_k+q5_0 | 240.4 | −25.0 % |
| SWIM-M | iq2_xxs | iq4_nl | iq3_xxs | iq4_nl | iq4_nl | iq4_nl | iq4_nl+q3_k | 237.8 | −25.8 % |
