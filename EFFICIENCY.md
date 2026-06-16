# Efficiency note — sub-quadratic attention for fixed-budget autoresearch

Context for agents iterating on `train.py`. In this repo each experiment has a **fixed 5-minute wall-clock
budget** and is scored by **val_bpb**. So *throughput* (tokens/steps trained per 5 min) directly affects the
achievable val_bpb. Attention choice changes that throughput a lot at longer context.

## Measured (RTX 4090, bf16, d=256, 4 layers, batch 1; forward time/peak mem vs seq len L)
flash-linear-attention `DeltaNet` (O(L) compute) vs standard causal attention with FlashAttention (O(L²) compute):

| L | DeltaNet ms / GB | FlashAttn-TF ms / GB | TF/DeltaNet time |
|---|---|---|---|
| 8192 | 3.8 / 0.46 | 2.1 / 0.23 | 0.55× |
| 32768 | 6.9 / 0.55 | 18.5 / 0.42 | 2.7× |
| 65536 | 14.8 / 0.67 | 65.4 / 0.67 | 4.4× |
| 131072 | 31.2 / 1.15 | 244 / 1.17 | **7.8×** |

- **FlashAttention makes *memory* O(L), but compute stays O(L²)**. Linear-attention family (DeltaNet/GLA/
  RetNet, gated DeltaNet, Titans) is O(L) in *both* → at long context it trains many more steps per fixed
  budget. Crossover ~16–32K tokens; ~8× faster at 128K.
- **Inference**: linear/Titans keep an O(1) recurrent state (no growing KV cache) — constant memory at any
  length. (Not directly scored here, but relevant for deploying the resulting model.)
- Accuracy caveat: pure linear attention is weak at exact associative recall (MQAR); **gated variants
  (DeltaNet / GatedDeltaNet / RetNet / Titans) recover it** (recall 1.0 in our small-scale validation),
  while plain linear plateaus. So prefer gated/delta variants, not vanilla linear.

## Suggested experiments for `train.py`
1. Replace/augment `CausalSelfAttention` with a **chunked linear-attention** block (see
   `reference/linear_attention.py` for a self-contained, dependency-free starting point). Keep rotary/GQA/
   value-embeddings as in the current block; swap only the token-mixing core.
2. Or use a vetted kernel: `flash-linear-attention` (`pip install flash-linear-attention`) —
   `DeltaNet`/`GatedDeltaNet`/`MultiScaleRetention` (needs bf16). `titans-pytorch` for Titans.
3. Hypothesis to test: at the fixed 5-min budget, a sub-quadratic mixer trains more tokens → lower val_bpb,
   especially if you also raise sequence length. Measure val_bpb vs the softmax baseline at equal budget.

## Provenance / reproduction
Numbers from on-prem single-GPU experiments in
[hongsw/pi-agent-webservice-kit](https://github.com/hongsw/pi-agent-webservice-kit)
(`packages/growing-memory/efficiency_bench.py`, `tutorial/autoresearch/{COMPARE3,RECURRENT,FLA_VALIDATION}.md`).
This is a generalization of the same single-GPU autoresearch idea toward edge/long-context.
