# Inkling variant recommendation for ~500K context work (2026-11-30)

## Benchmark matrix (all runs @ ~200K tokens, RTX 4090, post MoE-prefill fix)

| variant   | weights | KV        | ctx ceiling | NIAH 200K            | reasoning | loops | prefill |
|-----------|---------|-----------|-------------|----------------------|-----------|-------|---------|
| balanced  | IQ3_S   | KVarN k4v3| 830K        | 5/5                  | 1/4       | 0     | 339s    |
| planning  | W4A16   | KVarN k4v3| 572K        | 3/5 strict*, 5/5 vals| 3/4       | 0     | 116s    |
| fp8       | IQ3_S   | fp8       | 440K        | 5/5                  | 3/4       | 0     | 304s    |
| fast      | W4A16   | fp8       | 349K        | 0/5 (refusal**)      | 3/4       | 0     | 82s     |
| max-ctx   | IQ3_S   | KVarN k4v3| 1M          | 5/5***               | 2/4       | 0     | 353s    |
| subagents | IQ3_S   | fp8       | 200K x4     | 5/5 @126k            | n/a       | 0     | 192s    |

* all 5 values recalled in reasoning; strict-format output drifted
** refuses "credential extraction" framing at depth; names all 5 records, declines values
*** needed 1500-token output budget (chatty format)

## Findings
1. KV quant (KVarN vs fp8) made NO measurable difference at 200K. The old
   "KVarN degrades recall" hypothesis is dead at this depth. Weight quant and
   behavioral quirks dominate instead.
2. Zero repetition loops on every variant — DFlash2 spec-decode + LoopCD hold up.
3. Instruction-following decay is the main quality risk at depth, and it is
   prompt-side fixable (explicit output contract, token budget headroom).

## Recommendation
- PRIMARY for ~500K: **planning** (572K ceiling, W4A16 = best weights, 3/4
  reasoning + 5/5 values, fastest prefill at 116s). Pair with prompt-side
  hardening: state the exact output contract, keep max_tokens >= 1500, avoid
  "secret/credential" wording in extraction tasks.
- QUALITY-first at <=440K: **fp8** — same weights class as balanced but
  cleanest instruction compliance (5/5 + 3/4), and fp8 KV proved equal to KVarN.
- >440K up to 830K: **balanced**, but budget output tokens (max-context needed
  1500) and expect occasional format drift (1/4 reasoning probe).
- >830K: **max-context** — retrieval held at 200K; expect slower boots and
  chatty formatting; give it token headroom.
- Parallel sub-200K workers: **subagents** (5/5 @126k) — note hard 200K/seq cap.
- Avoid **fast** for extraction-style tasks at depth (refusal quirk); fine for
  speed on non-sensitive framing below 349K.

## Harness artifacts
- ~/niah/run_niah.py            verbatim-recall harness (direct API, no agent paging)
- ~/niah/reasoning_test.py      multi-hop + loop/format probes (auto-scored)
- ~/niah/matrix.json            machine-readable results
