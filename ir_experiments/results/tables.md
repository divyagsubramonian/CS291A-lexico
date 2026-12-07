# Results tables

### Table 1. KV-cache compression vs. GSM8K accuracy (Llama-3.2-3B-Instruct, 200 q, 5-shot)

| Method | Dict. trained at | s | Bytes/vector | Memory | Recon. err | Flexible | Strict |
|---|---|---|---|---|---|---|---|
| full cache | – | – | 256 | 100.0% | – | 0.640 | 0.630 |
| lexico | 8 | 8 | 26 | 10.2% | 0.51 | 0.415 | 0.390 |
| lexico | 8 | 12 | 38 | 14.8% | – | 0.630 | 0.575 |
| lexico | 8 | 16 | 50 | 19.5% | 0.37 | 0.670 | 0.625 |
| lexico | 24 | 16 | 50 | 19.5% | – | 0.680 | 0.615 |
| lexico | 24 | 24 | 74 | 28.9% | 0.21 | 0.680 | 0.675 |

*stderr ≈ ±0.034; bytes/vector = 3s+2 (Lexico) vs 128×2 (fp16).*

### Table 2. Needle found vs. share of the index searched (single needle, 8K, depth 50%, s=16, k=128)

| Method | Atoms walked m | Index searched | Needle found |
|---|---|---|---|
| Index | 16 | 4.1% | 0.20 |
| Index | 64 | 6.9% | 0.31 |
| Index | 256 | 12.4% | 0.54 |
| Index | 1024 | 30.5% | 0.84 |
| Lexico full scan | 4096 | 100% | 0.94 |
| Sink + recent | – | 0% | 0.00 |

### Table 3. Needle found vs. context length (k=128, mean over depths 10/50/90%)

| Method | s | Index searched (8K) | 4K | 8K | 16K |
|---|---|---|---|---|---|
| Index, m=1024 | 24 | 27.1% | 0.89 | 0.88 | 0.85 |
| Index, m=1024 | 16 | 30.5% | 0.86 | 0.83 | 0.79 |
| Index, m=256 | 24 | 9.7% | 0.75 | 0.68 | 0.58 |
| Index, m=256 | 16 | 12.4% | 0.65 | 0.53 | 0.43 |
| Sink + recent | – | 0% | 0.00 | 0.00 | 0.00 |

### Table 4. Needle found by depth (s=24, m=1024, k=128)

| Context | Depth 10% | Depth 50% | Depth 90% |
|---|---|---|---|
| 4K | 0.88 | 0.88 | 0.90 |
| 8K | 0.86 | 0.89 | 0.89 |
| 16K | 0.83 | 0.85 | 0.86 |

### Table 5. Multi-key needles with lookalikes (8K WikiText, 6 keys, 3 prompts, s=16, k=128)

| Method | Index searched | Target found | Lookalike found | Target ÷ lookalike |
|---|---|---|---|---|
| Full attention (oracle) | – | 0.93 | 0.60 | 1.6× |
| Lexico full scan | 100.0% | 0.87 | 0.59 | 1.5× |
| Index, m=1024 | 30.4% | 0.68 | 0.43 | 1.6× |
| Index, m=256 | 12.0% | 0.30 | 0.20 | 1.5× |
| Sink + recent | 0.0% | 0.00 | 0.00 | – |

### Table 6. HotpotQA distractor setting (30 questions, 10 passages, s=16, k=32)

| Method | Index searched | Attention on gold passages | % of full attention's |
|---|---|---|---|
| Full attention (oracle top-k) | – | 0.023 | 100.0% |
| Lexico full scan | 100.0% | 0.022 | 95.7% |
| Index, m=256 | 11.5% | 0.011 | 48.9% |
| Index, m=1024 | 29.6% | 0.019 | 81.4% |
| Index + 128-token buffer, m=256 | 11.5% | 0.017 | 71.2% |
| Index + 128-token buffer, m=1024 | 29.6% | 0.023 | 98.3% |
| Sink + recent | 0.0% | 0.000 | 0.0% |

*Measured at the last prompt token, where full attention gives gold passages only ~2% of its weight.*

### Table 7. Cross-layer reuse (s=16, k=128, one shared selection per layer, middle tokens only). Cells: middle-attention coverage / needle found (HotpotQA: gold recovered)

| Test | Selection | Every layer (r=1) | Every 2nd (r=2, 50% saved) | Every 4th (r=4, 75% saved) |
|---|---|---|---|---|
| Needle 8K | Exact | 0.44 / 0.99 | 0.42 / 1.00 | 0.40 / 0.92 |
| Needle 8K | Index m=1024 | 0.41 / 0.99 | 0.40 / 1.00 | 0.38 / 0.92 |
| Needle 8K | Index m=256 | 0.35 / 0.95 | 0.34 / 0.95 | 0.33 / 0.92 |
| Needle 8K | Random | 0.02 / 0.02 |  |  |
| Needle 16K | Exact | 0.40 / 1.00 | 0.38 / 1.00 | 0.37 / 0.92 |
| Needle 16K | Index m=1024 | 0.36 / 1.00 | 0.35 / 1.00 | 0.34 / 0.92 |
| Needle 16K | Index m=256 | 0.28 / 0.85 | 0.27 / 0.79 | 0.26 / 0.67 |
| Needle 16K | Random | 0.01 / 0.01 |  |  |
| Lookalikes 8K | Exact | 0.36 / 0.96 | 0.34 / 0.95 | 0.32 / 0.94 |
| Lookalikes 8K | Index m=1024 | 0.33 / 0.93 | 0.31 / 0.94 | 0.29 / 0.94 |
| Lookalikes 8K | Index m=256 | 0.25 / 0.59 | 0.24 / 0.60 | 0.23 / 0.64 |
| Lookalikes 8K | Random | 0.02 / 0.02 |  |  |
| HotpotQA | Exact | 0.55 / 0.57 | 0.52 / 0.54 | 0.49 / 0.51 |
| HotpotQA | Index m=1024 | 0.52 / 0.52 | 0.50 / 0.49 | 0.47 / 0.46 |
| HotpotQA | Index m=256 | 0.46 / 0.41 | 0.44 / 0.39 | 0.42 / 0.38 |
| HotpotQA | Random | 0.11 / 0.11 |  |  |
