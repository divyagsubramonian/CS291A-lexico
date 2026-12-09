# Lexico as an Inverted Index Over the KV Cache

**CS 291A: Neural IR** 
By: Divya Subramonian, Arjun Chopra

We (1) reproduce **Lexico** KV-cache compression on Llama-3.2-3B-Instruct,
(2) reuse Lexico's sparse codes as an **inverted index** (atom --> tokens) to retrieve the tokens each query
should attend to, and (3) test **DeepSeek CSA2-style cross-layer reuse** of those selections.

Everything in this folder is written to implement Lexico + CSA2. The only changes to the original Lexico code are
`lexico/dictionary_learning/utils.py` and `examples/lm_eval_harness.py`.

## Files

| File | What it does |
|---|---|
| `setup/setup_env.sh` | Environment template (paths, venv, HF cache). Copy to `~/lexico_setup.sh`. |
| `setup/register_dictionaries.py` | Adds trained dictionaries (and sparsity aliases) to `lexico/path_to_dictionary.json`. |
| `capture_kv.py` | Runs the plain HF model on retrieval prompts and saves **post-RoPE keys and queries** for every layer (where Lexico compresses). Tasks: `niah`, `multikey`, `hotpot`. |
| `eval_atom_index.py` | OMP-compresses the captured keys with a Lexico dictionary, builds the atom inverted index, retrieves top-k tokens by walking the top-m atoms' posting lists, and compares against exact attention. |
| `eval_cross_layer_reuse.py` | One shared selection per layer (as in DeepSeek's indexer); measures adjacent-layer overlap and the cost of reusing a layer's selection for the next r−1 layers. Metrics on middle-of-context tokens only. |
| `make_tables_and_figures.py` | Rebuilds every table (`results/tables.md`) and figure (`results/figures/`) from the summary files. |
| `jobs/00_…05_*.sbatch` | Slurm jobs, numbered in the order we ran them. |
| `results/gsm8k_results.csv` | GSM8K scores collected from the lm_eval outputs. |
| `results/summaries/` | Small `*_summary.json` files from the retrieval and reuse runs. |
| `legacy/capture_single_niah.py` | First single-prompt capture (used for Table 2 in the report); `capture_kv.py --task niah` supersedes it. |

## Environment

* UCSB CSC Pod cluster, 1× NVIDIA V100 32 GB per job, Slurm partition `gpu`.
* Python 3.11 venv; `torch 2.14.1+cu126`, `transformers 4.49.0`, `lm_eval`, `datasets`, `tensorboard`
  (exact versions: `requirements-experiments.txt`, from `pip freeze`).
* **V100 note:** default CUDA 13 torch wheels drop compute capability 7.0. Install
  `pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126` and re-check
  `torch.__version__` ends in `+cu126` after any later `pip install`.
* Llama 3.2 is gated: request access on Hugging Face and save a token to `$HF_HOME/token`
  (never commit it).

## Reproduce

```bash
cp ir_experiments/setup/setup_env.sh ~/lexico_setup.sh    # edit S/REPO if needed
source ~/lexico_setup.sh
cd $REPO/ir_experiments/jobs
sbatch 00_gpu_check.sbatch
# 1) dictionaries (N = 4096 atoms, 20 epochs)
sbatch 01_train_dictionary.sbatch meta-llama/Llama-3.2-3B-Instruct 4096 8 20
sbatch 01_train_dictionary.sbatch meta-llama/Llama-3.2-3B-Instruct 4096 24 20
# 2) GSM8K, 200 questions, 5-shot, fp16
sbatch 03_eval_gsm8k_fullcache.sbatch
for s in 8 12 16 24; do sbatch 02_eval_gsm8k_lexico.sbatch $s; done
python ../setup/register_dictionaries.py --alias 16=24 && sbatch 02_eval_gsm8k_lexico.sbatch 16 dict24
#    (after it finishes: python ../setup/register_dictionaries.py --alias 16=8)
# 3) retrieval experiments
sbatch 04_retrieval_capture_and_eval.sbatch
# 4) cross-layer reuse
sbatch 05_cross_layer_reuse.sbatch
# 5) tables + figures
cd .. && python make_tables_and_figures.py --retrieval $S/ir_results/retrieval --reuse $S/ir_results/reuse --out results
```

Large outputs (`$S/caches`, `*_codes.pt`, `*_rows.csv`, dictionaries, TensorBoard runs) stay out of the repo.

## Method Summary

Lexico stores each post-RoPE key as `k ≈ Σ_j c_j d_{a_j}` with `s` atoms from a per-layer dictionary
`D ∈ R^{128×4096}`. Attention scores are then `q·k ≈ Σ_j c_j (q·d_{a_j})`, i.e. Lexico already computes
**atom scores** `a = qᵀD` and multiplies them against every token's code. We invert the codes into 
posting lists (atom --> (token, coefficient)), take the `m` atoms with the largest `|a_i|`, walk only
their lists, and keep the top-`k` partially scored tokens.

"Index searched" = share of postings walked. Baselines: exact attention (oracle), Lexico's full scan,
recent-k, and sink+recent (first 4 + last k−4 tokens, StreamingLLM-style).

## Main results (Llama-3.2-3B-Instruct, N = 4096)

* **Compression (GSM8K):** full cache 0.64; s=12 (14.8% memory) 0.63; s=16 0.67–0.68; s=24 0.68;
  s=8 (10.2%) drops to 0.415. A dictionary trained at s=8 or s=24 gives the same accuracy at s=16.
* **Index retrieval (RULER-style needle, k=128):** searching ~30% of the index finds the needle
  0.85–0.89 of the time (s=24, 4K–16K); ~10–12% degrades with length (0.75 --> 0.58);
  sink+recent never finds it (0.00).
* **Lookalike needles:** index (30%) finds the target 0.68 vs. 0.93 for exact attention, with the same
  target/lookalike preference (~1.6x).
* **HotpotQA:** index + 128-token buffer recovers 74% (m=256) to 100% (m=1024) of exact attention's
  weight on gold passages; sink+recent 0%.
* **Cross-layer reuse:** adjacent layers share ~60% of their top-128 middle tokens (10–50% in layers 0–7,
  70–80% later). Searching every 4th layer with the 30% index (≈7.5% of the full search work) still finds
  the needle in ~92% of needle layers (8K and 16K) and keeps ~87% of exact middle-attention coverage.

## Limitations

1. Llama only (the public Lexico code has no Qwen/Mistral modeling file)
2. RULER-style prompts rather than the official RULER generator
3. HotpotQA measured at a single query position
4. Retrieval quality only (no end-to-end decoding with index-only attention)
5. Top-m atom selection is a simplified form of WAND/MaxScore
6. One model size (3B), single prompt per needle setting

## AI Disclosure
We utilized Claude Code to assist in implementing our source code and analyzing the results. All commits to this repository and the entirety of our project report were written by hand by our group members (Divya and Arjun).
