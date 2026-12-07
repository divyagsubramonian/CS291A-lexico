#!/bin/bash
#SBATCH -J lexico-retrieval
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH -o %x-%j.out
# Retrieval experiments (atom inverted index vs. exact attention)
#   1) capture post-RoPE keys/queries: RULER-style single needle (4K/8K/16K x depth 10/50/90%),
#      multi-key needles with lookalikes (8K, 3 prompts), HotpotQA distractor (30 questions)
#   2) evaluate the index at s = 8, 16 (s8 dictionary) and 24 (s24 dictionary)

source ~/lexico_setup.sh
cd $REPO/ir_experiments
DICTS=$REPO/lexico/dictionary_learning/dictionaries
D8=$DICTS/meta-llama_Llama-3.2-3B-Instruct_N_4096_s_8.pt
D24=$DICTS/meta-llama_Llama-3.2-3B-Instruct_N_4096_s_24.pt
C=$S/caches; OUT=$S/ir_results/retrieval
mkdir -p $OUT $C/niah $C/multikey $C/hotpot

python capture_kv.py --task niah     --contexts 4096,8192,16384 --depths 0.1,0.5,0.9 --out_dir $C/niah
python capture_kv.py --task multikey --contexts 8192 --n_examples 3 --out_dir $C/multikey
python capture_kv.py --task hotpot   --n_examples 30 --out_dir $C/hotpot

evals () {   # $1 = cache file(s), $2 = output name
  python eval_atom_index.py --cache $1 --dict $D8  --s 8  --out_prefix $OUT/$2_s8
  python eval_atom_index.py --cache $1 --dict $D8  --s 16 --out_prefix $OUT/$2_s16
  python eval_atom_index.py --cache $1 --dict $D24 --s 24 --out_prefix $OUT/$2_s24
}
for f in $C/niah/*.pt; do evals "$f" "$(basename $f .pt)"; done
evals "$C/multikey/*.pt" multikey_8k
evals "$C/hotpot/*.pt"   hotpot
echo "ALL DONE"
