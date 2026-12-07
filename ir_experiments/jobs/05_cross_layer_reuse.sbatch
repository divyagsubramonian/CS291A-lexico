#!/bin/bash
#SBATCH -J lexico-reuse
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o %x-%j.out
# DeepSeek CSA2-style cross-layer reuse on the caches from 04

source ~/lexico_setup.sh
cd $REPO/ir_experiments
DICTS=$REPO/lexico/dictionary_learning/dictionaries
D8=$DICTS/meta-llama_Llama-3.2-3B-Instruct_N_4096_s_8.pt
D24=$DICTS/meta-llama_Llama-3.2-3B-Instruct_N_4096_s_24.pt
C=$S/caches; OUT=$S/ir_results/reuse
mkdir -p $OUT
python eval_cross_layer_reuse.py --cache $C/niah/niah_8k_d50.pt  --dict $D8  --s 16 --out_prefix $OUT/niah_8k_s16
python eval_cross_layer_reuse.py --cache $C/niah/niah_8k_d50.pt  --dict $D24 --s 24 --out_prefix $OUT/niah_8k_s24
python eval_cross_layer_reuse.py --cache $C/niah/niah_16k_d50.pt --dict $D8  --s 16 --out_prefix $OUT/niah_16k_s16
python eval_cross_layer_reuse.py --cache $C/multikey/*.pt       --dict $D8  --s 16 --out_prefix $OUT/multikey_s16
python eval_cross_layer_reuse.py --cache $C/hotpot/*.pt         --dict $D8  --s 16 --out_prefix $OUT/hotpot_s16
echo "ALL DONE"
