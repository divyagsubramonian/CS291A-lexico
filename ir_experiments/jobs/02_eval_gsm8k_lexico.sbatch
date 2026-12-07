#!/bin/bash
#SBATCH -J lexico-eval
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -o %x-%j.out
# GSM8K (200 questions, 5-shot, fp16) with the Lexico cache --> sbatch 02_eval_gsm8k_lexico.sbatch <s> [tag]
# Which dictionary is used for sparsity s is set in lexico/path_to_dictionary.json:
#   s=8,12,16 -> s8 dictionary (default aliases), s=24 -> s24 dictionary
#   s=16 with the s24 dictionary: python ../setup/register_dictionaries.py --alias 16=24, then
#   sbatch 02_eval_gsm8k_lexico.sbatch 16 dict24 (and --alias 16=8 afterwards)

SP=$1; TAG=${2:+_$2}
source ~/lexico_setup.sh
mkdir -p $S/results
cd $REPO
python examples/lm_eval_harness.py \
  --model_name_or_path meta-llama/Llama-3.2-3B-Instruct \
  --compression_args "{\"max_sparsity\": $SP, \"dictionary_size\": 4096, \"buffer_length\": 128, \"approximation_length\": 1}" \
  --tasks gsm8k --limit 200 \
  --save_path $S/results --results_file_name llama32-3b_lexico_s${SP}${TAG}
