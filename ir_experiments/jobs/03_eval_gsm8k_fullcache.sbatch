#!/bin/bash
#SBATCH -J lexico-eval-full
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -o %x-%j.out
# Full-cache baseline with the same settings as 02 (200 questions, 5-shot, float16 like lm_eval_harness.py)

source ~/lexico_setup.sh
lm_eval --model hf \
  --model_args pretrained=meta-llama/Llama-3.2-3B-Instruct,dtype=float16 \
  --tasks gsm8k --limit 200 --batch_size 1 \
  --output_path $S/results/llama32-3b_fullcache
