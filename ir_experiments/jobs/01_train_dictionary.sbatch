#!/bin/bash
#SBATCH -J lexico-train
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH -o %x-%j.out
# Train one Lexico dictionary.   
#   format: sbatch 01_train_dictionary.sbatch <model> <N> <s> <epochs>
#   1B smoke test: sbatch 01_train_dictionary.sbatch meta-llama/Llama-3.2-1B-Instruct 1024 8 1
#   main runs: sbatch 01_train_dictionary.sbatch meta-llama/Llama-3.2-3B-Instruct 4096 8 20
#              sbatch 01_train_dictionary.sbatch meta-llama/Llama-3.2-3B-Instruct 4096 24 20

MODEL=${1:-meta-llama/Llama-3.2-3B-Instruct}; N=${2:-4096}; SP=${3:-8}; EP=${4:-20}
source ~/lexico_setup.sh
cd $REPO/lexico/dictionary_learning
python train.py --model_name_or_path $MODEL --dictionary_size $N --sparsity $SP --num_epochs $EP
python $REPO/ir_experiments/setup/register_dictionaries.py
