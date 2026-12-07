#!/bin/bash
#SBATCH -J gpu-check
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH -o %x-%j.out
# Torch sees a GPU and can run a matmul (on V100s)
# Torch must be a cu126 build, e.g. pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126

source ~/lexico_setup.sh
nvidia-smi
python -c "import torch; x=torch.randn(4096,4096,device='cuda'); print('matmul ok:', (x@x).norm().item(), torch.__version__)"
