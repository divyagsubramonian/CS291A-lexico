# Environment for the IR experiments --> copy to ~/lexico_setup.sh and edit the paths, then:
#   source ~/lexico_setup.sh
# Used by every job in ir_experiments/jobs/. Never put your HF token in this file:
# Save it once with: read -s -p "HF token: " T && printf "%s" "$T" > $HF_HOME/token && chmod 600 $HF_HOME/token

export S=${S:-/scratch/$USER}                  # big, fast storage for venv, caches, results
export REPO=${REPO:-$S/CS291A-lexico}          # this repository
export HF_HOME=${HF_HOME:-$S/hf_home}          # model downloads + token
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$S/pip_cache}
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1
source $S/venv/bin/activate
python $REPO/ir_experiments/setup/register_dictionaries.py --quiet
[[ $- == *i* ]] && python -c "import lexico, transformers, torch; print('ready:', transformers.__version__, torch.__version__, torch.cuda.is_available())"
