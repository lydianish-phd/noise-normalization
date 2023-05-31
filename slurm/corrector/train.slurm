#!/bin/bash

#SBATCH --job-name=train      # Job name
#SBATCH --account=rnh@v100
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=10       # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --gres=gpu:1        # GPU nodes are only available in gpu partition
#SBATCH --hint=nomultithread       # we get physical cores not logical
#SBATCH --time=06:00:00                # Time limit hrs:min:sec
#SBATCH --output=/gpfsscratch/rech/ncm/udc54vm/logs/noise-normalization/corrector/train_%j.log # Standard output and error log

echo "### Running $SLURM_JOB_NAME ###"

set -x

module purge
module load pytorch-gpu/py3/1.13.0

source $HOME/.bashrc
# to be able to use unique utils file
#SCRIPTS_PATH=$HOME/noise-normalization/src/
#export PYTHONPATH=$PYTHONPATH:$SCRIPTS_PATH

#export HF_HOME=$WORK/.cache/huggingface
#export TRANSFORMERS_OFFLINE=1
#export HF_DATASETS_OFFLINE=1
#export HUGGINGFACE_HUB_CACHE=$WORK/.cache/huggingface/hub
#export HF_DATASETS_CACHE=$WORK/.cache/huggingface/datasets

echo "### Finetuning BART with denoising language modelling task on OSCAR-en ###"

EXPERIMENT_PATH=$SCRATCH/experiments/noise-normalization/corrector/experiment_021
CONFIG_FILE_PATH=$EXPERIMENT_PATH/train-config.json

python -u $HOME/noise-normalization/src/corrector/finetune-dlm.py $CONFIG_FILE_PATH
