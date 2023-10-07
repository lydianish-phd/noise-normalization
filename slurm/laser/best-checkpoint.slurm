#!/bin/bash

#SBATCH --job-name=best      # Job name
#SBATCH --account=rnh@cpu
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=20	# number of cores per task (4x10 = 40 cores, or all the cores)
#SBATCH --hint=multithread       # we get physical cores not logical
#SBATCH --time=20:00:00
#SBATCH --output=/gpfsscratch/rech/ncm/udc54vm/logs/noise-normalization/laser/best/best_%j.log # Standard output and error log
#SBATCH --array=1

set -e 

echo "### Running $SLURM_JOB_NAME $SLURM_ARRAY_TASK_ID ###"

module purge
module load cpuarch/amd pytorch-gpu/py3/1.10.0-AMD

source $HOME/.bashrc
source $HOME/.bash_profile

INPUT_DIR=$EXPERIMENTS/noise-normalization/laser/experiment_025_valid/scores

echo "Selecting best checkpoint..."

python $HOME/noise-normalization/src/laser/best.py -i $INPUT_DIR

echo "Done..."
