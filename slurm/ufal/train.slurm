#!/bin/bash

#SBATCH --job-name=train      # Job name
#SBATCH --account=ncm@a100
#SBATCH -C a100
#SBATCH --nodes=1		# node count
#SBATCH --ntasks=1	# total number of tasks across all nodes
#SBATCH --gres=gpu:1       # GPU nodes are only available in gpu partition
#SBATCH --cpus-per-task=64	# number of cores per task (4x10 = 40 cores, or all the cores)
#SBATCH --hint=nomultithread       # we get physical cores not logical
#SBATCH --time=20:00:00               # Time limit hrs:min:sec
#SBATCH --output=/lustre/fsn1/projects/rech/rnh/udc54vm/logs/noise-normalization/ufal/%x/%x_%j.log # Standard output and error log

echo "### Running $SLURM_JOB_NAME ###"

module purge
module load cpuarch/amd pytorch-gpu/py3/1.13.0

UFAL_DIR=$WORK/multilexnorm2021

cd $UFAL_DIR

srun python3 $UFAL_DIR/train.py --config $UFAL_DIR/config/en.yaml
