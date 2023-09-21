#!/bin/bash

#SBATCH --job-name=train      # Job name
#SBATCH --account=rnh@v100
#SBATCH --nodes=1		# node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --gres=gpu:1        # GPU nodes are only available in gpu partition
#SBATCH --hint=nomultithread       # we get physical cores not logical
#SBATCH --time=20:00:00
#SBATCH --output=/gpfsscratch/rech/ncm/udc54vm/logs/noise-normalization/laser/train_%j.log # Standard output and error log

echo "### Running $SLURM_JOB_NAME ###"

set -x

module purge
module load pytorch-gpu/py3/1.10.1

source $HOME/.bashrc 
source $HOME/.bash_profile

export TORCH_CUDA_ARCH_LIST="8.6"
export CUDA_HOME='/gpfslocalsys/cuda/11.2'
#export FORCE_CUDA=1

# to be able to use fairseq files
FAIRSEQ_PATH=$HOME/fairseq/
export PYTHONPATH=$PYTHONPATH:$FAIRSEQ_PATH

cd $FAIRSEQ_PATH
#pip install setuptools
pip install --user --no-cache-dir --editable .
python setup.py build_ext --inplace


TEACHER_MODEL=$WORK/models/laser2/laser2.pt
STUDENT_MODEL=$WORK/models/bert-base-cased/pytorch_model.bin
EXPERIMENT_DIR=$SCRATCH/experiments/noise-normalization/laser/experiment_024
OUTPUT_DIR=$EXPERIMENT_DIR/models
CONFIG_PATH=$EXPERIMENT_DIR/train-config.json


echo "Training student model..."

fairseq-train \
    $CONFIG_PATH \
    --user-dir $FAIRSEQ_PATH/examples/nllb/laser_distillation \
    --log-interval 100  \
    --log-format simple \
    --task laser_distillation \
    --arch laser_transformer \
    --sentemb-criterion maxpool \
    --prepend-bos  \
    --criterion encoder_similarity \
    --mse \
    --save-dir $OUTPUT_DIR \
    --optimizer adam  \
    --adam-betas '(0.9,0.98)'  \
    --adam-eps 1e-6 \
    --lr 0.0001 \
    --warmup-updates 1000 \
    --clip-norm 5 \
    --update-freq 4 \
    --dropout 0.3 \
    --max-tokens 1400 \
    --max-epoch 50 \
    --tokens-per-sample 512 \
    --left-pad-source False \
    --left-pad-target True \
    --encoder-embed-dim 768 \
    --encoder-layers 12 \
    --encoder-ffn-embed-dim 3072 \
    --encoder-attention-heads 12 \
    --decoder-embed-dim 1 \
    --decoder-layers 1 \
    --decoder-embed-dim 1 \
    --decoder-ffn-embed-dim 1 \
    --decoder-attention-heads 1 \
    --decoder-lang-embed-dim 1 \
    --ddp-backend=no_c10d \
    --save-interval-updates 30000 \
    --disable-validation \
    --teacher-checkpoint-path $TEACHER_MODEL \
    --lambda-self 0 \
    --lambda-mask 0 \
    --lambda-distil 1.0 \
    --student-teacher-config "distil:bertstd-laserstd" \

echo "Done..."
