#!/bin/bash

EXPERIMENT_PATH=$SCRATCH/experiments/noise-normalization/laser/experiment_$1
TENSORBOARD_DIR=$EXPERIMENT_PATH/tensorboard

tensorboard --logdir=$TENSORBOARD_DIR
