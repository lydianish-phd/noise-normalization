#!/bin/bash

EXPERIMENT_PATH=$SCRATCH/experiments/noise-normalization/laser/$1
TENSORBOARD_DIR=$EXPERIMENT_PATH/tensorboard

tensorboard --logdir=$TENSORBOARD_DIR
