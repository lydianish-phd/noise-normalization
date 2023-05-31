#!/bin/bash

EXPERIMENT_PATH=$SCRATCH/experiments/noise-normalization/corrector/experiment_021
TENSORBOARD_DIR=$EXPERIMENT_PATH/models/runs/

tensorboard --logdir=$TENSORBOARD_DIR
