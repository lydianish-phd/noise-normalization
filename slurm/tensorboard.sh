#!/bin/bash

EXPERIMENT_PATH=$EXPERIMENTS/noise-normalization/neural-string-edit-distance/experiment_022
TENSORBOARD_DIR=$EXPERIMENT_PATH/models/runs

tensorboard --logdir=$TENSORBOARD_DIR