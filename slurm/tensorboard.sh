#!/bin/bash

EXPERIMENT_PATH=$EXPERIMENTS/noise-normalization/corrector/experiment_016c
TENSORBOARD_DIR=$EXPERIMENT_PATH/models/runs

tensorboard --logdir=$TENSORBOARD_DIR