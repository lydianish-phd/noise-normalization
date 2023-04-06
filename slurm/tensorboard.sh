#!/bin/bash

EXPERIMENT_PATH=$EXPERIMENTS/noise-normalization/corrector/experiment_021
TENSORBOARD_DIR=$EXPERIMENT_PATH/models/runs

tensorboard --logdir=$TENSORBOARD_DIR