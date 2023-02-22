#!/bin/bash

source_dir=$EXPERIMENTS/noise-normalization/corrector/experiment_011e/predictions
dest_dir=$EXPERIMENTS/noise-normalization/corrector/experiment_018c/predictions


for alpha in 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6
do
    cp $source_dir/alpha_$alpha/ELECTRA.uncased.raw.norm $dest_dir/alpha_$alpha/
    cp $source_dir/alpha_$alpha/BART.uncased.raw.norm $dest_dir/alpha_$alpha/
    cp $source_dir/alpha_$alpha/SPANBERT.uncased.raw.norm $dest_dir/alpha_$alpha/
done