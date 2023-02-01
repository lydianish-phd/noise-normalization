#!/bin/bash

source_dir=$EXPERIMENTS/noise-normalization/corrector/experiment_011b_bis/predictions
dest_dir=$EXPERIMENTS/noise-normalization/corrector/experiment_019/predictions


for alpha in 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0
do
    cp $source_dir/alpha_$alpha/ROBERTA.uncased.raw.norm $dest_dir/alpha_$alpha/
    cp $source_dir/alpha_$alpha/BART.uncased.raw.norm $dest_dir/alpha_$alpha/
done