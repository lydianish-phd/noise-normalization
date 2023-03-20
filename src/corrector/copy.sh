#!/bin/bash

source_dir=$EXPERIMENTS/noise-normalization/corrector/experiment_011j/predictions
dest_dir=$EXPERIMENTS/noise-normalization/corrector/experiment_019d/predictions

for alpha in 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0
#for alpha in 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6
do
    # cp $source_dir/alpha_$alpha/BERTWEET.uncased.aligned.norm.json $dest_dir/alpha_$alpha/
    # mv $source_dir/alpha_$alpha/BART.uncased.aligned.norm.json $dest_dir/alpha_$alpha/
    # cp $source_dir/alpha_$alpha/BERT.uncased.aligned.norm.json $dest_dir/alpha_$alpha/
    # mv $source_dir/alpha_$alpha/scores.bleu.comet.uncased.raw.json $source_dir/alpha_$alpha/scores.uncased.raw.json
done