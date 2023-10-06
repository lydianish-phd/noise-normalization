import pandas as pd
import os

input_dir = "/home/lnishimw/scratch/experiments/noise-normalization/laser/experiment_025_jz/scores"

models = [ f.name for f in os.scandir(input_dir) if f.is_dir() and f.name != "laser" ]


all_scores = pd.DataFrame(columns=["model", "epoch", "steps", "cos_std_gold", "cos_ugc_gold", "cos_std_ugc", "train_distil_loss", "valid_distil_loss" ])

for model in models:
    pass
