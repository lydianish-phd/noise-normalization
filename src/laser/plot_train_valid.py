import os, configargparse
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from plot import checkpoint_display_name

input_dir = "/home/lnishimw/scratch/experiments/noise-normalization/laser/experiment_025_jz/scores"

all_scores = pd.read_csv(os.path.join(input_dir, "all_scores" + ".csv" ))

def plot_loss(lossname):
    plt.clf()
    g = sns.lineplot(all_scores, x='steps', y=lossname, hue='model', marker='o')
    g.set_xticklabels([checkpoint_display_name(str(int(c))) for c in g.get_xticks()])
    #sns.lineplot(all_scores, x='steps', y='train_distil_loss', hue='model', ax=g.axes.twinx(), linestyle='dashed')
    plt.savefig(os.path.join(input_dir, lossname + ".pdf"), format="pdf")

for loss in ["cos_std_gold", "cos_ugc_gold", "cos_std_ugc", "train_distil_loss", "valid_distil_loss"]:
    plot_loss(loss)

#plot_loss("valid_distil_loss")