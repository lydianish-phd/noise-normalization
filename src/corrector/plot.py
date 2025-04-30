import json, argparse, os
from fnmatch import fnmatch
import utils
import matplotlib.pyplot as plt

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output-dir", dest="output_dir", help="path to the directory where the plots and predictions are", type=str, default="/scratch/lnishimw/experiments/noise-normalization/corrector/draft_experiment")
    parser.add_argument("-m", "--metric", dest="metric", help="metric to choose for individual plot", nargs="+", type=str, default="")
    parser.add_argument("-l", "--lang", dest="lang", help="language for plot lengend and ticks (en_US, fr_FR)", type=str, default="en_US")
    parser.add_argument("-d", "--data-params", dest="data_params", help="space-separated list of data params", nargs="+", type=str, default=["uncased", "raw"])
    parser.add_argument("-z", "--zoom-out", dest="zoom", help="whether to zoom into the plot, i.e. plot the score delta wrt the baseline", action="store_true")
    parser.add_argument("-g", "--grayscale", dest="grayscale", help="use grayscale colors", action="store_true")
    args = parser.parse_args()

    predictions_dir = os.path.join(args.output_dir, "predictions")
    plots_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    data_params = '.'.join(args.data_params)
    baseline_file = os.path.join(args.output_dir, "baseline." + data_params + ".json")
    with open(baseline_file) as f:
        baseline = json.load(f)
    
    all_scores = {}
    for alpha_dir in os.listdir(predictions_dir):
        if fnmatch(alpha_dir, "alpha*"):
            alpha = '_'.join(alpha_dir.split('_')[1:])
            all_scores[alpha] = {}
            all_scores[alpha][baseline["model_name"]] = baseline["metrics"]
            scores_file = os.path.join(predictions_dir, alpha_dir, "scores." + data_params + ".json")
            with open(scores_file) as f:
                scores = json.load(f)
            for score_object in scores:
                all_scores[alpha][score_object["model_name"]] = score_object["metrics"]
    
    n_row, n_col = int((len(args.metric) + 1) / 2), min(len(args.metric), 2)
    fig, axes = plt.subplots(n_row, n_col)
    for i, metric in enumerate(args.metric):
        ax = axes if n_row==1 and n_col==1 else axes[i//2,i%2]
        utils._plot_score_each_alpha(all_scores, data_params, plots_dir, zoom=args.zoom, metric=metric, lang=args.lang, grayscale=args.grayscale, fig=fig, ax=ax)

    plt.savefig(os.path.join(plots_dir, "plot_" + '_'.join(args.metric) + "_each_alpha.pdf"))
