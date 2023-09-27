import os, configargparse
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

def plot_boxplot(data,x,y,filename,src,tgt):
    plt.clf()
    _ = sns.boxplot(data, x=x, y=y)
    plt.ylabel(y + "_distance(" + src + ", " + tgt + ")")
    plt.xlabel(None)
    plt.savefig(filename)

def plot_scatterplot(data,x,y,hue,filename):
    plt.clf()
    _ = sns.scatterplot(data, x=x, y=y, hue=hue)
    plt.savefig(filename)
        

if __name__ == "__main__":
    parser = configargparse.ArgParser()
    parser.add("-i", "--input-dir", dest="input_dir", help="path to results directory", type=str, default="/scratch/lnishimw/experiments/noise-normalization/laser/experiment_025d/scores")
    parser.add("-o", "--output-dir", dest="output_dir", help="path to directory to save plots", type=str, default="/scratch/lnishimw/experiments/noise-normalization/laser/experiment_025d/plots")
    parser.add("-p", "--plot-types", dest="plot_types", help="types of plots", nargs="+", type=str, default=['gold-metrics', 'gold-space-viz', 'paired-metrics'])
    parser.add("-c", "--checkpoints", help="list of checkpoint names/numbers subdirectories. Leave empty to process all checkpoints.", nargs="+", type=str, default=[])
    args = parser.parse_args()
    
    checkpoints = args.checkpoints if args.checkpoints else [ f.name for f in os.scandir(args.input_dir) if f.is_dir() ]

    for checkpoint in checkpoints:
        print("Processing checkpoint_" + checkpoint)
        
        input_dir = os.path.join(args.input_dir, checkpoint)
        
        input_dir = checkpoint.path
        if 'gold-metrics' in args.plot_types or 'gold-space-viz' in args.plot_types:
            gold_input_dir = os.path.join(input_dir, "gold")
            gold_output_dir = os.path.join(args.output_dir, checkpoint.name, "gold")
            os.makedirs(gold_output_dir, exist_ok=True)

            for file in os.scandir(gold_input_dir):    
                data = pd.read_csv(file.path)
                N = int(data.shape[0] / data['model'].unique().size)

                print("Saving plots for gold/" + file.name)

                if 'gold-metrics' in args.plot_types:
                    print("\t- cosine distance")
                    plot_boxplot(data[N:], 'model', 'cos', os.path.join(gold_output_dir, "cos-" + file.name[:-4] + ".pdf"), r"$\it{model[data]}$", r"$\it{laser[std]}$")
                    
                    print("\t- manhattan (l1) distance")
                    plot_boxplot(data[N:], 'model', 'L1', os.path.join(gold_output_dir, "l1-" + file.name[:-4] + ".pdf"), r"$\it{model[data]}$", r"$\it{laser[std]}$")

                    print("\t- euclidian (l2) distance")
                    plot_boxplot(data[N:], 'model', 'L2', os.path.join(gold_output_dir, "l2-" + file.name[:-4] + ".pdf"), r"$\it{model[data]}$", r"$\it{laser[std]}$")
                
                if 'gold-space-viz' in args.plot_types:
                    print("\t- PCA")
                    plot_scatterplot(data, 'PCA dim 1', 'PCA dim 2', 'model', os.path.join(gold_output_dir, "pca-" + file.name[:-4] + ".pdf"))

                    print("\t- UMAP")
                    plot_scatterplot(data, 'UMAP dim 1', 'UMAP dim 2', 'model', os.path.join(gold_output_dir, "umap-" + file.name[:-4] + ".pdf"))

                    print("\t- T-SNE")
                    plot_scatterplot(data, 'T-SNE dim 1', 'T-SNE dim 2', 'model', os.path.join(gold_output_dir, "tsne-" + file.name[:-4] + ".pdf"))

                plt.close('all')
        

        if 'paired-metrics' in args.plot_types:
            paired_input_dir = os.path.join(input_dir, "paired")
            paired_output_dir = os.path.join(args.output_dir, checkpoint.name, "paired")
            os.makedirs(paired_output_dir, exist_ok=True)

            for file in os.scandir(paired_input_dir):    
                data = pd.read_csv(file.path)
                N = int(data.shape[0] / data['model'].unique().size)

                print("Saving plots for paired/" + file.name)
                
                print("\t- cosine distance")
                plot_boxplot(data, 'model', 'cos', os.path.join(paired_output_dir, "cos-" + file.name[:-4] + ".pdf"), r"$\it{model[ugc]}$", r"$\it{model[std]}$")
                
                print("\t- manhattan (l1) distance")
                plot_boxplot(data, 'model', 'L1', os.path.join(paired_output_dir, "l1-" + file.name[:-4] + ".pdf"), r"$\it{model[ugc]}$", r"$\it{model[std]}$")

                print("\t- euclidian (l2) distance")
                plot_boxplot(data, 'model', 'L2', os.path.join(paired_output_dir, "l2-" + file.name[:-4] + ".pdf"), r"$\it{model[ugc]}$", r"$\it{model[std]}$")

                plt.close('all')
        
    print("Done...")
