import os, configargparse
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

def plot_boxplot(data,x,y,filename):
    plt.clf()
    _ = sns.boxplot(data, x=x, y=y) # remove gold
    plt.ylabel(y + " distance w.r.t. laser-gold")
    plt.xlabel(None)
    plt.savefig(filename)

def plot_scatterplot(data,x,y,hue,filename):
    plt.clf()
    _ = sns.scatterplot(data, x=x, y=y, hue=hue)
    plt.savefig(filename)
        

if __name__ == "__main__":
    parser = configargparse.ArgParser()
    parser.add("-i", "--input-dir", dest="input_dir", help="path to results directory", type=str)
    parser.add("-o", "--output-dir", dest="output_dir", help="path to directory to save plots", type=str)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # plots
    for file in os.scandir(args.input_dir):    
        data = pd.read_csv(file.path)
        N = int(data.shape[0] / data['model'].unique().size)

        print("Saving plots for", file.name)
        
        print("\t- cosine distance")
        plot_boxplot(data[N:], 'model', 'cos', os.path.join(args.output_dir, "cos-" + file.name[:-4] + ".pdf"))
        
        print("\t- manhattan (l1) distance")
        plot_boxplot(data[N:], 'model', 'L1', os.path.join(args.output_dir, "l1-" + file.name[:-4] + ".pdf"))

        print("\t- euclidian (l2) distance")
        plot_boxplot(data[N:], 'model', 'L2', os.path.join(args.output_dir, "l2-" + file.name[:-4] + ".pdf"))

        print("\t- PCA")
        plot_scatterplot(data, 'PCA dim 1', 'PCA dim 2', 'model', os.path.join(args.output_dir, "pca-" + file.name[:-4] + ".pdf"))

        print("\t- UMAP")
        plot_scatterplot(data, 'UMAP dim 1', 'UMAP dim 2', 'model', os.path.join(args.output_dir, "umap-" + file.name[:-4] + ".pdf"))

        print("\t- T-SNE")
        plot_scatterplot(data, 'T-SNE dim 1', 'T-SNE dim 2', 'model', os.path.join(args.output_dir, "tsne-" + file.name[:-4] + ".pdf"))

        plt.close('all')
    
    print("Done...")
