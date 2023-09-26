import os, configargparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from umap import UMAP
import pandas as pd
import seaborn as sns

if __name__ == "__main__":
    parser = configargparse.ArgParser()
    parser.add("-i", "--input-dir", dest="input_dir", help="path to embeddings directory", type=str)
    parser.add("-o", "--output-dir", dest="output_dir", help="path to directory to save plots", type=str)
    parser.add("-g", "--gold-file-name", dest="gold_file_name", help="file name of gold embeddings", type=str)
    parser.add("-t", "--teacher-model", dest="teacher_model", help="name of teacher model", type=str, default="laser")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    models = [ f.name for f in os.scandir(args.input_dir) if f.is_dir() ]
    embed_files = [ f.name for f in os.scandir(os.path.join(args.input_dir, args.teacher_model)) if f.name.endswith(".bin") ]

    seed = 0
    dim = 1024

    def read_embeddings(input_file, dim=1024, normalized=True):
        X = np.fromfile(input_file, dtype=np.float32, count=-1)
        X = np.resize(X, (X.shape[0] // dim, dim))
        if normalized:
            X = normalize(X)
        return X

    print("Reading gold embeddings...")
    X_gold = read_embeddings(os.path.join(args.input_dir, args.teacher_model, args.gold_file_name), normalized=True)

    X_pca = PCA(n_components=2, random_state=seed)
    X_umap = UMAP(n_components=2, init='random', random_state=seed)
    X_tsne = TSNE(n_components=2, learning_rate='auto', init='pca', perplexity=20, random_state=seed)

    print("Reading the other embeddings and computing PCA, UMAP and cosine similarities wrt gold...")
    
    N = X_gold.shape[0]
    M = len(models)
    data = {}
    for file in embed_files:
        all_embeddings = np.empty(shape=(N*(M+1), dim))
        all_embeddings[:N] = X_gold
        cos_data = np.ones(shape=N*(M+1))
        #pca_data = np.empty(shape=(N*(M+1), 2))
        #umap_data = np.empty(shape=(N*(M+1), 2))
        for (i, model) in enumerate(models, start=1):
            all_embeddings[i*N:(i+1)*N] = read_embeddings(os.path.join(args.input_dir, model, file), normalized=True)
            #pca_data[i*N:(i+1)*N] = X_pca.transform(embeddings)
            #umap_data[i*N:(i+1)*N] = X_umap.transform(embeddings)
            cos_data[i*N:(i+1)*N] = cosine_similarity(all_embeddings[i*N:(i+1)*N], X_gold).diagonal()
            #all_embeddings[i*N:(i+1)*N] = embeddings
        data[file] = pd.DataFrame(columns=['model', 'cos', 'PCA dim 1', 'PCA dim 2', 'UMAP dim 1', 'UMAP dim 2', 'T-SNE dim 1', 'T-SNE dim 2'])
        data[file]['model'] = np.repeat(['laser-gold'] + models, N)
        data[file]['cos'] = cos_data
        data[file][['PCA dim 1', 'PCA dim 2']] = X_pca.fit_transform(all_embeddings)
        data[file][['UMAP dim 1', 'UMAP dim 2']] = X_umap.fit_transform(all_embeddings)
        data[file][['T-SNE dim 1', 'T-SNE dim 2']] = X_tsne.fit_transform(all_embeddings)

    # plots
    for file in embed_files:    
        print("Saving plots for", file)
        print("\t- cosine similarity")
        plt.clf()
        _ = sns.boxplot(data[file][N:], x='model', y='cos') # remove gold
        plt.ylabel("cosine similarity w.r.t. gold")
        plt.xlabel("models")
        plt.savefig(os.path.join(args.output_dir, "cos-" + file + ".pdf"))
        print("\t- PCA")
        plt.clf()
        _ = sns.scatterplot(data[file], x='PCA dim 1', y='PCA dim 2', hue='model')
        plt.savefig(os.path.join(args.output_dir, "pca-" + file + ".pdf"))
        print("\t- UMAP")
        plt.clf()
        _ = sns.scatterplot(data[file], x='UMAP dim 1', y='UMAP dim 2', hue='model')
        plt.savefig(os.path.join(args.output_dir, "umap-" + file + ".pdf"))
        print("\t- T-SNE")
        plt.clf()
        _ = sns.scatterplot(data[file], x='T-SNE dim 1', y='T-SNE dim 2', hue='model')
        plt.savefig(os.path.join(args.output_dir, "tsne-" + file + ".pdf"))

        plt.close('all')
    
    print("Done...")
