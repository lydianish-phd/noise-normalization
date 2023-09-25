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

experiment_dir = "/home/lnishimw/scratch/experiments/noise-normalization/laser/experiment_025b"
teacher_model = "laser"
gold_file_name = "train.uncased.raw.ref.bin"
output_dir = os.path.join(experiment_dir, "plots")
os.makedirs(output_dir, exist_ok=True)

input_dir = os.path.join(experiment_dir, "embeddings")

models = [ f.name for f in os.scandir(input_dir) if f.is_dir() and "character" not in f.name ]
embed_files = [ f.name for f in os.scandir(os.path.join(input_dir, teacher_model)) if f.name.endswith(".bin") ]

seed = 0
dim = 1024

def read_embeddings(input_file, dim=1024, normalized=True):
    X = np.fromfile(input_file, dtype=np.float32, count=-1)
    X = np.resize(X, (X.shape[0] // dim, dim))
    if normalized:
        X = normalize(X)
    return X

# Initialising gold embeddings and fitting PCA and UMAP on them

input_gold_file = os.path.join(input_dir, teacher_model, gold_file_name)
X_gold = read_embeddings(input_gold_file, normalized=True)

X_pca = PCA(n_components=2, random_state=seed)
X_umap = UMAP(n_components=2, init='random', random_state=seed)
X_tsne = TSNE(n_components=2, learning_rate='auto', init='pca', perplexity=20, random_state=seed)
# Reading the other embeddings and computing PCA, UMAP and cosine similarities wrt gold
N = X_gold.shape[0]
M = len(models)
data = {}
for file in embed_files:
    all_embeddings = np.empty(shape=(N*M, dim))
    cos_data = np.empty(shape=N*M)
    pca_data = np.empty(shape=(N*M, 2))
    umap_data = np.empty(shape=(N*M, 2))
    for (i, model) in enumerate(models):
        all_embeddings[i*N:(i+1)*N] = read_embeddings(os.path.join(input_dir, model, file), normalized=True)
        #pca_data[i*N:(i+1)*N] = X_pca.transform(embeddings)
        #umap_data[i*N:(i+1)*N] = X_umap.transform(embeddings)
        cos_data[i*N:(i+1)*N] = cosine_similarity(all_embeddings[i*N:(i+1)*N], X_gold).diagonal()
        #all_embeddings[i*N:(i+1)*N] = embeddings
    data[file] = pd.DataFrame(columns=['model', 'cos', 'PCA dim 1', 'PCA dim 2', 'UMAP dim 1', 'UMAP dim 2', 'T-SNE dim 1', 'T-SNE dim 2'])
    data[file]['model'] = np.repeat(models, N)
    data[file]['cos'] = cos_data
    data[file][['PCA dim 1', 'PCA dim 2']] = X_pca.fit_transform(all_embeddings)
    data[file][['UMAP dim 1', 'UMAP dim 2']] = X_umap.fit_transform(all_embeddings)
    data[file][['T-SNE dim 1', 'T-SNE dim 2']] = X_tsne.fit_transform(all_embeddings)

# Cosine similarity plots
for file in embed_files:    
    plt.clf()
    _ = sns.boxplot(data[file], x='model', y='cos')
    plt.ylabel("cosine similarity w.r.t. gold")
    plt.xlabel("models")
    plt.savefig(os.path.join(output_dir, "cos-" + file + ".pdf"))
    
    plt.clf()
    _ = sns.scatterplot(data[file], x='PCA dim 1', y='PCA dim 2', hue='model')
    plt.savefig(os.path.join(output_dir, "pca-" + file + ".pdf"))

    plt.clf()
    _ = sns.scatterplot(data[file], x='UMAP dim 1', y='UMAP dim 2', hue='model')
    plt.savefig(os.path.join(output_dir, "umap-" + file + ".pdf"))

    plt.clf()
    _ = sns.scatterplot(data[file], x='T-SNE dim 1', y='T-SNE dim 2', hue='model')
    plt.savefig(os.path.join(output_dir, "tsne-" + file + ".pdf"))

    plt.close('all')
