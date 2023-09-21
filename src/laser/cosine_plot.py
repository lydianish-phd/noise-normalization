import os, configargparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA 
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from umap import UMAP
import plotly.express as px
import pandas as pd

experiment_dir = "/home/lnishimw/scratch/experiments/noise-normalization/laser/experiment_025d"
teacher_model = "laser"
gold_file_name = "test.uncased.raw.ref.bin"
output_dir = os.path.join(experiment_dir, "plots")
os.makedirs(output_dir, exist_ok=True)

input_dir = os.path.join(experiment_dir, "embeddings")

models = [ f.name for f in os.scandir(input_dir) if f.is_dir() ]
embed_files = [ f.name for f in os.scandir(os.path.join(input_dir, teacher_model)) if f.name.endswith(".bin") ]

seed = 0
dim = 1024

def read_embeddings(input_file, dim=1024, normalized=True):
    X = np.fromfile(input_file, dtype=np.float32,count=-1)
    X.resize(X.shape[0] // dim, dim)
    if normalized:
        X = normalize(X)
    return X

# Initialising gold embeddings and fitting PCA and UMAP on them

input_gold_file = os.path.join(input_dir, teacher_model, gold_file_name)
X_gold = read_embeddings(input_gold_file, normalized=True)
X_pca = PCA(n_components=2, random_state=seed).fit(X_gold)
X_umap = UMAP(n_components=2, init='random', random_state=seed).fit(X_gold)

# Reading the other embeddings and computing PCA, UMAP and cosine similarities wrt gold

data = {}
for file in embed_files:
    data[file] = {}
    for model in models:
        data[file][model] = {}
        data[file][model]['embed'] = read_embeddings(os.path.join(input_dir, model, file), normalized=True)
        data[file][model]['pca'] = X_pca.transform(data[file][model]['embed'])
        data[file][model]['umap'] = X_umap.transform(data[file][model]['embed'])
        data[file][model]['cos'] = cosine_similarity(data[file][model]['embed'], X_gold).diagonal()

# Cosine similarity plots

x_axis = np.arange(X_gold.shape[0])
for file in embed_files:
    boxes = [ data[file][model]['cos'] for model in models ]
    plt.clf()
    plt.boxplot(boxes, labels=models)
    plt.ylabel("cosine similarity w.r.t. gold")
    plt.xlabel("models")
    plt.savefig(os.path.join(output_dir, "cos-" + file + ".pdf"))
    plt.close('all')
