import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import os
import pandas as pd

embeddings = np.load("embeddings/gnn_embeddings.npy")
image_paths = np.load("features/image_paths.npy", allow_pickle=True)


labels_df = pd.read_csv("features/labels.csv")
labels_df['filename'] = labels_df['filename'].str.replace("\\", "/", regex=False)
filename_to_label = dict(zip(labels_df['filename'], labels_df['label']))

dataset_root = "data/caltech-101"  
rel_paths = [os.path.relpath(p, dataset_root).replace("\\", "/") for p in image_paths]

indices = [i for i, p in enumerate(rel_paths) if p in filename_to_label]
embeddings_filtered = embeddings[indices]
labels_filtered = np.array([filename_to_label[rel_paths[i]] for i in indices])

tsne = TSNE(n_components=2, random_state=42)
reduced = tsne.fit_transform(embeddings_filtered)

plt.figure(figsize=(8, 6))
plt.scatter(reduced[:, 0], reduced[:, 1], c=labels_filtered, cmap='tab10', s=30)
plt.colorbar(label="Class Label")
plt.title("GNN Image Embeddings (t-SNE)")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.show()
