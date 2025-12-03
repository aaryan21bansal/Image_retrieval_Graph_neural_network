import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input, ResNet50
import os

features = np.load("features/caltech_features.npy")   
image_paths = np.load("features/image_paths.npy")
embeddings = np.load("embeddings/gnn_embeddings.npy")  

from torch_geometric.nn import GATConv

class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4):
        super(GAT, self).__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, concat=True)
        self.gat2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False)

    def forward(self, x, edge_index):
        x = F.elu(self.gat1(x, edge_index))
        x = self.gat2(x, edge_index)
        return F.normalize(x, p=2, dim=1)


in_dim = 2048
model = GAT(in_dim, hidden_channels=128, out_channels=64, heads=4)
model.load_state_dict(torch.load("checkpoints/gnn_model.pth", map_location='cpu'))
model.eval()


cnn_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')

def extract_feature(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    feature = cnn_model.predict(x)
    return feature.flatten()


def compute_query_embedding(query_path):
    query_feat = extract_feature(query_path).reshape(1, -1)
    query_feat_tensor = torch.tensor(query_feat, dtype=torch.float32)
    with torch.no_grad():
        query_emb = model.gat1(query_feat_tensor, torch.empty((2, 0), dtype=torch.long))
        query_emb = F.elu(query_emb)
        query_emb = model.gat2(query_emb, torch.empty((2, 0), dtype=torch.long))
        query_emb = F.normalize(query_emb, p=2, dim=1)
    return query_emb.cpu().numpy()

def retrieve_similar_images(query_img_path, top_k=5):
    query_emb = compute_query_embedding(query_img_path)
    embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    sims = cosine_similarity(query_emb, embeddings_norm)[0]
    top_indices = np.argsort(sims)[::-1][:top_k]
    return top_indices, sims[top_indices]

def show_results(query_image_path, top_k=5):
    top_indices, sims = retrieve_similar_images(query_image_path, top_k)
    plt.figure(figsize=(15, 4))
    plt.subplot(1, top_k + 1, 1)
    plt.imshow(image.load_img(query_image_path))
    plt.title("Query")
    plt.axis("off")

    for i, idx in enumerate(top_indices):
        plt.subplot(1, top_k + 1, i + 2)
        plt.imshow(image.load_img(image_paths[idx]))
        plt.title(f"Sim: {sims[i]:.2f}")
        plt.axis("off")
    plt.show()

query_image_path = "data/caltech-101/car_side/image_0004.jpg" 
show_results(query_image_path, top_k=5)
