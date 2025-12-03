import numpy as np
from graph_construction.build_global_graph import construct_global_graph
from graph_construction.visualize_graph import visualize_graph
import torch
features = np.load("features/caltech_features.npy")
image_paths = np.load("features/image_paths.npy")

graph_data = construct_global_graph(features, image_paths, k=5)
print(graph_data)

visualize_graph(graph_data, seed=42)
torch.save(graph_data, "data/global_graph.pt")
print("Saved global graph to data/global_graph.pt")