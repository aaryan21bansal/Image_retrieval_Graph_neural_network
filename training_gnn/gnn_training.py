import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

torch.serialization.add_safe_globals([Data])

graph_data = torch.load("../data/global_graph.pt", weights_only=False)
print(f"Graph loaded: {graph_data}")

class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4):
        super(GAT, self).__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, concat=True)
        self.gat2 = GATConv(hidden_channels*heads, out_channels, heads=1, concat=False)

    def forward(self, x, edge_index):
        x = F.elu(self.gat1(x, edge_index))
        x = self.gat2(x, edge_index)
        return F.normalize(x, p=2, dim=1) 

in_dim = graph_data.x.shape[1]
model = GAT(in_dim, hidden_channels=128, out_channels=64, heads=4)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

triplet_loss_fn = nn.TripletMarginLoss(margin=1.0)

src, dst = graph_data.edge_index
num_nodes = graph_data.num_nodes

all_indices = np.arange(num_nodes)

epochs = 50
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    
    embeddings = model(graph_data.x, graph_data.edge_index)
    
    anchor = src
    positive = dst
    negative = torch.tensor(np.random.choice(all_indices, size=len(anchor)), dtype=torch.long)
    
    loss = triplet_loss_fn(embeddings[anchor], embeddings[positive], embeddings[negative])
    loss.backward()
    optimizer.step()
    
    print(f"Epoch {epoch+1}/{epochs}, Triplet Loss: {loss.item():.4f}")

embeddings = embeddings.detach().cpu().numpy()
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)  
os.makedirs("embeddings", exist_ok=True)
np.save("embeddings/gnn_embeddings.npy", embeddings)
os.makedirs("checkpoints", exist_ok=True)
torch.save(model.state_dict(), "checkpoints/gnn_model.pth")

print("GNN training complete. Embeddings and model saved.")
