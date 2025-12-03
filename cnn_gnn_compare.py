import numpy as np
from sklearn.metrics import average_precision_score
from tqdm import tqdm

gnn_embeddings = np.load("embeddings/gnn_embeddings.npy")      
cnn_features   = np.load("features/caltech_features.npy")      
labels         = np.load("features/labels.npy")

min_len = min(len(gnn_embeddings), len(cnn_features), len(labels))
gnn_embeddings = gnn_embeddings[:min_len]
cnn_features   = cnn_features[:min_len]
labels         = labels[:min_len]

print(f"Using {min_len} samples for comparison")

gnn_embeddings = gnn_embeddings / np.linalg.norm(gnn_embeddings, axis=1, keepdims=True)
cnn_features   = cnn_features / np.linalg.norm(cnn_features, axis=1, keepdims=True)

def evaluate_retrieval(embeddings, labels, top_k=5):
    precision_at_k = []
    recall_at_k = []
    average_precisions = []
    
    num_samples = len(embeddings)
    
    for i in tqdm(range(num_samples)):
        query_emb = embeddings[i]
        query_label = labels[i]
        
        sims = np.dot(query_emb.reshape(1, -1), embeddings.T).flatten()
        sorted_indices = np.argsort(-sims)
        sorted_indices = sorted_indices[sorted_indices != i]  
        
        top_k_labels = labels[sorted_indices[:top_k]]
        correct = np.sum(top_k_labels == query_label)
        total_relevant = np.sum(labels == query_label)
        
        precision_at_k.append(correct / top_k)
        recall_at_k.append(correct / total_relevant if total_relevant > 0 else 0.0)
        
        y_true = (labels[sorted_indices] == query_label).astype(int)
        y_scores = sims[sorted_indices]
        if np.sum(y_true) > 0:
            ap = average_precision_score(y_true, y_scores)
            average_precisions.append(ap)
    
    return np.mean(precision_at_k), np.mean(recall_at_k), np.mean(average_precisions)

K = 5
print("\nEvaluating CNN-only embeddings...")
cnn_p, cnn_r, cnn_map = evaluate_retrieval(cnn_features, labels, top_k=K)

print("\nEvaluating GNN embeddings...")
gnn_p, gnn_r, gnn_map = evaluate_retrieval(gnn_embeddings, labels, top_k=K)

print("\n--- Comparison Results (Top-5) ---")
print(f"Metric       | CNN-only | GNN")
print(f"Precision@{K} | {cnn_p:.4f}   | {gnn_p:.4f}")
print(f"Recall@{K}    | {cnn_r:.4f}   | {gnn_r:.4f}")
print(f"Mean AP       | {cnn_map:.4f}   | {gnn_map:.4f}")
