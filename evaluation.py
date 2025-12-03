import numpy as np
from sklearn.metrics import average_precision_score
from tqdm import tqdm

embeddings = np.load("embeddings/gnn_embeddings.npy")
labels = np.load("features/labels.npy")

min_len = min(len(embeddings), len(labels))
embeddings = embeddings[:min_len]
labels = labels[:min_len]

print(f"Using {min_len} samples for evaluation")

embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

def cosine_similarity(a, b):
    return np.dot(a, b.T)

K = 5
num_samples = len(embeddings)

precision_at_k = []
recall_at_k = []
average_precisions = []

print(f"\nEvaluating on {num_samples} images...")

for i in tqdm(range(num_samples)):
    query_emb = embeddings[i]
    query_label = labels[i]

    sims = cosine_similarity(query_emb.reshape(1, -1), embeddings).flatten()

    sorted_indices = np.argsort(-sims)

    sorted_indices = sorted_indices[sorted_indices != i]

    top_k_labels = labels[sorted_indices[:K]]

    correct = np.sum(top_k_labels == query_label)
    total_relevant = np.sum(labels == query_label)

    precision = correct / K
    recall = correct / total_relevant if total_relevant > 0 else 0.0

    precision_at_k.append(precision)
    recall_at_k.append(recall)

    y_true = (labels[sorted_indices] == query_label).astype(int)
    y_scores = sims[sorted_indices]

    if np.sum(y_true) > 0:
        try:
            ap = average_precision_score(y_true, y_scores)
            average_precisions.append(ap)
        except Exception as e:
            print(f"Skipped sample {i} due to AP error: {e}")

mean_precision = np.mean(precision_at_k)
mean_recall = np.mean(recall_at_k)
mean_ap = np.mean(average_precisions)

print("\n--- Retrieval Evaluation Results ---")
print(f"Precision@{K}: {mean_precision:.4f}")
print(f"Recall@{K}:    {mean_recall:.4f}")
print(f"Mean AP:       {mean_ap:.4f}")
