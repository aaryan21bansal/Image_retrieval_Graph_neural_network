import numpy as np
import pandas as pd
import os

labels_df = pd.read_csv("features/labels.csv")
labels_df['filename'] = labels_df['filename'].str.replace("\\", "/", regex=False)

filename_to_label = dict(zip(labels_df['filename'], labels_df['label']))

image_paths = np.load("features/image_paths.npy", allow_pickle=True)

dataset_root = "data/caltech-101"
rel_paths = [os.path.relpath(p, dataset_root).replace("\\", "/") for p in image_paths]

image_paths_filtered = np.array([p for p in rel_paths if p in filename_to_label])
labels = np.array([filename_to_label[p] for p in image_paths_filtered])

np.save("features/labels.npy", labels)
print(f"Saved labels.npy for {len(labels)} images")
