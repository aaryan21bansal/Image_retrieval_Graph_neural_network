import os
import csv

dataset_dir = "data/caltech-101"

csv_file = "labels.csv"

with open(csv_file, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "label"])  

    class_folders = sorted(os.listdir(dataset_dir))
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_folders)}

    for cls_name in class_folders:
        cls_path = os.path.join(dataset_dir, cls_name)
        if not os.path.isdir(cls_path):
            continue
        for img_name in os.listdir(cls_path):
            if img_name.lower().endswith((".jpg", ".png")):
                img_path = os.path.join(cls_name, img_name)  
                writer.writerow([img_path, class_to_idx[cls_name]])

print(f"labels.csv created with {len(class_to_idx)} classes")
