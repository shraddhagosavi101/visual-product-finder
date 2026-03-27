import os
import pickle
from model import extract_features

dataset_path = "dataset/images"

features = []
image_paths = []

print("📂 Reading dataset...")

for file in os.listdir(dataset_path):
    path = os.path.join(dataset_path, file)
    
    print("Processing:", path)
    
    # Extract features
    feat = extract_features(path)
    
    features.append(feat)
    image_paths.append(path)

print("💾 Saving features...")

# Save features and paths
with open("features.pkl", "wb") as f:
    pickle.dump(features, f)

with open("paths.pkl", "wb") as f:
    pickle.dump(image_paths, f)

print("✅ Features saved successfully!")