import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================================
# CONFIG
# ==========================================================

QUERY_IMAGE = "main.png"

KB_FOLDER = Path("knowledge_base")

EMBEDDINGS_FILE = KB_FOLDER / "embeddings.npy"
METADATA_FILE = KB_FOLDER / "metadata.json"

TOP_K = 5

# ==========================================================
# DEVICE
# ==========================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device : {device}")

# ==========================================================
# LOAD MODEL
# ==========================================================

t0 = time.perf_counter()

print("Loading DINOv2...")

processor = AutoImageProcessor.from_pretrained(
    "facebook/dinov2-base"
)

model = AutoModel.from_pretrained(
    "facebook/dinov2-base"
)

model.to(device)
model.eval()

print(f"✓ Model Loaded! ({time.perf_counter()-t0:.2f}s)")

# ==========================================================
# LOAD KNOWLEDGE BASE
# ==========================================================

t0 = time.perf_counter()

embeddings = np.load(EMBEDDINGS_FILE)

with open(METADATA_FILE, "r") as f:
    metadata = json.load(f)

print(f"✓ Knowledge Base Loaded ({time.perf_counter()-t0:.3f}s)")
print(f"Knowledge Base Size : {len(metadata)}")

# ==========================================================
# LOAD QUERY IMAGE
# ==========================================================

t0 = time.perf_counter()

image = Image.open(QUERY_IMAGE).convert("RGB")

inputs = processor(
    images=image,
    return_tensors="pt"
)

inputs = {
    k: v.to(device)
    for k, v in inputs.items()
}

print(f"✓ Image Preprocessing ({time.perf_counter()-t0:.3f}s)")

# ==========================================================
# GENERATE EMBEDDING
# ==========================================================

t0 = time.perf_counter()

with torch.no_grad():
    outputs = model(**inputs)

query_embedding = outputs.last_hidden_state.mean(dim=1)
query_embedding = query_embedding.cpu().numpy()

print(f"✓ DINOv2 Inference ({time.perf_counter()-t0:.3f}s)")

# ==========================================================
# COSINE SIMILARITY
# ==========================================================

t0 = time.perf_counter()

scores = cosine_similarity(
    query_embedding,
    embeddings
)[0]

print(f"✓ Similarity Search ({time.perf_counter()-t0:.6f}s)")

# ==========================================================
# SORT RESULTS
# ==========================================================

t0 = time.perf_counter()

indices = np.argsort(scores)[::-1]

print(f"✓ Sorting ({time.perf_counter()-t0:.6f}s)")

# ==========================================================
# RESULTS
# ==========================================================

print("\n==============================")
print("Top Similar Images")
print("==============================\n")

for rank, idx in tqdm(
    enumerate(indices[:TOP_K], start=1),
    total=TOP_K,
    desc="Displaying Results"
):
    print(f"{rank}. {metadata[idx]['filename']}")
    print(f"   Similarity : {scores[idx]:.4f}\n")
