import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================================
# CONFIG
# ==========================================================

INPUT_FOLDER = Path("query")

KB_FOLDER = Path("knowledge_base")

EMBEDDINGS_FILE = KB_FOLDER / "embeddings.npy"
METADATA_FILE = KB_FOLDER / "metadata.json"

TOP_K = 5
TOP_N = 3

# Cosine Similarity Threshold
EMPTY_THRESHOLD = 0.800000

# ==========================================================
# DEVICE
# ==========================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nUsing device : {device}")

# ==========================================================
# LOAD MODEL
# ==========================================================

t0 = time.perf_counter()

print("\nLoading DINOv2...")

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
# FIND QUERY IMAGES
# ==========================================================

query_files = sorted(
    list(INPUT_FOLDER.glob("*.png")) +
    list(INPUT_FOLDER.glob("*.jpg")) +
    list(INPUT_FOLDER.glob("*.jpeg"))
)

print(f"\nFound {len(query_files)} query images.")

# ==========================================================
# STORE RESULTS
# ==========================================================

empty_pages = []
filled_pages = []

# ==========================================================
# PROCESS EACH IMAGE
# ==========================================================

for query_file in query_files:

    print("\n")
    print("=" * 70)
    print(f"Image : {query_file.name}")
    print("=" * 70)

    # ------------------------------------------------------
    # Load Image
    # ------------------------------------------------------

    image = Image.open(query_file).convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    # ------------------------------------------------------
    # Generate Embedding
    # ------------------------------------------------------

    with torch.no_grad():
        outputs = model(**inputs)

    query_embedding = outputs.last_hidden_state.mean(dim=1)
    query_embedding = query_embedding.cpu().numpy()

    # ------------------------------------------------------
    # Cosine Similarity
    # ------------------------------------------------------

    scores = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    indices = np.argsort(scores)[::-1]

    top_indices = indices[:TOP_K]
    top_scores = scores[top_indices]

    best_similarity = top_scores[0]
    average_similarity = np.mean(top_scores[:TOP_N])

    # ------------------------------------------------------
    # Prediction
    # ------------------------------------------------------

    if average_similarity >= EMPTY_THRESHOLD:
        prediction = "EMPTY PAGE"
        empty_pages.append(query_file.name)
    else:
        prediction = "FILLED PAGE"
        filled_pages.append(query_file.name)

    # ------------------------------------------------------
    # Print Result
    # ------------------------------------------------------

    print(f"Prediction          : {prediction}")
    print(f"Best Similarity     : {best_similarity:.4f}")
    print(f"Average Similarity  : {average_similarity:.4f}")
    print(f"Threshold           : {EMPTY_THRESHOLD:.4f}")

    print("\nTop Similar Images")
    print("-" * 70)

    for rank, idx in enumerate(top_indices, start=1):
        print(
            f"{rank}. {metadata[idx]['filename']:<35}"
            f"Similarity : {scores[idx]:.4f}"
        )

# ==========================================================
# SUMMARY
# ==========================================================

print("\n")
print("=" * 70)
print("SUMMARY")
print("=" * 70)

print(f"Total Pages   : {len(query_files)}")
print(f"Empty Pages   : {len(empty_pages)}")
print(f"Filled Pages  : {len(filled_pages)}")

print("\n" + "=" * 70)
print("LIST OF EMPTY PAGES")
print("=" * 70)

if empty_pages:
    for page in empty_pages:
        print(page)
else:
    print("No Empty Pages Found.")

print("\n" + "=" * 70)
print("LIST OF FILLED PAGES")
print("=" * 70)

if filled_pages:
    for page in filled_pages:
        print(page)
else:
    print("No Filled Pages Found.")

print("\n" + "=" * 70)
print("Completed Successfully!")
print("=" * 70)