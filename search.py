import json
import time
from pathlib import Path

import fitz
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

TOP_N = 3

MARGIN = 0.0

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

processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = AutoModel.from_pretrained("facebook/dinov2-base")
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

labels = np.array([m["label"] for m in metadata])

empty_mask = labels == "empty"
filled_mask = labels == "filled"

empty_embeddings = embeddings[empty_mask]
filled_embeddings = embeddings[filled_mask]

print(f"✓ Knowledge Base Loaded ({time.perf_counter()-t0:.3f}s)")
print(f"Empty KB Size  : {empty_embeddings.shape[0]}")
print(f"Filled KB Size : {filled_embeddings.shape[0]}")

if empty_embeddings.shape[0] == 0 or filled_embeddings.shape[0] == 0:
    raise Exception("KB mein empty ya filled dono labels nahi mile — main.py check karo.")

# ==========================================================
# FIND QUERY IMAGES (png/jpg files + pages inside any PDFs)
# ==========================================================

def load_query_images(folder):
    """Return a list of (display_name, PIL.Image) for every query page."""
    items = []

    image_paths = sorted(
        list(folder.glob("*.png")) +
        list(folder.glob("*.jpg")) +
        list(folder.glob("*.jpeg"))
    )
    for path in image_paths:
        items.append((path.name, Image.open(path).convert("RGB")))

    for pdf_path in sorted(folder.glob("*.pdf")):
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            pix = doc[page_num].get_pixmap(dpi=200)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            items.append((f"{pdf_path.stem}_page{page_num + 1}", image))
        doc.close()

    return items

query_items = load_query_images(INPUT_FOLDER)

print(f"\nFound {len(query_items)} query images.")

empty_pages = []
filled_pages = []

# ==========================================================
# PROCESS EACH IMAGE
# ==========================================================

for query_name, image in query_items:

    print("\n")
    print("=" * 70)
    print(f"Image : {query_name}")
    print("=" * 70)

    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    query_embedding = outputs.last_hidden_state.mean(dim=1)
    query_embedding = query_embedding.cpu().numpy()

    # ------------------------------------------------------
    # Similarity vs BOTH classes
    # ------------------------------------------------------

    empty_scores = cosine_similarity(query_embedding, empty_embeddings)[0]
    filled_scores = cosine_similarity(query_embedding, filled_embeddings)[0]

    empty_top = np.sort(empty_scores)[::-1][:TOP_N]
    filled_top = np.sort(filled_scores)[::-1][:TOP_N]

    empty_score = np.mean(empty_top)
    filled_score = np.mean(filled_top)

    # ------------------------------------------------------
    # Relative decision
    # ------------------------------------------------------

    if empty_score >= filled_score + MARGIN:
        prediction = "EMPTY PAGE"
        empty_pages.append(query_name)
    else:
        prediction = "FILLED PAGE"
        filled_pages.append(query_name)

    print(f"Prediction     : {prediction}")
    print(f"Empty Score    : {empty_score:.4f}")
    print(f"Filled Score   : {filled_score:.4f}")
    print(f"Difference     : {empty_score - filled_score:+.4f}")

# ==========================================================
# SUMMARY
# ==========================================================

print("\n")
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Total Pages   : {len(query_items)}")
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