import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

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
OUTPUT_FOLDER = Path("output")
OUTPUT_FOLDER.mkdir(exist_ok=True)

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
    raise Exception("KB doesn't have only one sort of data either filled or empty")

# ==========================================================
# CLASSIFY A SINGLE IMAGE
# ==========================================================

def classify(image):
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    query_embedding = outputs.last_hidden_state.mean(dim=1)
    query_embedding = query_embedding.cpu().numpy()

    empty_scores = cosine_similarity(query_embedding, empty_embeddings)[0]
    filled_scores = cosine_similarity(query_embedding, filled_embeddings)[0]

    empty_top = np.sort(empty_scores)[::-1][:TOP_N]
    filled_top = np.sort(filled_scores)[::-1][:TOP_N]

    empty_score = np.mean(empty_top)
    filled_score = np.mean(filled_top)

    is_filled = empty_score < filled_score + MARGIN
    return is_filled, empty_score, filled_score

def report(query_name, is_filled, empty_score, filled_score):
    prediction = "FILLED PAGE" if is_filled else "EMPTY PAGE"
    print("\n")
    print("=" * 70)
    print(f"Image : {query_name}")
    print("=" * 70)
    print(f"Prediction     : {prediction}")
    print(f"Empty Score    : {empty_score:.4f}")
    print(f"Filled Score   : {filled_score:.4f}")
    print(f"Difference     : {empty_score - filled_score:+.4f}")

# ==========================================================
# PROCESS STANDALONE IMAGES (png/jpg)
# ==========================================================

total_pages = 0
empty_pages = []
filled_pages = []
standalone_filled_images = []

image_paths = sorted(
    list(INPUT_FOLDER.glob("*.png")) +
    list(INPUT_FOLDER.glob("*.jpg")) +
    list(INPUT_FOLDER.glob("*.jpeg"))
)

for path in image_paths:
    total_pages += 1
    image = Image.open(path).convert("RGB")

    is_filled, empty_score, filled_score = classify(image)
    report(path.name, is_filled, empty_score, filled_score)

    if is_filled:
        filled_pages.append(path.name)
        standalone_filled_images.append(image)
    else:
        empty_pages.append(path.name)

# ==========================================================
# PROCESS EACH PDF, SAVING ITS FILLED PAGES AS SOON AS THE
# WHOLE PDF HAS BEEN SCANNED (instead of waiting until every
# PDF in the folder has been processed)
# ==========================================================

print("\n" + "=" * 70)
print("SAVING FILLED PAGES")
print("=" * 70)

for pdf_path in sorted(INPUT_FOLDER.glob("*.pdf")):
    doc = fitz.open(pdf_path)
    filled_page_nums = []

    for page_num in range(len(doc)):
        total_pages += 1
        pix = doc[page_num].get_pixmap(dpi=200)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        query_name = f"{pdf_path.stem}_page{page_num + 1}"

        is_filled, empty_score, filled_score = classify(image)
        report(query_name, is_filled, empty_score, filled_score)

        if is_filled:
            filled_pages.append(query_name)
            filled_page_nums.append(page_num)
        else:
            empty_pages.append(query_name)

    doc.close()

    # This PDF has now been scanned completely -> save its filled pages now.
    if filled_page_nums:
        src_doc = fitz.open(pdf_path)
        out_doc = fitz.open()
        for page_num in sorted(filled_page_nums):
            out_doc.insert_pdf(src_doc, from_page=page_num, to_page=page_num)
        out_path = OUTPUT_FOLDER / f"{pdf_path.stem}_filled.pdf"
        out_doc.save(out_path)
        out_doc.close()
        src_doc.close()
        print(f"Saved: {out_path} ({len(filled_page_nums)} pages)")
    else:
        print(f"{pdf_path.name}: no filled pages found, nothing saved.")

if standalone_filled_images:
    out_path = OUTPUT_FOLDER / "filled_images.pdf"
    standalone_filled_images[0].save(
        out_path, save_all=True, append_images=standalone_filled_images[1:]
    )
    print(f"Saved: {out_path} ({len(standalone_filled_images)} pages)")

# ==========================================================
# SUMMARY
# ==========================================================

print("\n")
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Total Pages   : {total_pages}")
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
