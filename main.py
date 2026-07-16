import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

# ==========================================================
# CONFIG
# ==========================================================

INPUT_FOLDER = Path("input/empty")
OUTPUT_FOLDER = Path("knowledge_base")

OUTPUT_FOLDER.mkdir(exist_ok=True)

EMBEDDINGS_FILE = OUTPUT_FOLDER / "embeddings.npy"
METADATA_FILE = OUTPUT_FOLDER / "metadata.json"

# ==========================================================
# DEVICE
# ==========================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nUsing device: {device}")

# ==========================================================
# LOAD MODEL
# ==========================================================

print("\nLoading DINOv2 Base...")

processor = AutoImageProcessor.from_pretrained(
    "facebook/dinov2-base"
)

model = AutoModel.from_pretrained(
    "facebook/dinov2-base"
)

model.to(device)
model.eval()

print("Model Loaded Successfully!")

# ==========================================================
# FIND IMAGES
# ==========================================================

extensions = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]

image_files = []

for ext in extensions:
    image_files.extend(INPUT_FOLDER.glob(ext))

image_files = sorted(image_files)

print(f"\nFound {len(image_files)} images.")

if len(image_files) == 0:
    raise Exception("No images found!")

# ==========================================================
# KNOWLEDGE BASE
# ==========================================================

embeddings = []
metadata = []

# ==========================================================
# INGESTION
# ==========================================================

for idx, image_path in enumerate(image_files, start=1):

    print(f"[{idx}/{len(image_files)}] {image_path.name}")

    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    embedding = outputs.last_hidden_state.mean(dim=1)

    embedding = embedding.cpu().numpy()[0]

    embeddings.append(embedding)

    metadata.append(
        {
            "id": idx,
            "filename": image_path.name,
            "path": str(image_path)
        }
    )

# ==========================================================
# SAVE KNOWLEDGE BASE
# ==========================================================

embeddings = np.array(embeddings)

np.save(EMBEDDINGS_FILE, embeddings)

with open(METADATA_FILE, "w") as f:
    json.dump(metadata, f, indent=4)

print("\n====================================")
print("Knowledge Base Created Successfully!")
print("====================================")

print(f"\nEmbeddings Shape : {embeddings.shape}")
print(f"Saved : {EMBEDDINGS_FILE}")
print(f"Saved : {METADATA_FILE}")