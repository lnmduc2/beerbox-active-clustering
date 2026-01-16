# app.py (refactored)
import os
import time
from typing import Dict, Tuple, Any, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import gradio as gr

from open_clip import create_model_from_pretrained
from util.ocr_helpers import ocr_filter, run_paddle_ocr, fuzzy_match, COVERAGE_THRESHOLD
from labels_map import LABELS_MAP          # int label_id -> human name
from ocr_identifiers import OCR_KEYWORDS   # Dict[int, List[str]] (keys MUST be ints)

# -------------------
# Global init
# -------------------
print("Loading model & clusters...")
MODEL_NAME = "hf-hub:UCSC-VLAA/ViT-L-14-CLIPS-Recap-DataComp-1B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = create_model_from_pretrained(MODEL_NAME, device=DEVICE)

# Load the unified cluster structure produced by build_clusters.py
# cluster_info[(label_id:int, cluster_id:int)] = {
#     "embeddings": np.ndarray[Nc, D],
#     "representative_embedding": np.ndarray[D],
#     "filenames": List[str],
#     "label_id": int,
#     "cluster_id": int,
# }
def load_clusters_info(cluster_info_path: str) -> Dict[Tuple[int, int], Dict[str, Any]]:
    data = np.load(cluster_info_path, allow_pickle=True).item()
    # sanity: keys are tuples of ints
    for k in data.keys():
        assert isinstance(k, tuple) and len(k) == 2 and all(isinstance(x, int) for x in k), \
            f"Bad key in cluster_info: {k}"
    return data

CLUSTER_INFO_PATH = "data/iter_2/cluster_info.npy"   # <-- updated filename
clusters_info = load_clusters_info(CLUSTER_INFO_PATH)

# Precompute: cluster_keys, representative embedding matrix [C, D], and
# a map label_id -> list of cluster indices to quickly aggregate per label.
cluster_keys: List[Tuple[int, int]] = sorted(clusters_info.keys(), key=lambda k: (k[0], k[1]))
rep_list = [clusters_info[k]["representative_embedding"] for k in cluster_keys]
rep_mat = torch.tensor(np.stack(rep_list, axis=0), dtype=torch.float32, device=DEVICE)  # [C, D]
# normalize reps (safety; should already be mean of normalized members, but normalize anyway)
rep_mat = F.normalize(rep_mat, dim=-1)

# label -> cluster column indices
from collections import defaultdict
label_to_cluster_idx: Dict[int, List[int]] = defaultdict(list)
for idx, (lbl, clu) in enumerate(cluster_keys):
    label_to_cluster_idx[int(lbl)].append(idx)

print("Using device:", DEVICE)
print(f"✅ Model and {len(cluster_keys)} clusters loaded")


# -------------------
# Prediction
# -------------------
def predict(image):
    """
    Returns a dict of top-3 labels -> fused score
    """
    t0 = time.time()

    # ---- 1) OCR ----
    # run_paddle_ocr should accept a HxWxC uint8 numpy array; no paddle_reader arg needed now
    ocr_tokens: List[str] = run_paddle_ocr(np.array(image))
    print(f"OCR tokens: {ocr_tokens}")
    ocr_tokens = ocr_filter(ocr_tokens)

    # Per-label OCR score (coverage if matched, else COVERAGE_THRESHOLD fallback)
    ocr_scores: Dict[int, float] = {}
    match_found = False
    for label_id, keywords in OCR_KEYWORDS.items():  # label_id is int
        coverage, is_match = fuzzy_match(ocr_tokens, keywords)
        # ocr_scores[label_id] = coverage if is_match else COVERAGE_THRESHOLD
        if is_match:
            match_found = True
            ocr_scores[label_id] = 1.0  # full score if matched. This constant 1.0 can be replaced with coverage if desired
        else:
            ocr_scores[label_id] = COVERAGE_THRESHOLD
    if not match_found:
        for label_id in OCR_KEYWORDS.keys():
            ocr_scores[label_id] = 1.0  # boost all if none matched 


    # ---- 2) Visual embedding ----
    # preprocess expects PIL.Image
    img_tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        if DEVICE == "cuda":
            with torch.cuda.amp.autocast():
                q = model.encode_image(img_tensor)
        else:
            q = model.encode_image(img_tensor)
    q = F.normalize(q.float(), dim=-1)  # [1, D]

    # ---- 3) Similarity to all cluster representatives ----
    # sims_to_clusters: [C]
    sims_to_clusters = (q @ rep_mat.T).squeeze(0)  # cosine similarities
    sims_to_clusters_np = sims_to_clusters.detach().cpu().numpy()

    # Aggregate per-label visual score = max over that label's clusters
    visual_scores: Dict[int, float] = {}
    for lbl, idxs in label_to_cluster_idx.items():
        if not idxs:
            visual_scores[lbl] = 0.0
        else:
            visual_scores[lbl] = float(np.max(sims_to_clusters_np[idxs]))

    # ---- 4) Fuse OCR + Visual and return top-3 labels ----
    # Simple product fusion (as in your previous UI code)
    fused_per_label: Dict[int, float] = {}
    for lbl in visual_scores.keys():
        ocr_s = ocr_scores.get(lbl, COVERAGE_THRESHOLD)
        vis_s = visual_scores[lbl]
        fused_per_label[lbl] = ocr_s * vis_s

    # Convert to human-readable label names
    scores_named = {LABELS_MAP.get(lbl, str(lbl)): fused_per_label[lbl] for lbl in fused_per_label}

    # Top-3
    top3 = dict(sorted(scores_named.items(), key=lambda kv: kv[1], reverse=True)[:3])
    print("Top-3 predictions:", top3)

    print(f"Prediction took {time.time() - t0:.2f}s")
    return top3


# -------------------
# Gradio UI
# -------------------
def launch_ui():
    iface = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil"),
        outputs=gr.Label(num_top_classes=3),
        title="Beer Classifier",
        description="Upload an image, get top-3 predicted labels with OCR+visual fusion",
    )
    iface.launch(server_name="0.0.0.0", server_port=20720)


if __name__ == "__main__":
    launch_ui()
