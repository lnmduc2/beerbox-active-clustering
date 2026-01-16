# build_clusters.py
import os
from typing import Dict, Tuple, Any, List, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import hdbscan

from open_clip import create_model_from_pretrained

MIN_CLUSTER_SIZE = 2


# --------------------
# Embedding helpers
# --------------------
def encode_images_in_dir(
    model, preprocess, label_dir: str, device: str
) -> Tuple[np.ndarray, List[str]]:
    """
    Encode all images inside label_dir and return (embeddings[N,D], filenames[N]).
    Returns (empty_array, []) if no files.
    """
    if not os.path.isdir(label_dir):
        return np.zeros((0,)), []

    embs, fns = [], []
    for fname in sorted(os.listdir(label_dir)):
        fpath = os.path.join(label_dir, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            img = Image.open(fpath).convert("RGB")
            tensor = preprocess(img).unsqueeze(0).to(device)
            with torch.no_grad():
                if device == "cuda":
                    with torch.cuda.amp.autocast():
                        e = model.encode_image(tensor)
                else:
                    e = model.encode_image(tensor)
            e = F.normalize(e, dim=-1).cpu().numpy()[0]
            embs.append(e)
            fns.append(fname)
        except Exception as e:
            print(f"[encode_images_in_dir] skip {fpath}: {e}")

    if not embs:
        return np.zeros((0,)), []
    return np.asarray(embs, dtype=np.float32), fns


def reuse_prev_embeddings_for_label(
    prev_cluster_info: Dict[Tuple[int, int], Dict[str, Any]],
    label_id: int,
) -> Tuple[np.ndarray, List[str]]:
    """
    Pull all (embeddings, filenames) from previous cluster_info for this label.
    Useful to avoid recomputing.
    """
    embs_list, fns_list = [], []
    for (lbl, clu), payload in prev_cluster_info.items():
        if lbl != label_id:
            continue
        E = payload.get("embeddings", None)
        F = payload.get("filenames", None)
        if E is None or F is None or len(F) != len(E):
            continue
        embs_list.append(np.asarray(E, dtype=np.float32))
        fns_list += list(F)
    if not embs_list:
        return np.zeros((0,)), []
    return np.vstack(embs_list), fns_list


# --------------------
# Reclustering per label
# --------------------
def recluster_label(
    X: np.ndarray,
    filenames: List[str],
    min_cluster_size: int = MIN_CLUSTER_SIZE,
) -> Dict[int, Dict[str, Any]]:
    """
    Run HDBSCAN on (X, filenames) and return a dict:
      clusters[cluster_id] = {"embeddings": [Nc,D], "filenames": [Nc], "representative_embedding": [D]}
    Cluster IDs are re-assigned to 0..K-1 (fresh numbering).
    """
    if X.ndim != 2 or X.shape[0] == 0:
        return {}

    if X.shape[0] < min_cluster_size:
        # Single cluster with all points
        labels = np.zeros((X.shape[0],), dtype=int)
    else:
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            metric="euclidean",
            cluster_selection_method="eom",
        )
        labels = clusterer.fit_predict(X)
        # convert noise (-1) to a new cluster id
        if np.any(labels == -1):
            labels = labels.copy()
            labels[labels == -1] = labels.max() + 1

    # Make labels contiguous 0..K-1
    uniq = sorted(set(labels.tolist()))
    remap = {old: new for new, old in enumerate(uniq)}
    labels = np.array([remap[l] for l in labels], dtype=int)

    clusters: Dict[int, Dict[str, Any]] = {}
    for clu_id in sorted(set(labels.tolist())):
        idx = np.where(labels == clu_id)[0]
        embs = X[idx]
        fns = [filenames[i] for i in idx]
        rep = embs.mean(axis=0)
        clusters[int(clu_id)] = {
            "embeddings": embs,
            "filenames": fns,
            "representative_embedding": rep,
        }
    return clusters


# --------------------
# Main builder
# --------------------
def build_and_save_cluster_info_recluster_union(
    iter_id: int,
    model_name: str,
    new_raw_dir: str,                 # e.g., data/iter_k/results_cleaned/<label>/*
    new_cluster_info_path: str,           # e.g., data/iter_k/cluster_info.npy
    device: str = "cuda",
    prev_cluster_info_path: Optional[str] = None,   # optional: reuse prior embeddings
    prev_cleaned_dir: Optional[str] = None,         # optional: if no prev embeddings, recompute from images
) -> None:
    """
    For each label:
      - collect OLD items (from prev_cluster_info or prev_cleaned_dir) + NEW items (from new_raw_dir)
      - (re)compute embeddings where needed
      - RECLUSTER the union -> fresh cluster ids 0..K-1
    Save as:
      cluster_info[(label_id:int, cluster_id:int)] = {
        "embeddings": np.ndarray[Nc,D],
        "representative_embedding": np.ndarray[D],
        "filenames": List[str],
        "label_id": int,
        "cluster_id": int,
      }
    """
    os.makedirs(os.path.dirname(new_cluster_info_path), exist_ok=True)

    print(f"[init] loading model {model_name} on {device}")
    model, preprocess = create_model_from_pretrained(model_name, device=device)

    prev_info = None
    if prev_cluster_info_path and os.path.exists(prev_cluster_info_path):
        prev_info = np.load(prev_cluster_info_path, allow_pickle=True).item()
        # sanity check keys
        for k in prev_info.keys():
            assert isinstance(k, tuple) and len(k) == 2 and all(isinstance(x, int) for x in k), f"bad key: {k}"

    # discover label ids from new_raw_dir (and optionally from prev_cleaned_dir)
    def list_label_ints(root: Optional[str]) -> List[int]:
        if not root or not os.path.isdir(root):
            return []
        out = []
        for d in os.listdir(root):
            p = os.path.join(root, d)
            if os.path.isdir(p):
                try:
                    out.append(int(d))
                except Exception:
                    pass
        return out

    labels = sorted(set(list_label_ints(new_raw_dir)) | set(list_label_ints(prev_cleaned_dir)))

    cluster_info: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for label_id in labels:
        print(f"\n[label {label_id}] Collecting old + new")

        # --- OLD ---
        old_X, old_fns = (np.zeros((0,)), [])
        if prev_info is not None:
            old_X, old_fns = reuse_prev_embeddings_for_label(prev_info, label_id)
        elif prev_cleaned_dir:
            old_dir = os.path.join(prev_cleaned_dir, str(label_id))
            old_X, old_fns = encode_images_in_dir(model, preprocess, old_dir, device)

        # --- NEW ---
        new_dir = os.path.join(new_raw_dir, str(label_id))
        new_X, new_fns = encode_images_in_dir(model, preprocess, new_dir, device)

        # --- UNION & de-dup by filename ---
        X_list, fns_list = [], []
        if old_X.ndim == 2 and len(old_fns) > 0:
            X_list.append(old_X); fns_list += old_fns
        if new_X.ndim == 2 and len(new_fns) > 0:
            X_list.append(new_X); fns_list += new_fns

        if not X_list:
            print(f"[label {label_id}] nothing to cluster; skipping")
            continue

        X_all = np.vstack(X_list)
        fns_all = fns_list

        # Deduplicate filenames if any overlap; keep first occurrence
        seen, keep_idx = set(), []
        for i, fn in enumerate(fns_all):
            if fn in seen:
                continue
            seen.add(fn)
            keep_idx.append(i)
        if len(keep_idx) != len(fns_all):
            X_all = X_all[keep_idx]
            fns_all = [fns_all[i] for i in keep_idx]
            print(f"[label {label_id}] dedup -> {len(fns_all)} uniques")

        # --- RECLUSTER fresh ---
        clusters = recluster_label(X_all, fns_all, min_cluster_size=MIN_CLUSTER_SIZE)
        print(f"[label {label_id}] new clusters: {len(clusters)}")

        # store with new contiguous cluster ids
        for clu_id, payload in clusters.items():
            key = (label_id, int(clu_id))
            cluster_info[key] = {
                "embeddings": payload["embeddings"],
                "representative_embedding": payload["representative_embedding"],
                "filenames": payload["filenames"],
                "label_id": int(label_id),
                "cluster_id": int(clu_id),
            }

    np.save(new_cluster_info_path, cluster_info, allow_pickle=True)
    print(f"\n✅ Saved fresh cluster_info to: {new_cluster_info_path}  (total clusters: {len(cluster_info)})")


# --------------------
# Example invocation
# --------------------
if __name__ == "__main__":
    ITER = 2
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    build_and_save_cluster_info_recluster_union(
        iter_id=ITER,
        model_name="hf-hub:UCSC-VLAA/ViT-L-14-CLIPS-Recap-DataComp-1B",
        new_raw_dir=f"data/iter_{ITER}/results_raw",
        new_cluster_info_path=f"data/iter_{ITER}/cluster_info.npy",
        device=DEVICE,
        # Option A (preferred, faster): reuse old embeddings
        prev_cluster_info_path=f"data/iter_{ITER-1}/cluster_info.npy",
        # Option B (fallback): recompute from old images if no prev embeddings
        prev_cleaned_dir=f"data/iter_{ITER-1}/results_cleaned",
    )
