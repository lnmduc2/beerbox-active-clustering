# retrieval.py
import os
import json
import ast
from typing import Dict, Tuple, Any, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from time import time

import shutil
from pathlib import Path

from util.ocr_helpers import ocr_filter, fuzzy_match, COVERAGE_THRESHOLD
from ocr_identifiers import OCR_KEYWORDS   # keys must be INTs now
from open_clip import create_model_from_pretrained


# ---------- tiny helpers ----------
def load_ocr_data_for_images(ocr_path: str, image_filenames: List[str]) -> pd.Series:
    ocr_df = pd.read_csv(ocr_path).set_index("path")
    ser = ocr_df.loc[image_filenames]["texts"]
    def parse_list(x):
        if isinstance(x, list): return x
        if isinstance(x, str):
            try:
                return json.loads(x)
            except Exception:
                return ast.literal_eval(x)
        return []
    return ser.apply(parse_list)


def export_raw_images(
    decisions: pd.DataFrame,
    image_dir: str,
    output_dir: str,
    group_by_cluster: bool = False,
) -> str:
    """
    Copy top-1 decisions to a raw folder for manual inspection.

    Layout:
      - if group_by_cluster=False:
          <output_dir>/raw/<label_id>/<filename>
      - if group_by_cluster=True:
          <output_dir>/raw/<label_id>/<cluster_id>/<filename>

    Returns
    -------
    str: path to the raw export root.
    """
    raw_root = Path(output_dir) / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)

    # only rank==1 for top-1
    top1 = decisions[decisions["rank"] == 1].copy()

    # Avoid filename collisions by prefixing with the cluster_id (optional but useful)
    for _, row in top1.iterrows():
        lbl = int(row["cluster_label_id"])
        clu = int(row["cluster_id"])
        fname = row["image"]
        src = Path(image_dir) / fname

        if group_by_cluster:
            dst_dir = raw_root / f"{lbl}" / f"{clu}"
        else:
            dst_dir = raw_root / f"{lbl}"
        dst_dir.mkdir(parents=True, exist_ok=True)

        # If you expect duplicate basenames, consider prefixing:
        # dst_name = f"{clu}_{fname}"  # ensures uniqueness across clusters
        dst = dst_dir / fname

        try:
            shutil.copy2(src, dst)
        except Exception as e:
            print(f"[export_raw_images] Could not copy {src} -> {dst}: {e}")

    print(f"[export_raw_images] Exported {len(top1)} images to {raw_root}")
    # Create a manifest for quick review
    manifest_path = raw_root / "manifest.csv"
    top1.to_csv(manifest_path, index=False)
    print(f"[export_raw_images] Wrote manifest: {manifest_path}")
    return str(raw_root)



# ================================================================
# 1) LOAD CLUSTERS (already in final structure)
# ================================================================
def load_clusters_info(cluster_info_path: str) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """
    Loads the unified structure created by build_clusters.py:
      cluster_info[(label_id:int, cluster_id:int)] = { ... }
    """
    data = np.load(cluster_info_path, allow_pickle=True).item()
    # Optional: sanity check that keys are tuples of ints
    for k in data.keys():
        assert isinstance(k, tuple) and len(k) == 2 and all(isinstance(x, int) for x in k), \
            f"Bad key in cluster_info: {k}"
    return data


# ================================================================
# 2) OCR SCORE MATRICES (labels are INTs)
# ================================================================
def calculate_ocr_scores(
    ocr_path: str,
    selected_files: List[str],
    ocr_keywords: Dict[int, List[str]],
    clusters_info: Dict[Tuple[int, int], Dict[str, Any]],
    coverage_threshold: float = COVERAGE_THRESHOLD,
):
    """
    Returns:
      ocr_label_scores: (N, L)
      ocr_cluster_scores: (N, C)
      meta: {'label_ids_order': List[int], 'cluster_keys': List[Tuple[int,int]]}
    """
    all_ocr_texts = load_ocr_data_for_images(ocr_path, selected_files).apply(ocr_filter)

    N, L = len(selected_files), len(ocr_keywords)
    ocr_label_scores = np.full((N, L), coverage_threshold, dtype=np.float32)

    t0 = time()
    for i, texts in enumerate(all_ocr_texts.tolist()):
        for j, lid in enumerate(ocr_keywords):
            coverage, is_match = fuzzy_match(texts, ocr_keywords[lid])
            ocr_label_scores[i, j] = coverage if is_match else coverage_threshold
    print(f"[OCR] label matrix {ocr_label_scores.shape} computed in {time()-t0:.2f}s")

    # Expand to clusters (each cluster inherits its label column)
    cluster_keys = sorted(clusters_info.keys(), key=lambda k: (k[0], k[1]))
    cluster_cols = [lbl for (lbl, _clu) in cluster_keys]
    ocr_cluster_scores = ocr_label_scores[:, cluster_cols].copy()
    print(f"[OCR] cluster matrix {ocr_cluster_scores.shape} expanded from labels")

    meta = {"label_ids_order": list(ocr_keywords.keys()), "cluster_keys": cluster_keys}
    print(f"Meta: {meta}")
    return ocr_label_scores, ocr_cluster_scores, meta


# ================================================================
# 3) IMAGE SIMILARITY (image → cluster)
# ================================================================
def calculate_image_similarity_scores(
    model_name: str,
    image_dir: str,
    selected_files: List[str],
    clusters_info: Dict[Tuple[int, int], Dict[str, Any]],
    device: str = "cuda",
):
    """
    Returns:
      sims: (N, C)
      cluster_keys: List[(label_id, cluster_id)]
    """
    model, preprocess = create_model_from_pretrained(model_name, device=device)

    # encode candidates
    embs = []
    for sf in selected_files:
        img = Image.open(os.path.join(image_dir, sf)).convert("RGB")
        tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            if device == "cuda":
                with torch.amp.autocast("cuda"):
                    e = model.encode_image(tensor)
            else:
                e = model.encode_image(tensor)
        e = F.normalize(e, dim=-1)
        embs.append(e)
    cand = torch.cat(embs, dim=0)  # (N, D)
    print(f"[Vision] encoded {cand.shape[0]} images")

    # stack cluster representatives
    cluster_keys = sorted(clusters_info.keys(), key=lambda k: (k[0], k[1]))
    rep_list = [torch.tensor(clusters_info[k]["representative_embedding"]).unsqueeze(0) for k in cluster_keys]
    reps = torch.cat(rep_list, dim=0).to(cand.device)
    if reps.dtype != cand.dtype:
        reps = reps.to(cand.dtype)

    sims = (cand @ reps.T).detach().cpu().numpy().astype(np.float32)  # (N, C)
    print(f"[Vision] sims matrix {sims.shape}")
    return sims, cluster_keys


# ================================================================
# 4) FUSE & DECIDE
# ================================================================
def combine_and_decide(
    ocr_cluster_scores: np.ndarray,
    sim_scores: np.ndarray,
    cluster_keys: List[Tuple[int, int]],
    selected_files: List[str],
    w_ocr: float = 1.0,
    w_vis: float = 1.0,
    topk: int = 1,
) -> pd.DataFrame:
    import pandas as pd
    assert ocr_cluster_scores.shape == sim_scores.shape
    N, C = sim_scores.shape

    def minmax(x):
        x_min, x_max = x.min(), x.max()
        if x_max <= x_min:
            return np.zeros_like(x, dtype=np.float32)
        return (x - x_min) / (x_max - x_min)

    # ocr_n = minmax(ocr_cluster_scores)
    # vis_n = minmax(sim_scores)
    # No standardization; keep raw scores
    ocr_n = ocr_cluster_scores
    vis_n = sim_scores
    fused = w_ocr * ocr_n + w_vis * vis_n

    rows = []
    for i, fname in enumerate(selected_files):
        idxs = np.argpartition(-fused[i], kth=min(topk, C) - 1)[:topk]      # use this to get topk
        idxs = idxs[np.argsort(-fused[i, idxs])]
        for r, c in enumerate(idxs):
            lbl_id, clu_id = cluster_keys[c]
            rows.append({
                "image": fname,
                "rank": r + 1,
                "cluster_label_id": int(lbl_id),
                "cluster_id": int(clu_id),
                "score": float(fused[i, c]),
                "score_ocr": float(ocr_n[i, c]),
                "score_vis": float(vis_n[i, c]),
            })
    return pd.DataFrame(rows)


# ================================================================
# Wire it up
# ================================================================
def run_pipeline(
    cluster_info_path: str,
    ocr_path: str,
    image_dir: str,
    output_dir: str,
    model_name: str,
    device: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)

    # 1) load clusters_info
    clusters_info = load_clusters_info(cluster_info_path)
    print(f"Loaded {len(clusters_info)} clusters")

    # 2) choose candidates not seen before
    all_image_files = sorted(os.listdir(image_dir))
    used = set(fn for v in clusters_info.values() for fn in v["filenames"])
    pool = [f for f in all_image_files if f not in used]
    rng = np.random.default_rng(42)
    selected_files = list(rng.choice(pool, size=min(2000, len(pool)), replace=False))

    # 3) OCR matrices (labels are INTs)
    ocr_label_scores, ocr_cluster_scores, meta = calculate_ocr_scores(
        ocr_path=ocr_path,
        selected_files=selected_files,
        ocr_keywords=OCR_KEYWORDS,          # ensure keys are ints
        clusters_info=clusters_info,
        coverage_threshold=COVERAGE_THRESHOLD,
    )

    # 4) Visual similarity
    sim_scores, cluster_keys = calculate_image_similarity_scores(
        model_name=model_name,
        image_dir=image_dir,
        selected_files=selected_files,
        clusters_info=clusters_info,
        device=device,
    )

    # 5) Fuse & decide
    decisions = combine_and_decide(
        ocr_cluster_scores=ocr_cluster_scores,
        sim_scores=sim_scores,
        cluster_keys=cluster_keys,
        selected_files=selected_files,
        w_ocr=0.5,
        w_vis=0.5,
        topk=3,
    )

    # Save artifacts
    np.save(os.path.join(output_dir, "ocr_label_scores.npy"), ocr_label_scores)
    np.save(os.path.join(output_dir, "ocr_cluster_scores.npy"), ocr_cluster_scores)
    np.save(os.path.join(output_dir, "sim_scores.npy"), sim_scores)
    decisions.to_csv(os.path.join(output_dir, "final_decisions.csv"), index=False)

    with open(os.path.join(output_dir, "ocr_meta.json"), "w") as f:
        json.dump(
            {
                "label_ids_order": meta["label_ids_order"],   # List[int]
                "cluster_keys": [(int(a), int(b)) for (a, b) in cluster_keys],
                "selected_files": selected_files,
            },
            f,
            indent=2,
        )

    # Export images for manual inspection <<<
    export_raw_images(
        decisions=decisions,
        image_dir=image_dir,
        output_dir=output_dir,
        group_by_cluster=False,   # flip to True if you want label/cluster subfolders
    )

    print(decisions.head())


if __name__ == "__main__":
    ITER = 2
    run_pipeline(
        cluster_info_path=f"data/iter_{ITER-1}/cluster_info.npy",   # produced by build_clusters.py
        ocr_path="ocr_results.csv",
        image_dir="data/global/all_images",
        output_dir=f"data/iter_{ITER}/results_raw",
        model_name="hf-hub:UCSC-VLAA/ViT-L-14-CLIPS-Recap-DataComp-1B",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
