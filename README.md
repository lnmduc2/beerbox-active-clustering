**Project Overview**:
- **Purpose**: This repo contains a small image clustering + OCR+vision fusion pipeline for labeling beer images and a lightweight Gradio inference app.

**Execution Order**:
- **Note**: The numeric prefixes in filenames (e.g. `1_`, `2_`, ...) indicate the intended execution order in the pipeline.
	- `1_select_images.py` : sample/select images to operate on
	- `2_embedding.py` : compute CLIP-style image embeddings for the candidate pool
	- `3_retrieve_from_golden.py` : called in iteration 1: retrieval of the first set of labeled samples using a small golden corpus of 50 images
	- `3_retrieve_from_prev_iters.py` : from iteration 2: full retrieval pipeline (OCR + visual matching → raw results) based on previous iterations
	- `4_build_clusters.py` : recluster label folders into cluster_info (representatives, filenames, embeddings)
	- `5_app.py` : Gradio-based inference UI that fuses OCR + visual similarity for prediction

**Quick Start — Environment & Dependencies**
- **Python**: 3.8+ recommended. Use a virtualenv or conda env.
- **Core Python packages**: `torch`, `open-clip-torch` (imported as `open_clip`), `Pillow`, `pandas`, `numpy`, `gradio`, `rapidfuzz`, `hdbscan`, `paddleocr`, `paddlepaddle`.
- Example (CPU-friendly) install sequence — adapt CUDA packages for GPU:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install PyTorch (choose the correct command for your CUDA version from https://pytorch.org)
pip3 install torch --force-reinstall --pre torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 
pip install open-clip-torch pillow numpy pandas gradio rapidfuzz hdbscan
# PaddleOCR + paddlepaddle (follow the official paddlepaddle install instructions for GPU)
pip install paddlepaddle paddleocr
```

If you run into Paddle install issues, follow the official guide at: https://github.com/PaddlePaddle/PaddleOCR

**Data layout (important paths)**
- `data/global/all_images` : full image pool
- `data/selected_images.txt` : image list produced by step 1
- `data/global/all_embeddings.pt` : embeddings produced by step 2 (saved dict with `filenames` + `embeddings`)
- `data/iter_<k>/results_raw` : retrieval outputs (raw images copied by predicted label) after running step 3 of iteration k
- `data/iter_<k>/cluster_info.npy` : unified cluster structure used by the app and retrieval scripts after running step 4 of iteration k

**Run the full pipeline (recommended order)**


1) **Sample images (create `data/selected_images.txt`)**

```bash
python 1_select_images.py
```

2) **Compute embeddings for the selected images**

```bash
python 2_embedding.py \
	--image_dir data/global/all_images \
	--txt_file data/selected_images.txt \
	--output_file data/global/all_embeddings.pt \
	--device cuda   # or --device cpu
```

3) **Run retrieval to create candidate label folders (two options):**
- Use the small golden-corpus helper (iteration 1):

```bash
python 3_retrieve_from_golden.py
```

- Or run the main retrieval pipeline from iteration 2 (OCR + visual fusion → `data/iter_<ITER>/results_raw`):

```bash
python 3_retrieve_from_prev_iters.py
```

***Note:*** *results_raw is manually inspected by an annotator to remove misclassified samples, keeping only samples with correct labels.*

4) **Build clusters (consumes `results_cleaned` and optionally previous `cluster_info.npy`)**

```bash
python 4_build_clusters.py
```

This will save `data/iter_<ITER>/cluster_info.npy` which contains the unified structure consumed by the app and the retrieval script.

5) **Launch the inference app (Gradio)**

```bash
bash 5_app.sh
```

Open the URL printed by Gradio (default `http://127.0.0.1:20720`) and upload images for top-3 fused predictions (OCR + visual similarity).

**Notes and runtime tips**
- GPU is strongly recommended for steps that encode images (`2_embedding.py`, `4_build_clusters.py`, `3_retrieve_from_prev_iters.py`, and `5_app.py`) — pass `--device cuda` or let scripts detect CUDA automatically.
- The OCR pipeline uses `PaddleOCR` via `util/ocr_helpers.py` and fuzzy matching from `rapidfuzz`. If you don't need OCR, you can stub out OCR calls, but fusion quality will drop.
- `util/ocr_batch.py` is used to detect OCR text for all images at training step, the results are then consequently stored in `ocr_results.jsonl` → `ocr_results.csv`
- `labels_map.py` provides human-readable label names for the UI.
- If you want to re-run a single step with a different iteration id, edit the `ITER` constant at the bottom of the script or update the paths passed to the scripts accordingly.

**Where to look for outputs**
- Embeddings of all images: `data/global/all_embeddings.pt`
- Retrieval (step 3): `data/iter_<k>/results_raw` and `data/iter_<k>/results_cleaned`
- Cluster info (step 4) (used by app): `data/iter_<k>/cluster_info.npy`
- Final decisions and score matrices (from retrieval): `data/iter_<k>/results_raw/final_decisions.csv`, `ocr_cluster_scores.npy`, `sim_scores.npy`

**Troubleshooting**
- If image encoding fails, ensure `Pillow` can open images and that paths in `data/global/all_images` are valid.
- If PaddleOCR is not found or fails at import, re-check `paddlepaddle` installation for your platform and CUDA version.
- For mismatch in label keys (OCR keywords): keys in `ocr_identifiers.py` must be integers — the code assumes integer label IDs.
