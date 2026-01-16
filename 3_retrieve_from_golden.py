import os
import torch
import torch.nn.functional as F
import shutil
from PIL import Image
from open_clip import create_model_from_pretrained

# golden corpus sample paths
sample_paths = {
    "0": "data/iter_0/Q02/0/image2.png",
    "1": "data/iter_0/Q02/1/image5.png",
    "2": "data/iter_0/Q02/2/image6.png",
    "3": "data/iter_0/Q02/3/image15.png",
    "4": "data/iter_0/Q02/4/image16.png",
    "5": "data/iter_0/Q02/5/image22.png",
    "6": "data/iter_0/Q02/6/image23.png",
    "7": "data/iter_0/Q02/7/image28.png",
    "8": "data/iter_0/Q02/8/image31.png",
    "9": "data/iter_0/Q02/9/image32.png",
    "10": "data/iter_0/Q02/10/image34.png",
    "11": "data/iter_0/Q02/11/image35.png",
    "12": "data/iter_0/Q02/12/image36.png",
    "13": "data/iter_0/Q02/13/image37.png",
    "14": "data/iter_0/Q02/14/image38.png",
    "15": "data/iter_0/Q02/15/image39.png"
}

def main(model_name, embeddings_file, image_dir, output_dir, device):
    # load model
    model, preprocess = create_model_from_pretrained(model_name, device=device)

    # load candidate embeddings
    saved = torch.load(embeddings_file)
    candidate_files = saved["filenames"]
    candidate_embs = saved["embeddings"].to(device)   # (2000, D)

    # compute golden corpus embeddings
    golden_files = list(sample_paths.values())
    golden_labels = list(sample_paths.keys())

    golden_embs = []
    for gf in golden_files:
        image = Image.open(gf).convert("RGB")
        image = preprocess(image).unsqueeze(0).to(device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            emb = model.encode_image(image)
            emb = F.normalize(emb, dim=-1)
        golden_embs.append(emb)
    golden_embs = torch.cat(golden_embs, dim=0)  # (5, D)

    # similarity matrix: (5, 2000)
    sims = golden_embs @ candidate_embs.T

    # create output folders
    os.makedirs(output_dir, exist_ok=True)

    for i, label in enumerate(golden_labels):
        label_dir = os.path.join(output_dir, label)
        os.makedirs(label_dir, exist_ok=True)

        # top-50 indices
        topk = torch.topk(sims[i], k=50).indices.tolist()
        for rank, idx in enumerate(topk):
            src = os.path.join(image_dir, candidate_files[idx])
            dst = os.path.join(label_dir, f"{rank:02d}_{os.path.basename(src)}")
            try:
                shutil.copy(src, dst)
            except Exception as e:
                print(f"Could not copy {src}: {e}")

        print(f"Stored top-50 similar images for label {label} in {label_dir}")


if __name__ == "__main__":
    ITER = 1
    main(model_name="hf-hub:UCSC-VLAA/ViT-L-14-CLIPS-Recap-DataComp-1B",
         embeddings_file="data/global/all_embeddings.pt",
         image_dir="data/global/all_images",
         output_dir=f"data/iter_{ITER}/results_raw",
         device="cuda")
