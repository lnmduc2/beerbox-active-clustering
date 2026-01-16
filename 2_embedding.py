import os
import argparse
import torch
import torch.nn.functional as F
from PIL import Image
from open_clip import create_model_from_pretrained, get_tokenizer

def get_embeddings(model_name, image_dir, txt_file, output_file, start_idx=0, end_idx=None, device="cuda"):
    # Load model + preprocess
    model, preprocess = create_model_from_pretrained(model_name, device=device)
    tokenizer = get_tokenizer(model_name)

    # Load image list
    with open(txt_file, "r") as f:
        image_files = [line.strip() for line in f.readlines()]

    if end_idx is None or end_idx > len(image_files):
        end_idx = len(image_files)

    image_files = image_files[start_idx:end_idx]

    embeddings = []
    filenames = []

    for img_name in image_files:
        img_path = os.path.join(image_dir, img_name)
        try:
            image = Image.open(img_path).convert("RGB")
            image = preprocess(image).unsqueeze(0).to(device)

            with torch.no_grad(), torch.cuda.amp.autocast():
                emb = model.encode_image(image)
                emb = F.normalize(emb, dim=-1)

            embeddings.append(emb.cpu())
            filenames.append(img_name)
        except Exception as e:
            print(f"Error with {img_path}: {e}")

    embeddings = torch.cat(embeddings, dim=0)

    # save both filenames + embeddings
    torch.save({"filenames": filenames, "embeddings": embeddings}, output_file)

    print(f"Saved {len(filenames)} embeddings to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="hf-hub:UCSC-VLAA/ViT-L-14-CLIPS-Recap-DataComp-1B")
    parser.add_argument("--image_dir", type=str, default="data/global/all_images")
    parser.add_argument("--txt_file", type=str, default="data/selected_images.txt")
    parser.add_argument("--output_file", type=str, default="data/all_embeddings.pt")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    get_embeddings(
        args.model_name,
        args.image_dir,
        args.txt_file,
        args.output_file,
        args.start_idx,
        args.end_idx,
        args.device
    )
