import os
import random

# set seed for reproducibility
SEED = 42
random.seed(SEED)

# directory containing all images
image_dir = "data/global/all_images"

# list all files in directory (filter images if needed)
all_images = [f for f in os.listdir(image_dir) if os.path.isfile(os.path.join(image_dir, f))]

# randomly sample 2000 images (adjust if fewer available)
sample_size = 2000
if len(all_images) < sample_size:
    raise ValueError(f"Not enough images in {image_dir}, only found {len(all_images)}")

selected_images = random.sample(all_images, sample_size)

# sort filenames before saving
selected_images.sort()

# write to txt file inside data/
output_file = "data/selected_images.txt"
with open(output_file, "w") as f:
    for img in selected_images:
        f.write(img + "\n")

print(f"Randomly selected {sample_size} images written to {output_file}")
