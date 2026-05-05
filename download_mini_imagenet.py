"""
Download timm/mini-imagenet from HuggingFace and save it in the
ImageNet folder structure expected by flux_forward_backward.py:

    <output_dir>/
        n01532829/
            img_00000.jpg
            img_00001.jpg
            ...
        n01558993/
            ...

Usage:
    pip install datasets pillow tqdm

    # Download validation split only (5000 images, ~500MB, fastest)
    python download_mini_imagenet.py --split validation --output_dir ./mini_imagenet_val

    # Download test split (also 5000 images, actual ImageNet val images)
    python download_mini_imagenet.py --split test --output_dir ./mini_imagenet_test

    # Download all splits (65k images, ~7GB)
    python download_mini_imagenet.py --split all --output_dir ./mini_imagenet

Notes:
    - No HuggingFace account required (dataset is public)
    - 'test' split = 50 images per class from real ImageNet validation set
    - 'validation' split = 10k images from ImageNet train set
    - Labels are synset IDs like 'n01532829' — matches flux_forward_backward.py
"""

import argparse
import os
from pathlib import Path

from PIL import Image
from tqdm import tqdm


def download_and_save(split, output_dir):
    # Import here so error is clear if datasets not installed
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")

    print(f"Loading timm/mini-imagenet split='{split}' from HuggingFace...")
    print("(This will cache the Parquet files in ~/.cache/huggingface/datasets/)")

    if split == "all":
        splits_to_download = ["train", "validation", "test"]
    else:
        splits_to_download = [split]

    for sp in splits_to_download:
        print(f"\n--- Processing split: {sp} ---")
        ds = load_dataset("timm/mini-imagenet", split=sp, trust_remote_code=True)

        split_dir = Path(output_dir) / sp if split == "all" else Path(output_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

        # Build int -> synset string mapping from dataset features
        # e.g. 0 -> 'n01532829'
        label_feature = ds.features["label"]
        int2synset = {i: label_feature.int2str(i) for i in range(label_feature.num_classes)}

        skipped = 0
        saved = 0

        for idx, sample in enumerate(tqdm(ds, desc=f"  Saving {sp}")):
            pil_img = sample["image"]
            label_int = sample["label"]
            label = int2synset[label_int]  # e.g. 'n01532829'

            # Create class subdirectory
            class_dir = split_dir / label
            class_dir.mkdir(exist_ok=True)

            out_path = class_dir / f"img_{idx:06d}.jpg"

            if out_path.exists():
                skipped += 1
                continue

            # Convert to RGB (some images may be grayscale or RGBA)
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")

            pil_img.save(out_path, "JPEG", quality=95)
            saved += 1

        print(f"  Saved: {saved}, Skipped (already exist): {skipped}")
        print(f"  Output: {split_dir.resolve()}")

        # Print class count summary
        class_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
        total_imgs = sum(len(list(d.glob("*.jpg"))) for d in class_dirs)
        print(f"  Classes: {len(class_dirs)}, Total images: {total_imgs}")

    print("\nDone! Use this as --data_dir in flux_forward_backward.py")
    final_dir = Path(output_dir) if split != "all" else Path(output_dir)
    print(f"  --data_dir {final_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Download timm/mini-imagenet into ImageNet folder structure"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["train", "validation", "test", "all"],
        help=(
            "Which split to download. "
            "'validation' = 10k images (fast). "
            "'test' = 5k images from real ImageNet val (recommended for experiment). "
            "'all' = all 65k images."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./mini_imagenet",
        help="Where to save the images in folder structure",
    )
    args = parser.parse_args()

    download_and_save(args.split, args.output_dir)


if __name__ == "__main__":
    main()