# [tongtong] 21:22 较大幅度修改：重写为 torchvision EfficientNet-B0；本次增加 2_ 前缀以标明第二步执行。
"""Extract EfficientNet-B0 features from DT-MIL patch-list files.

The input directory contains one ``.txt`` file per source image. Each line in
the file points to a spatially named patch produced by ``1_split_amorphous.py``.
For compatibility with the original DT-MIL pipeline, every patch feature is
saved as a pickle dictionary with a 1280-dimensional ``val`` entry.
"""

import argparse
import pickle
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class PatchDataset(Dataset):
    def __init__(self, patch_paths, transform):
        self.patch_paths = patch_paths
        self.transform = transform

    def __len__(self):
        return len(self.patch_paths)

    def __getitem__(self, index):
        patch_path = self.patch_paths[index]
        with Image.open(patch_path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, str(patch_path)


def read_patch_lists(input_dir: Path):
    records = []
    seen = set()
    list_files = sorted(input_dir.glob("*.txt"))
    if not list_files:
        raise ValueError(f"No patch-list .txt files found in {input_dir}")

    for list_path in list_files:
        sample_id = list_path.stem
        for line in list_path.read_text(encoding="utf-8").splitlines():
            value = line.strip()
            if not value:
                continue
            patch_path = Path(value)
            if not patch_path.is_absolute():
                # split_amorphous.py writes workspace-relative paths.
                patch_path = Path.cwd() / patch_path
            patch_path = patch_path.resolve()
            if not patch_path.is_file():
                raise FileNotFoundError(f"Patch does not exist: {patch_path}")
            if patch_path in seen:
                raise ValueError(f"Patch occurs more than once: {patch_path}")
            seen.add(patch_path)
            records.append((sample_id, patch_path))
    return records


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch installation has no CUDA support")
    return device


def build_model(device: torch.device):
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)
    model.classifier = nn.Identity()
    model.eval().to(device)
    return model, weights.transforms()


def extract_features(args):
    device = choose_device(args.device)
    records = read_patch_lists(args.input_dir)
    if args.limit is not None:
        records = records[: args.limit]

    patch_paths = [patch_path for _, patch_path in records]
    sample_by_path = {patch_path: sample_id for sample_id, patch_path in records}
    model, transform = build_model(device)
    dataset = PatchDataset(patch_paths, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    skipped = 0
    with torch.inference_mode():
        for batch_index, (images, path_strings) in enumerate(loader, start=1):
            features = model(images.to(device, non_blocking=True)).cpu().numpy()
            if features.ndim != 2 or features.shape[1] != 1280:
                raise RuntimeError(f"Unexpected feature shape: {features.shape}")

            for path_string, feature in zip(path_strings, features):
                patch_path = Path(path_string)
                sample_id = sample_by_path[patch_path]
                save_dir = args.output_dir / sample_id
                save_dir.mkdir(parents=True, exist_ok=True)
                save_path = save_dir / f"{patch_path.stem}.pkl"
                if save_path.exists() and not args.overwrite:
                    skipped += 1
                    continue
                with save_path.open("wb") as output_file:
                    pickle.dump({"val": feature}, output_file)
                saved += 1

            print(
                f"[{batch_index}/{len(loader)}] processed "
                f"{min(batch_index * args.batch_size, len(dataset))}/{len(dataset)}"
            )

    print(
        f"Done: device={device}, patches={len(dataset)}, saved={saved}, "
        f"skipped={skipped}, output={args.output_dir}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=Path("data/amorphous_patches")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/amorphous_features")
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--limit", type=int, default=None, help="Only process the first N patches"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"input directory does not exist: {args.input_dir}")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    extract_features(args)


if __name__ == "__main__":
    main()
