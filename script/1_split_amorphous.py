# [tongtong] 21:22 新增非晶图片切块脚本；本次增加 1_ 前缀以标明第一步执行。
"""Split each amorphous image into spatially named patches for DT-MIL."""

import argparse
from pathlib import Path

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def split_image(image_path: Path, output_dir: Path, patch_size: int) -> int:
    sample_id = image_path.stem
    sample_dir = output_dir / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)

    patch_paths = []
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        width, height = image.size
        if width % patch_size or height % patch_size:
            raise ValueError(
                f"{image_path.name}: image size {width}x{height} is not divisible "
                f"by patch size {patch_size}"
            )

        for row in range(0, height, patch_size):
            for col in range(0, width, patch_size):
                patch_name = (
                    f"{sample_id}-tile-r{row}-c{col}-"
                    f"{patch_size}x{patch_size}.jpg"
                )
                patch_path = sample_dir / patch_name
                patch = image.crop((col, row, col + patch_size, row + patch_size))
                patch.save(patch_path, format="JPEG", quality=95)
                patch_paths.append(patch_path)

    list_path = output_dir / f"{sample_id}.txt"
    list_path.write_text(
        "".join(f"{path.as_posix()}\n" for path in patch_paths),
        encoding="utf-8",
    )
    return len(patch_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("AmorphousData"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/amorphous_patches")
    )
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N images; useful for a small validation run.",
    )
    args = parser.parse_args()

    if args.patch_size <= 0:
        parser.error("--patch-size must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if not args.input_dir.is_dir():
        parser.error(f"input directory does not exist: {args.input_dir}")

    images = sorted(
        path
        for path in args.input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if args.limit is not None:
        images = images[: args.limit]
    if not images:
        parser.error(f"no supported images found in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    total_patches = 0
    for index, image_path in enumerate(images, start=1):
        count = split_image(image_path, args.output_dir, args.patch_size)
        total_patches += count
        print(f"[{index}/{len(images)}] {image_path.name}: {count} patches")

    print(f"Done: {len(images)} images, {total_patches} patches -> {args.output_dir}")


if __name__ == "__main__":
    main()
