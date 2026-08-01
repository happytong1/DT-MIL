# [tongtong] 21:22 较大幅度修改：重写特征合并流程；本次增加 3_ 前缀以标明第三步执行。
"""Merge per-patch EfficientNet features into one DT-MIL bag per image."""

import argparse
import pickle
import re
from pathlib import Path


PATCH_PATTERN = re.compile(
    r"-tile-r(?P<row>\d+)-c(?P<col>\d+)-(?P<size>\d+)x(?P=size)$"
)


def patch_position(feature_path: Path):
    match = PATCH_PATTERN.search(feature_path.stem)
    if match is None:
        raise ValueError(f"Invalid spatial patch name: {feature_path.name}")
    return int(match.group("row")), int(match.group("col"))


def merge_sample(sample_dir: Path, output_dir: Path, overwrite: bool):
    feature_paths = sorted(sample_dir.glob("*.pkl"), key=patch_position)
    if not feature_paths:
        raise ValueError(f"No patch features found in {sample_dir}")

    positions = [patch_position(path) for path in feature_paths]
    if len(positions) != len(set(positions)):
        raise ValueError(f"Duplicate patch coordinates in {sample_dir}")

    merged = []
    for feature_path in feature_paths:
        with feature_path.open("rb") as input_file:
            feature = pickle.load(input_file)
        if "val" not in feature:
            raise ValueError(f"Missing 'val' feature in {feature_path}")
        feature["feat_name"] = feature_path.stem
        merged.append(feature)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{sample_dir.name}.pkl"
    if output_path.exists() and not overwrite:
        return output_path, len(merged), False
    with output_path.open("wb") as output_file:
        pickle.dump(merged, output_file)
    return output_path, len(merged), True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=Path("data/amorphous_features")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/amorphous_merged_features")
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"input directory does not exist: {args.input_dir}")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    sample_dirs = sorted(path for path in args.input_dir.iterdir() if path.is_dir())
    if args.limit is not None:
        sample_dirs = sample_dirs[: args.limit]
    if not sample_dirs:
        parser.error(f"no sample directories found in {args.input_dir}")

    for index, sample_dir in enumerate(sample_dirs, start=1):
        output_path, count, written = merge_sample(
            sample_dir, args.output_dir, args.overwrite
        )
        state = "saved" if written else "skipped"
        print(f"[{index}/{len(sample_dirs)}] {sample_dir.name}: {count} patches, {state}")

    print(f"Done: {len(sample_dirs)} image bags -> {args.output_dir}")


if __name__ == "__main__":
    main()
