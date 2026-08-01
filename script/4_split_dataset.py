# [tongtong] 22:02 新增非晶数据集分层划分脚本，生成 DT-MIL 所需的训练、验证和测试清单。
"""Create stratified train/validation/test lists for the amorphous dataset."""

import argparse
import random
from collections import Counter
from pathlib import Path


LABELS = {"unstable": 0, "stable": 1}


def parse_label(sample_id: str) -> int:
    matches = [label for name, label in LABELS.items() if f"_{name}_" in sample_id]
    if len(matches) != 1:
        raise ValueError(f"Cannot determine a unique label from sample name: {sample_id}")
    return matches[0]


def split_group(samples, train_ratio: float, val_ratio: float):
    count = len(samples)
    train_end = round(count * train_ratio)
    val_end = train_end + round(count * val_ratio)
    return samples[:train_end], samples[train_end:val_end], samples[val_end:]


def write_list(output_path: Path, samples):
    lines = [f"{sample_id},{feature_path.as_posix()},{label}\n" for sample_id, feature_path, label in samples]
    output_path.write_text("".join(lines), encoding="utf-8")


def describe(name: str, samples):
    counts = Counter(label for _, _, label in samples)
    print(
        f"{name}: total={len(samples)}, unstable={counts[0]}, stable={counts[1]}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=Path("data/amorphous_merged_features")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/amorphous_splits")
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"input directory does not exist: {args.input_dir}")
    if args.train_ratio <= 0 or args.val_ratio <= 0:
        parser.error("train and validation ratios must be positive")
    if args.train_ratio + args.val_ratio >= 1:
        parser.error("train_ratio + val_ratio must be less than 1")

    grouped = {0: [], 1: []}
    for feature_path in sorted(args.input_dir.glob("*.pkl")):
        sample_id = feature_path.stem
        label = parse_label(sample_id)
        # Store a workspace-relative path, matching the original DT-MIL lists.
        relative_path = Path("./data/amorphous_merged_features") / feature_path.name
        grouped[label].append((sample_id, relative_path, label))
    if not any(grouped.values()):
        parser.error(f"no merged .pkl files found in {args.input_dir}")

    rng = random.Random(args.seed)
    train_samples, val_samples, test_samples = [], [], []
    for label in sorted(grouped):
        rng.shuffle(grouped[label])
        train, val, test = split_group(
            grouped[label], args.train_ratio, args.val_ratio
        )
        train_samples.extend(train)
        val_samples.extend(val)
        test_samples.extend(test)

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    rng.shuffle(test_samples)

    train_ids = {sample[0] for sample in train_samples}
    val_ids = {sample[0] for sample in val_samples}
    test_ids = {sample[0] for sample in test_samples}
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError("Dataset splits overlap")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_list(args.output_dir / "train.txt", train_samples)
    write_list(args.output_dir / "val.txt", val_samples)
    write_list(args.output_dir / "test.txt", test_samples)

    print(f"seed={args.seed}")
    describe("train", train_samples)
    describe("val", val_samples)
    describe("test", test_samples)
    print(f"Done: lists saved to {args.output_dir}")


if __name__ == "__main__":
    main()
