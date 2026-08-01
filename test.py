# [tongtong] 22:45 新增 DT-MIL 非晶数据测试入口，加载 checkpoint 并输出指标和逐样本分类概率。
"""Evaluate a trained DT-MIL checkpoint on an amorphous-data split."""

import argparse
import csv
import json
from pathlib import Path

import torch

from datasets import build_dataset
from models import build_wsi_feat
from train import add_shared_args, build_loader, seed_everything, summarize_metrics


@torch.no_grad()
def run_test(model, criterion, loader, dataset, device, args):
    model.eval()
    criterion.eval()
    total_loss = 0.0
    total_samples = 0
    confusion = torch.zeros((args.num_class, args.num_class), dtype=torch.long)
    rows = []

    for samples, targets in loader:
        samples = samples.to(device, non_blocking=True)
        labels = torch.stack([target["label"] for target in targets]).to(
            device, non_blocking=True
        )
        outputs = model(samples)
        probabilities = torch.softmax(outputs, dim=1)
        predictions = probabilities.argmax(dim=1)
        loss = criterion(outputs, labels)

        batch_size = labels.numel()
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        for label, prediction in zip(labels.detach().cpu(), predictions.detach().cpu()):
            confusion[int(label), int(prediction)] += 1

        for target, label, prediction, probability in zip(
            targets,
            labels.detach().cpu(),
            predictions.detach().cpu(),
            probabilities.detach().cpu(),
        ):
            pid = int(target["pid"])
            sample_id = dataset.wsi_loc[pid][0]
            rows.append(
                {
                    "sample_id": sample_id,
                    "target": int(label),
                    "prediction": int(prediction),
                    "pred_unstable": float(probability[0]),
                    "pred_stable": float(probability[1]),
                }
            )

    return summarize_metrics(total_loss, total_samples, confusion), rows


def main(args):
    if args.num_class != 2:
        raise ValueError("The current amorphous test output requires --num_class 2")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    seed_everything(args.seed)
    device = torch.device(args.device)
    dataset = build_dataset(args.split, args)
    loader = build_loader(dataset, args, shuffle=False)
    model, criterion = build_wsi_feat(args)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    criterion.to(device)

    metrics, rows = run_test(model, criterion, loader, dataset, device, args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / f"predictions_{args.split}.csv"
    with prediction_path.open("w", newline="", encoding="utf-8-sig") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = output_dir / f"metrics_{args.split}.json"
    summary_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Predictions: {prediction_path}")
    print(f"Metrics: {summary_path}")


def get_test_parser():
    parser = argparse.ArgumentParser("DT-MIL amorphous testing")
    add_shared_args(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--output_dir", default="./results/amorphous_test")
    return parser


if __name__ == "__main__":
    main(get_test_parser().parse_args())
