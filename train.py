# [tongtong] 23:06 小幅度修改：默认 batch size 由 8 调整为 32。
# [tongtong] 23:03 小幅度修改：默认训练轮数由 50 调整为 100。
# [tongtong] 22:55 小幅度修改：使用彩色单行进度条显示训练状态，避免终端刷屏。
# [tongtong] 22:51 小幅度修改：逐轮保存训练和验证指标，供训练过程可视化。
# [tongtong] 22:45 较大幅度修改：移除对 main.py 的依赖，内置 DT-MIL 参数并保留训练、验证和断点功能。
"""Train DT-MIL on the precomputed amorphous-image feature maps."""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import build_dataset
from models import build_wsi_feat
from util.misc import collate_fn


def show_progress(epoch, total_epochs, step, total_steps, loss=None, summary=None):
    """Render one ANSI-colored line and overwrite it on the next update."""
    ratio = step / max(total_steps, 1)
    width = 24
    completed = min(width, int(width * ratio))
    bar = "#" * completed + "-" * (width - completed)
    color = "\033[96m" if summary is None else "\033[92m"
    reset = "\033[0m"
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR") is not None:
        color = reset = ""
    text = (
        f"Epoch {epoch:02d}/{total_epochs:02d} [{bar}] "
        f"{step:03d}/{total_steps:03d} ({ratio:6.1%})"
    )
    if loss is not None:
        text += f" loss={loss:.5f}"
    if summary is not None:
        text += (
            f" | train={summary['train_accuracy']:.1%}"
            f" val={summary['val_accuracy']:.1%}"
            f" best={summary['best_score']:.1%}"
        )
    print(f"\r\033[2K{color}{text}{reset}", end="", flush=True)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_loader(dataset, args, shuffle):
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=args.device.startswith("cuda"),
        persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def update_confusion(confusion, labels, predictions):
    for label, prediction in zip(labels.detach().cpu(), predictions.detach().cpu()):
        confusion[int(label), int(prediction)] += 1


def summarize_metrics(total_loss, total_samples, confusion):
    correct = confusion.diag().sum().item()
    class_count = confusion.sum(dim=1)
    class_recall = confusion.diag().float() / class_count.clamp_min(1)
    return {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": correct / max(total_samples, 1),
        "balanced_accuracy": class_recall.mean().item(),
        "recall_unstable": class_recall[0].item(),
        "recall_stable": class_recall[1].item(),
    }


def train_one_epoch(model, criterion, loader, optimizer, device, args, epoch):
    model.train()
    criterion.train()
    total_loss = 0.0
    total_samples = 0
    confusion = torch.zeros((args.num_class, args.num_class), dtype=torch.long)

    for step, (samples, targets) in enumerate(loader, start=1):
        samples = samples.to(device, non_blocking=True)
        labels = torch.stack([target["label"] for target in targets]).to(
            device, non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)
        outputs = model(samples)
        loss = criterion(outputs, labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}, step {step}: {loss}")
        loss.backward()
        if args.clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_max_norm)
        optimizer.step()

        batch_size = labels.numel()
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        update_confusion(confusion, labels, outputs.argmax(dim=1))

        show_progress(
            epoch + 1, args.epochs, step, len(loader), loss=loss.item()
        )

    return summarize_metrics(total_loss, total_samples, confusion)


@torch.no_grad()
def evaluate(model, criterion, loader, device, args, split, verbose=True):
    model.eval()
    criterion.eval()
    total_loss = 0.0
    total_samples = 0
    confusion = torch.zeros((args.num_class, args.num_class), dtype=torch.long)

    for samples, targets in loader:
        samples = samples.to(device, non_blocking=True)
        labels = torch.stack([target["label"] for target in targets]).to(
            device, non_blocking=True
        )
        outputs = model(samples)
        loss = criterion(outputs, labels)
        batch_size = labels.numel()
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        update_confusion(confusion, labels, outputs.argmax(dim=1))

    metrics = summarize_metrics(total_loss, total_samples, confusion)
    if verbose:
        print(f"{split}: {json.dumps(metrics, ensure_ascii=False)}")
    return metrics


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_score, args):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
            "args": vars(args),
        },
        temporary_path,
    )
    os.replace(temporary_path, path)


def save_history(path, history):
    """Atomically save per-epoch metrics for later visualization."""
    path = Path(path)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary_path, path)


def main(args):
    if args.num_class != 2:
        raise ValueError("The current metrics and amorphous labels require --num_class 2")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    seed_everything(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "args.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    train_dataset = build_dataset("train", args)
    val_dataset = build_dataset("val", args)
    test_dataset = build_dataset("test", args)
    train_loader = build_loader(train_dataset, args, shuffle=True)
    val_loader = build_loader(val_dataset, args, shuffle=False)
    test_loader = build_loader(test_dataset, args, shuffle=False)

    model, criterion = build_wsi_feat(args)
    model.to(device)
    criterion.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_drop, gamma=0.1
    )

    start_epoch = 0
    best_score = float("-inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_score = checkpoint.get("best_score", best_score)
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"device={device}, trainable_parameters={trainable:,}")
    print(
        f"samples: train={len(train_dataset)}, val={len(val_dataset)}, "
        f"test={len(test_dataset)}"
    )

    latest_path = output_dir / "checkpoint_latest.pth"
    best_path = output_dir / "checkpoint_best.pth"
    history_path = output_dir / "history.json"
    history = []
    if args.resume and history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        history = [item for item in history if item["epoch"] <= start_epoch]
    start_time = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(
            model, criterion, train_loader, optimizer, device, args, epoch
        )
        val_metrics = evaluate(
            model, criterion, val_loader, device, args, "val", verbose=False
        )
        scheduler.step()

        score = val_metrics["balanced_accuracy"]
        if score > best_score:
            best_score = score
            save_checkpoint(
                best_path, model, optimizer, scheduler, epoch, best_score, args
            )
        save_checkpoint(
            latest_path, model, optimizer, scheduler, epoch, best_score, args
        )
        history.append(
            {
                "epoch": epoch + 1,
                "learning_rate": learning_rate,
                "train": train_metrics,
                "val": val_metrics,
            }
        )
        save_history(history_path, history)
        show_progress(
            epoch + 1,
            args.epochs,
            len(train_loader),
            len(train_loader),
            loss=train_metrics["loss"],
            summary={
                "train_accuracy": train_metrics["accuracy"],
                "val_accuracy": val_metrics["accuracy"],
                "best_score": best_score,
            },
        )

    print()

    if not best_path.is_file():
        raise RuntimeError("No best checkpoint was produced")
    best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_checkpoint["model"])
    test_metrics = evaluate(model, criterion, test_loader, device, args, "test")
    elapsed = time.perf_counter() - start_time
    summary = {
        "best_epoch": best_checkpoint["epoch"],
        "best_val_balanced_accuracy": best_checkpoint["best_score"],
        "test": test_metrics,
        "elapsed_seconds": elapsed,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def add_shared_args(parser):
    parser.add_argument("--data_dir", default="./data/amorphous_splits")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--num_class", default=2, type=int)
    parser.add_argument("--num_input_channels", default=1280, type=int)
    parser.add_argument("--out_channels", default=256, type=int)
    parser.add_argument("--feat_map_size", default=8, type=int)
    parser.add_argument("--position_embedding", default="sine", choices=("sine", "learned"))
    parser.add_argument("--position_embedding_scale", default=2 * np.pi, type=float)
    parser.add_argument("--num_feature_levels", default=1, type=int)
    parser.add_argument("--enc_layers", default=2, type=int)
    parser.add_argument("--dec_layers", default=2, type=int)
    parser.add_argument("--dim_feedforward", default=1024, type=int)
    parser.add_argument("--hidden_dim", default=256, type=int)
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--nheads", default=8, type=int)
    parser.add_argument("--num_queries", default=2, type=int)
    parser.add_argument("--dec_n_points", default=4, type=int)
    parser.add_argument("--enc_n_points", default=4, type=int)
    parser.add_argument("--two_stage", action="store_true")
    parser.add_argument("--drop_decoder", action="store_true")
    parser.add_argument("--focal_alpha", default=0.25, type=float)
    parser.add_argument("--cache_mode", action="store_true")
    return parser


def get_train_parser():
    parser = argparse.ArgumentParser("DT-MIL amorphous training")
    add_shared_args(parser)
    parser.add_argument("--lr", default=2e-4, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--lr_drop", default=40, type=int)
    parser.add_argument("--clip_max_norm", default=0.1, type=float)
    parser.add_argument("--output_dir", default="./results/amorphous_train")
    parser.add_argument("--resume", default="")
    parser.add_argument("--print_freq", default=10, type=int)
    return parser


if __name__ == "__main__":
    main(get_train_parser().parse_args())
