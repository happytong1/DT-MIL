# [tongtong] 23:12 小幅度修改：将图表总标题调整为 DT-MIL Training curves。
# [tongtong] 22:51 新增：读取逐轮训练指标并绘制 DT-MIL 训练过程曲线。
"""Visualize loss, accuracy and class recall from train.py history.json."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_history(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到训练历史文件：{path}\n"
            "旧版本 train.py 没有保存逐轮指标，因此已完成的旧训练无法还原曲线。"
            "请使用修改后的 train.py 重新训练。"
        )
    history = json.loads(path.read_text(encoding="utf-8"))
    if not history:
        raise ValueError(f"训练历史为空：{path}")
    return history


def plot_training(history, output_path):
    epochs = [item["epoch"] for item in history]
    train = [item["train"] for item in history]
    val = [item["val"] for item in history]
    best_index = max(range(len(val)), key=lambda index: val[index]["balanced_accuracy"])
    best_epoch = epochs[best_index]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].plot(epochs, [item["loss"] for item in train], label="Train")
    axes[0, 0].plot(epochs, [item["loss"] for item in val], label="Validation")
    axes[0, 0].set_title("Loss")
    axes[0, 0].set_ylabel("Cross-entropy loss")

    axes[0, 1].plot(epochs, [item["accuracy"] for item in train], label="Train")
    axes[0, 1].plot(epochs, [item["accuracy"] for item in val], label="Validation")
    axes[0, 1].set_title("Accuracy")
    axes[0, 1].set_ylabel("Accuracy")

    axes[1, 0].plot(
        epochs, [item["balanced_accuracy"] for item in train], label="Train"
    )
    axes[1, 0].plot(
        epochs, [item["balanced_accuracy"] for item in val], label="Validation"
    )
    axes[1, 0].set_title("Balanced accuracy")
    axes[1, 0].set_ylabel("Balanced accuracy")

    axes[1, 1].plot(
        epochs,
        [item["recall_unstable"] for item in val],
        label="Unstable recall",
    )
    axes[1, 1].plot(
        epochs,
        [item["recall_stable"] for item in val],
        label="Stable recall",
    )
    axes[1, 1].set_title("Validation recall by class")
    axes[1, 1].set_ylabel("Recall")

    for axis in axes.flat:
        axis.axvline(best_epoch, color="gray", linestyle="--", alpha=0.6)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend()

    fig.suptitle("DT-MIL Training curves", fontsize=14)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser("Visualize DT-MIL training history")
    parser.add_argument("--result_dir", default="./results/amorphous_train")
    parser.add_argument("--output", default="training_curves.png")
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = result_dir / output_path

    history = load_history(result_dir / "history.json")
    plot_training(history, output_path)
    print(f"训练曲线已保存：{output_path.resolve()}")


if __name__ == "__main__":
    main()
