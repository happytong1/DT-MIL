"""Run a controlled num_queries ablation for DT-MIL."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
RUNS_DIR = EXPERIMENT_DIR / "results"
QUERY_COUNTS = (1, 2, 3)
EPOCHS = 50
SEED = 42


def train(query_count: int) -> dict:
    output_dir = RUNS_DIR / f"query_{query_count}"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    log_path = output_dir / "train.log"

    if not summary_path.is_file():
        command = [
            sys.executable,
            "train.py",
            "--num_queries",
            str(query_count),
            "--epochs",
            str(EPOCHS),
            "--seed",
            str(SEED),
            "--output_dir",
            str(output_dir),
        ]
        print(f"Starting query={query_count}: {' '.join(command)}", flush=True)
        with log_path.open("w", encoding="utf-8") as log_file:
            subprocess.run(
                command,
                cwd=ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=True,
            )
    else:
        print(f"Reusing completed query={query_count} run", flush=True)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    args = json.loads((output_dir / "args.json").read_text(encoding="utf-8"))
    test = summary["test"]
    result = {
        "num_queries": query_count,
        "epochs": args["epochs"],
        "seed": args["seed"],
        "best_epoch": summary["best_epoch"] + 1,
        "best_val_balanced_accuracy": summary["best_val_balanced_accuracy"],
        "test_loss": test["loss"],
        "test_accuracy": test["accuracy"],
        "test_balanced_accuracy": test["balanced_accuracy"],
        "test_recall_unstable": test["recall_unstable"],
        "test_recall_stable": test["recall_stable"],
        "elapsed_seconds": summary["elapsed_seconds"],
    }
    print(
        f"Finished query={query_count}: "
        f"test_acc={result['test_accuracy']:.4f}, "
        f"test_bal_acc={result['test_balanced_accuracy']:.4f}",
        flush=True,
    )
    return result


def write_reports(results: list[dict]) -> None:
    ranked = sorted(
        results,
        key=lambda item: (
            item["test_balanced_accuracy"],
            item["test_accuracy"],
            -item["test_loss"],
        ),
        reverse=True,
    )
    report = {
        "experiment": "num_queries ablation",
        "controlled_variables": {
            "epochs": EPOCHS,
            "seed": SEED,
            "data_split": "data/amorphous_splits",
        },
        "ranking_metric": "test_balanced_accuracy",
        "best_num_queries": ranked[0]["num_queries"],
        "results": results,
    }
    (EXPERIMENT_DIR / "comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fieldnames = list(results[0])
    with (EXPERIMENT_DIR / "comparison.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    rows = [
        "# Query 数量消融实验",
        "",
        f"固定 50 epochs、seed={SEED} 和相同数据划分，仅改变 `num_queries`。",
        "",
        "| Queries | Best epoch | Val balanced acc | Test acc | Test balanced acc | Unstable recall | Stable recall | Time (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        rows.append(
            "| {num_queries} | {best_epoch} | {best_val_balanced_accuracy:.4f} | "
            "{test_accuracy:.4f} | {test_balanced_accuracy:.4f} | "
            "{test_recall_unstable:.4f} | {test_recall_stable:.4f} | "
            "{elapsed_seconds:.1f} |".format(**item)
        )
    rows.extend(
        [
            "",
            f"按测试集 balanced accuracy 排名，本次最佳设置为 `num_queries={ranked[0]['num_queries']}`。",
            "",
            "> 本实验每个设置只运行一个随机种子，结果用于初步比较，不代表统计显著性。",
        ]
    )
    (EXPERIMENT_DIR / "comparison.md").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    results = [train(query_count) for query_count in QUERY_COUNTS]
    write_reports(results)
    print(f"Reports written to {EXPERIMENT_DIR}", flush=True)


if __name__ == "__main__":
    main()
