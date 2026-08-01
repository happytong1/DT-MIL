"""Render the query ablation comparison as a compact PNG table."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch


EXPERIMENT_DIR = Path(__file__).resolve().parent
REPORT_PATH = EXPERIMENT_DIR / "comparison.json"
OUTPUT_PATH = EXPERIMENT_DIR / "query_ablation_table.png"


def main() -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    results = report["results"]
    best_query = report["best_num_queries"]

    font = FontProperties(family="Microsoft YaHei")
    bold_font = FontProperties(family="Microsoft YaHei", weight="bold")
    columns = [
        "Queries",
        "最佳 epoch",
        "验证集 balanced acc",
        "测试准确率",
        "测试 balanced acc",
        "测试损失",
    ]
    rows = [
        [
            str(item["num_queries"]),
            str(item["best_epoch"]),
            f"{item['best_val_balanced_accuracy']:.2%}",
            f"{item['test_accuracy']:.2%}",
            f"{item['test_balanced_accuracy']:.2%}",
            f"{item['test_loss']:.4f}",
        ]
        for item in results
    ]

    figure, axis = plt.subplots(figsize=(16, 5.4), dpi=160)
    figure.patch.set_facecolor("#111827")
    axis.set_facecolor("#111827")
    axis.axis("off")

    figure.text(
        0.045,
        0.91,
        "Query 数量消融实验",
        color="#f9fafb",
        fontsize=22,
        fontproperties=bold_font,
    )
    figure.text(
        0.045,
        0.835,
        "固定 50 epochs、seed=42 和相同数据划分，仅改变 num_queries",
        color="#9ca3af",
        fontsize=12,
        fontproperties=font,
    )

    table = axis.table(
        cellText=rows,
        colLabels=columns,
        colWidths=[0.09, 0.13, 0.21, 0.16, 0.21, 0.13],
        cellLoc="center",
        bbox=[0.035, 0.20, 0.93, 0.55],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)

    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#374151")
        cell.set_linewidth(0.8)
        if row_index == 0:
            cell.set_facecolor("#1f2937")
            cell.get_text().set_color("#d1d5db")
            cell.get_text().set_fontproperties(bold_font)
        else:
            query_count = results[row_index - 1]["num_queries"]
            is_best = query_count == best_query
            cell.set_facecolor("#12372a" if is_best else "#171f2e")
            cell.get_text().set_color("#f9fafb" if is_best else "#d1d5db")
            cell.get_text().set_fontproperties(bold_font if is_best else font)

    takeaway = FancyBboxPatch(
        (0.045, 0.045),
        0.91,
        0.09,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        transform=figure.transFigure,
        facecolor="#064e3b",
        edgecolor="#10b981",
        linewidth=1.2,
    )
    figure.add_artist(takeaway)
    figure.text(
        0.065,
        0.075,
        f"结论：num_queries={best_query} 本次表现最佳 · 测试准确率 99.05% · balanced accuracy 98.65%",
        color="#d1fae5",
        fontsize=13,
        fontproperties=bold_font,
    )

    figure.savefig(OUTPUT_PATH, facecolor=figure.get_facecolor(), bbox_inches="tight")
    plt.close(figure)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
