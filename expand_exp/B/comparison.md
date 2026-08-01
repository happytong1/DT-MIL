# Query 数量消融实验

固定 50 epochs、seed=42 和相同数据划分，仅改变 `num_queries`。

| Queries | Best epoch | Val balanced acc | Test acc | Test balanced acc | Unstable recall | Stable recall | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 1.0000 | 0.9905 | 0.9865 | 1.0000 | 0.9730 | 124.9 |
| 2 | 5 | 1.0000 | 0.9810 | 0.9730 | 1.0000 | 0.9459 | 103.4 |
| 3 | 6 | 1.0000 | 0.9810 | 0.9730 | 1.0000 | 0.9459 | 100.7 |

按测试集 balanced accuracy 排名，本次最佳设置为 `num_queries=1`。

> 本实验每个设置只运行一个随机种子，结果用于初步比较，不代表统计显著性。
