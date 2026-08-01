# B：Query 数量消融实验

该实验比较 `num_queries=1`、`2`、`3` 对非晶构型二分类性能的影响。

控制变量：

- 每组训练 50 epochs；
- 使用相同的 `data/amorphous_splits` 数据划分；
- 使用相同随机种子 `42`；
- 除 `num_queries` 外，其余参数使用 `train.py` 默认值。

运行方式：

```powershell
python expand_exp/B/run_query_ablation.py
```

训练结果保存在 `expand_exp/B/results/query_1`、`query_2`、`query_3`，汇总结果输出为 `comparison.json`、`comparison.csv` 和 `comparison.md`。

## 快速查看

![Query 数量消融实验结果](./query_ablation_table.png)

如需根据最新的 `comparison.json` 重新生成图片，请运行：

```powershell
python expand_exp/B/render_comparison_table.py
```
