# 随机紧急订单下的单机调度实验

这是 MGTS8022 课程报告的实验复现代码。普通任务在时刻 0 就绪，机器一次加工一项任务且不可抢占。每个实例至多有一张紧急订单到达，调度器在决策时使用当时已观测的到达信息。

## 运行实验

使用 Python 3.10 或以上版本。脚本只依赖 Python 标准库，可以离线运行。在包含本 README 的目录执行以下命令。

```sh
python3 run_experiments.py
```

脚本先核对解析算例，再运行配对实验，最后将结果与核验日志写入 `results/`。重新运行会覆盖该目录下同名的输出文件。

## 实验设计

- **WSPT** 在已就绪任务中优先加工权重与加工时间之比最大的任务。
- **ND-OPT** 在每个决策点从加工动作中求精确最优策略。
- **Rollout** 用后续 WSPT 成本评估当前动作，并在每个决策点重新选择。
- **DP-OPT** 用完整 Bellman 递推同时比较加工和主动等待动作。

脚本使用随机种子 `8022`，在 2、4、6、8 个普通任务的四种规模下各生成 20 组基础任务。每组搭配 3 种条件到达分布、2 种紧急订单权重和 3 种发生概率，共 1,440 个配对实例。四种策略使用同一批实例。求解与核验使用整数概率质量和有理数，并逐情景回放各策略，根据完工时刻重新计分。成本相同时优先加工，再按 WSPT 优先级和订单编号依次决胜。

## 代码与输出

| 文件 | 用途 |
| --- | --- |
| [scheduling.py](scheduling.py) | 实现四种策略、逐情景回放，以及固定到达时点的独立子集枚举。 |
| [run_experiments.py](run_experiments.py) | 执行解析核验、两任务概率扫描与配对实验，并写出结果。 |
| [results/instances.csv](results/instances.csv) | 逐实例的任务参数、到达分布和各策略指标。 |
| [results/summary.csv](results/summary.csv) | 全样本汇总，以及按任务规模、到达分布和紧急权重与发生概率组合分组的汇总。比例先逐实例计算，再在组内等权平均。 |
| [results/switch.csv](results/switch.csv) | 双任务算例的策略成本曲线和切换点数据。 |
| [results/risk.csv](results/risk.csv) | 按紧急订单权重与发生概率汇总的主动等待收益绘图数据。 |
| [results/validation.txt](results/validation.txt) | 各类核验通过的实例数，包括固定到达时点的子集枚举交叉核验。 |

在 `instances.csv` 中，各策略的 `cost` 是期望加权流动时间成本，`ordinary_C` 是普通任务的平均完工时刻，`urgent_wait` 是紧急订单实际到达时的平均开工等待，`idle` 是期望主动空闲时间。`seq_pct` 和 `idle_pct` 分别对应排序收益（WSPT 减 ND-OPT）与等待收益（ND-OPT 减 DP-OPT），两者都除以 WSPT 成本。`rollout_gap_pct` 是 Rollout 与 DP-OPT 的成本差除以 DP-OPT 成本。

若在原课程项目中编译报告，可在上一级目录运行 `latexmk -xelatex "main (5).tex"`。在 Overleaf 上选用 XeLaTeX，并保留 `Reference.bib` 与 `experiments/results/` 的相对路径。
