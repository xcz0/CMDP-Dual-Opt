# 实验复现指南

[实验报告](results.md)记录研究问题、结果和图表。本页按生成这些证据的命令组织。各实验可独立运行，重绘需要先生成相应产物。仅验证代码时可直接运行[合成数据测试](../tests/README.md)。

## 环境与数据

在仓库根目录使用 Python 3.12+ 和 uv。下文命令共用同一个 shell，限制 OpenBLAS 为单线程以方便比较计时。无图形界面时可设置 `MPLBACKEND=Agg`。

```bash
uv sync
export OPENBLAS_NUM_THREADS=1
uv run python -m experiments --help
```

从 [ICU-Sepsis 官方发布页](https://github.com/icu-sepsis/icu-sepsis#model-parameters)下载 `icu-sepsis-csv-tables.tar.gz`，解压后检查以下路径。只有 `sensitivity` 额外需要聚类中心表。

```text
data/
├── metadata.json
├── transitionFunction.csv
├── initialStateDistribution.csv
├── rewardFunction.csv
├── expertPolicy.csv
└── extras/
    ├── admissibleActions.txt
    ├── sofaScores.csv
    └── stateClusterCenters.csv
```

先做一次参考求解。默认设置下，检查 `results/exp_reference.json` 中的 `lp.status` 和 `exp.status` 是否为 `optimal`，再将两者的模型存活率与[参考策略表](results.md#四轨迹-kl-三预算-exp精确基准slater-见证与对偶证书)对照。

```bash
uv run python -m experiments reference --kl-budget 1
```

## 命令与输出

- 数据与预算分析　[audit](#audit) · [pareto](#pareto) · [sensitivity](#sensitivity)
- 参考解与前沿　[reference](#reference) · [frontier](#frontier)
- 求解器与机制对照　[clinical](#clinical) · [trajectory](#trajectory) · [stability](#stability) · [exp-race](#exp-race)
- 其他操作　[快速验证与重绘](#快速验证与重绘) · [Python 调用](#python-调用) · [跨版本复核](#跨版本复核)

`--data-dir`、`--gamma`、`--tau-hard`、`--tau-sofa`、`--w-vp`、`--w-iv` 放在子命令前，`--out-dir` 和实验选项放在子命令后。用 `uv run python -m experiments <子命令> --help` 查看选项。完整网格、步长和精度见[参数表](assumptions_and_defaults.md)，返回值和证书字段见[产物格式](architecture.md#实验产物)。

以下各节的文件名均相对于标明的默认输出目录。Git 忽略 `data/` 和 `results/`。重复运行会写入同名文件，比较不同配置时请分别指定输出目录。

### audit

检查动作筛选与吸收性，对比原始医生、安全医生和基准策略，并探查双预算可行性。在 `results/` 查看 `audit.json`、`baselines.csv`、`budget_probe.csv`。

```bash
uv run python -m experiments audit
```

### clinical

依次运行双预算 LP 基准、独立的 ADMM 罚参数扫描、九组等评估次数对照。后两种模式互斥。

```bash
uv run python -m experiments clinical
uv run python -m experiments clinical --admm-penalty-scan
uv run python -m experiments clinical --evaluation-budget 5001 --repeats 1
```

| 模式 | 默认目录 | 主要产物 |
|---|---|---|
| 常规基准 | `results/` | `benchmark.json`、`trace.csv`、`structure.csv`、`policies.npz`，以及收敛、预算偏差、乘子相图和对偶间隙四张图 |
| 罚参数扫描 | `results/` | `admm_penalty_probe.csv`、`admm_penalty_config.json` |
| 等评估次数 | `results/equal_evaluations/` | `benchmark.json`、`trace.csv`、`summary.csv`、`dual_phase.png` |

常规基准和等评估模式都会生成 `dual_phase.png`。[报告中的相图](results.md#3-等评估次数的末次策略与对偶相图)来自等评估模式，该模式会在指定的输出目录下追加 `equal_evaluations/`。初始化计一次评估，`--evaluation-budget` 减一和 `--log-every` 均须为 2 与 `--inner-steps` 的正公倍数。

### pareto

在双预算网格上求解 LP 并检查单调性。默认写入 `results/` 下的 `pareto.csv`、`pareto_baselines.csv`、`pareto_config.json` 和 `pareto.png`。需要串行运行时改用 `--jobs 1`。

```bash
uv run python -m experiments pareto --jobs 4
```

### sensitivity

生成临界状态画像，扫描安全阈值与剂量权重。在 `results/` 查看 `state_profiles.csv`、`sensitivity.csv` 和 `sensitivity_config.json`。

```bash
uv run python -m experiments sensitivity
```

### reference

使用[环境与数据](#环境与数据)中的单点命令。默认目录为 `results/`。`exp_reference.json` 给出策略重评、Slater 见证、KKT 和 Bellman 证书，`exp_reference.npz` 保存可用的策略与证书数组。要单独检查 LP 的显式对偶，请查看 [clinical](#clinical) 的 `benchmark.json` 或使用下文 Python 示例。

### trajectory

比较 LP 与 EXP 的末次迭代、尾窗偏差及价格。在 `results/trajectory_benchmark/` 查看 `benchmark.json`、`trace.csv`、`tail.csv`、`policies.npz`，以及预算偏差、对偶间隙和乘子三张图。

```bash
uv run python -m experiments trajectory
```

### frontier

计算最小可行与饱和 KL 半径，扫描前沿并对两个状态进行局部限幅。第一条命令复现报告，第二条展示如何指定数据目录、输出目录、初始半径和状态动作对。

```bash
uv run python -m experiments frontier
uv run python -m experiments --data-dir ./data frontier --out-dir results/frontier-custom \
  --radii 0.05 --radii 1 --radii 4 --target-a 187 20 --target-b 648 1
```

默认目录为 `results/kl_frontier/`。查看 `frontier.csv`、`state_profiles.csv`、`local_caps.csv`、`frontier.png` 和 `state_actions.png`。边界证书见 `summary.json` 与 `kl_radii.npz`。若有限 KL 策略无法达到 LP 最优收益，摘要标记 `no_finite_saturation`。边界证书或扫描点未通过验收时，命令报错停止。

### stability

在共同支撑上比较末次迭代机制和局部谱。默认目录 `results/stability/` 包含 `config.json`、`trace.csv`、`mechanisms.csv`、`tail.csv`、`spectrum.csv` 和 `spectrum.png`。

```bash
uv run python -m experiments stability --jobs 4
```

### exp-race

在多个半径上按统一精度比较五种 EXP 求解器。默认目录 `results/exp_race/` 包含 `benchmark.json`、`summary.csv`、各半径的 `radius_*/trace.csv` 和 `exp_race.png`。自定义半径时每个正数各用一次 `--radii`。

```bash
uv run python -m experiments exp-race
```

## 快速验证与重绘

短跑可检查求解、归档和重绘流程。迭代上限较低，不能用来判断长跑收敛性。

```bash
export OPENBLAS_NUM_THREADS=1
uv run python -m experiments clinical --iterations 50 --admm-iterations 100 --log-every 10 --admm-log-every 10 --repeats 1 --out-dir results/smoke
uv run python -m experiments clinical --out-dir results/smoke --plot-only
uv run python -m experiments trajectory --iterations 50 --admm-iterations 100 --log-every 10 --out-dir results/trajectory_benchmark-smoke
uv run python -m experiments stability --iterations 20 --log-every 10 --out-dir results/stability-smoke
```

以下命令从各自的默认输出目录重绘。自定义目录时沿用原命令的 `--out-dir`，等评估模式也保留 `--evaluation-budget`。重绘只读当前格式的本地产物，无需官方表。若字段不匹配，请在独立目录重新运行相应实验。

```bash
uv run python -m experiments clinical --plot-only
uv run python -m experiments clinical --evaluation-budget 5001 --plot-only
uv run python -m experiments pareto --plot-only
uv run python -m experiments trajectory --plot-only
uv run python -m experiments frontier --plot-only
uv run python -m experiments exp-race --plot-only
uv run python -m experiments stability --plot-only
```

图像以 300 dpi 的 PNG 写回实验输出目录。重绘按迭代顺序分别展示各算法和策略变体的检查点，不再对轨迹求平均或估计误差带。[报告图表](figures/)是随仓库保存的实验快照，重绘不会更新这些文件。

## Python 调用

在 `uv run python` 中执行以下示例。策略与边占有测度通过同一变体获取，先检查求解状态再使用策略。

```python
from icu_sepsis_cmdp import evaluate, expert_budgets, load_model
from icu_sepsis_cmdp.solvers import exp as exp_solvers, lp as lp_solvers

model = load_model("data").model
budgets = expert_budgets(model, factor=0.9)

# 双临床预算精确 LP
lp = lp_solvers.solve_exact(model, budgets, verify_dual=True)
assert lp.status == "optimal", lp.diagnostics
lp_eval = evaluate(model, lp.last_solution.policy)
print("LP survival:", lp_eval.reward_return, "prices:", lp.budget_multipliers)

# 三预算轨迹 KL（1 nat）精确 EXP
exp = exp_solvers.solve_exact(model, budgets, kl_budget=1.0)
assert exp.status == "optimal", exp.diagnostics
exp_eval = evaluate(model, exp.last_solution.policy)
print("EXP survival:", exp_eval.reward_return, "prices:", exp.budget_multipliers)
```

`last_solution` 直接读取 `solutions["last"]`，缺少候选解时会触发 `KeyError`。检查 `status` 和 `diagnostics` 后再读取相应变体。全程平均和尾平均分别保存在 `solutions["avg"]`、`solutions["tail"]`。底层求解或 Bellman 迭代抛出异常时，按原始回溯排查，再重新运行。

传给 `checkpoints` 的步号应是 0 到 `max_iter` 之间的整数，末步自动保存。热启动使用同一模型上次返回的 `greedy_edges` 或完整状态向量 `TrajectoryDual.value`。传给 `trajectory_kl_dual` 的 `value` 必须按完整状态索引排列。直接使用分析、轨迹和投影函数时，请按类型标注传入 NumPy 数组。

默认加载会验证安全动作图的吸收性。需要原始医生基线和动作映射报告时，使用 `load_model("data", with_audit=True)`，分别从返回值的 `raw_metrics` 和 `audit` 读取。

迭代求解器也从 `lp_solvers` 和 `exp_solvers` 调用。两者均提供 `solve_npg_pd` 和 `solve_admm`，EXP 需额外传入 `kl_budget`。读取平均策略、检查点与锥证书时参见[求解结果与检查点](architecture.md#求解结果与检查点)。

### Python 接口迁移

旧版脚本需要同步修改 `Model` 的构造参数、属性访问和 `dataclasses.replace` 的关键字参数。命令行选项保持原名。各数组的维度和单位见[字段对照表](assumptions_and_defaults.md#二数据编码与符号映射)。

| 旧字段 | 新字段 |
|---|---|
| `n` | `n_states`，另可通过 `n_edges` 读取安全边数 |
| `states`、`actions` | `edge_states`、`edge_actions` |
| `B`、`r`、`C` | `flow`、`reward`、`costs` |
| `d0`、`gamma`、`expert` | `initial_distribution`、`discount_factor`、`reference_policy` |

共同支撑模型改用 `from icu_sepsis_cmdp.core import support_model`。`FiniteKLSupport` 中的 `state_indices`、`transition`、`d0`、`prior` 也分别改为 `edge_states`、`edge_transition`、`initial_distribution`、`reference_policy`。EXP 锥变量、证书工具和面识别常量分别从 `solvers.exp.common`、`solvers.exp.certificates` 和 `solvers.exp.faces` 导入。

LP 固定价格求值改为读取具名字段。以下示例沿用上面的模型、预算和 LP 参考解。

```python
from icu_sepsis_cmdp.core import fixed_price_dual

dual = fixed_price_dual(model, budgets, lp.budget_multipliers)
print(dual.objective, dual.bellman_residual)
warm = fixed_price_dual(model, budgets, lp.budget_multipliers, edges=dual.greedy_edges)
```

### 实验表格迁移

`clinical_baselines`、`mixing_state_profiles` 和 `state_action_profiles` 直接返回 DataFrame。`chord_knee` 和 `check_kl_frontier` 接收按半径排序的 DataFrame。`experiments.frontier.scan` 一次返回前沿表、状态画像表、局部限幅表、摘要和半径证书数组。初始半径和预算比例见 `summary.json` 的 `config.radii` 和 `config.budget_factor`。

轨迹对照的终点与尾窗不再重复写入 JSON，可用下列代码从本次运行的表格提取。解析零半径或不可行的 EXP 没有迭代行，状态见 `benchmark.json`。

```python
import pandas as pd
from icu_sepsis_cmdp.analysis.traces import window_summary

trace = pd.read_csv("results/trajectory_benchmark/trace.csv")
endpoints = trace.groupby(["problem", "method", "variant"]).tail(1)
tail = window_summary(trace)  # 与 tail.csv 一致
```

## 跨版本复核

1. 使用相同的官方表、依赖环境、线程数、模型和求解参数，记录数据校验和与软件版本。各版本在自己的仓库根目录运行，按版本和实验分开设置 `--out-dir`。
2. 用 `reference` 核对 LP 和 EXP 的策略重评收益、代价、KL、可行性及证书，用 `frontier` 核对边界半径和前沿。按原单位报告差异，并注明所用[容差](assumptions_and_defaults.md#四数值容差与计时口径)。
3. 对 `clinical` 与 `trajectory` 的轨迹按 `(problem, method, variant, iteration)` 对齐，核对更新与评估次数、价格、间隙及残差。策略数组按状态动作索引对齐。
4. 数值比较排除 `init_s`、`core_s`、`diagnostic_s` 和 `elapsed_s`。单独报告计时环境、统计方式与重复次数。
