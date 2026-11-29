# CMDP-Dual-Opt

在 ICU-Sepsis 表格模型中，限制逐状态可选动作、严重器官衰竭滞留时长和高剂量药物暴露，比较精确 LP、PD-PG、NPG-PD、ALM-NPG 与占有测度 ADMM。两项预算取安全医生策略期望代价的 90% 时，精确 LP 得到的模型存活率为 **86.9010%**。数学定义见[项目方案](docs/plan.md)，实测结果与适用范围见[中文实验报告](docs/report.md)。

## 开发校验

在仓库根目录运行以下命令。Pyright 使用 Node.js，类型检查覆盖 `src/`。测试使用合成数据，无需下载 ICU-Sepsis 数据。

```bash
uv sync
uv run ruff check src experiments tests
OPENBLAS_NUM_THREADS=1 uv run python -m pytest
uv run pyright
```

## 复现

需要 Python 3.12 或更高版本。在仓库根目录安装项目，将官方发布包 `icu-sepsis-csv-tables.tar.gz` 的数据表解压到 `data/`，保留 `extras/` 子目录。数据已在本地就绪时可直接运行实验。[ICU-Sepsis 数据表与下载入口](https://github.com/icu-sepsis/icu-sepsis#model-parameters)

```bash
uv sync
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
python -m experiments.data_audit
python -m experiments.benchmark
python -m experiments.sensitivity
python -m experiments.benchmark --admm-penalty-scan
python -m experiments.pareto_scan --jobs 4
```

命令默认将结果写入 Git 忽略的 `results/`。下表链接指向本地运行生成的文件，报告中的图表快照保存在 `docs/figures/`。用 `--out-dir` 指定新的运行目录即可保留已有结果。`--jobs 1` 可串行执行完整扫描。四个入口的 `--help` 列出数据目录和模型参数，基准入口还允许指定预算比例、迭代上限和记录间隔。仅重绘已保存的图表可运行以下命令。

```bash
python -m experiments.benchmark --plot-only
python -m experiments.pareto_scan --plot-only
```

| 实验 | 主要输出 |
|---|---|
| 数据审计 | [模型审计](results/audit.json)、[策略基线](results/baselines.csv)、[预算探查](results/budget_probe.csv) |
| 求解器对照 | [参数与 LP 验证](results/benchmark.json)、[逐步记录](results/trace.csv)、[策略结构与终点指标](results/structure.csv)、[策略概率](results/policies.npz)、[ADMM 罚参数对照](results/admm_penalty_probe.csv) |
| Pareto 扫描 | [49 个预算点](results/pareto.csv)、[扫描参数](results/pareto_config.json)、[曲面和等高线](results/pareto.png) |
| 参数敏感性与状态画像 | [阈值与剂量权重扫描](results/sensitivity.csv)、[随机化状态与动作价值](results/state_profiles.csv)、[特征列来源](results/sensitivity_config.json) |

基准默认串行重复每种方法三次。PD-PG 最多更新 600 步，NPG-PD 与 ALM-NPG 各更新 5,000 次策略。ALM 默认每轮 5 步。可用 `--iterations 50 --admm-iterations 100 --repeats 1 --out-dir results/smoke` 快速检查全流程。ALM 的更新上限向上取整到完整内层批次，CSV 同时记录外层轮数和实际更新次数。

`trace.csv` 的 `dual_value` 是在原单位非负乘子下用策略迭代得到的上界。`duality_gap` 保留上界减策略收益的符号，`feasible` 表示两项预算偏差均不超过 1e−8。`core_s` 记录核心更新，`init_s` 记录初始化，`diagnostic_s` 包括检查点重评、固定乘子求解和记录。每个时间字段取三次运行的中位数。`benchmark.json` 保存每次运行耗时、单次模型加载及其中的矩阵构造耗时，LP 单列原始求解与独立对偶验证。历史 CSV 仍可用 `--plot-only` 重绘原有图组。

## 在 Python 中使用

```python
from icu_sepsis_cmdp.env_loader import load_model
from icu_sepsis_cmdp.mdp_ops import evaluate
from icu_sepsis_cmdp.solvers import lp_exact

model = load_model("data")
budgets = 0.9 * evaluate(model, model.expert).cost_returns
result = lp_exact.solve(model, budgets, verify_dual=True)
if result.status == "optimal":
    print(evaluate(model, result.policy).returns, result.budget_multipliers)
```

策略、动作价值与占有测度均按安全边索引，条目 `i` 对应 `(model.states[i], model.actions[i])`。策略文件包含这两列索引和每种方法的最终策略。若存在可行 NPG 检查点，键 `best_feasible_npg` 保存其中收益最高的策略，来源、步数和证书见 `benchmark.json` 的同名字段。`evaluate(...).returns` 依次给出收益、SOFA 高风险步数和加权高剂量步数。默认 `gamma=1`，此时收益等于到达存活终态的概率；改变折扣后输出为贴现收益。

数据加载和精确策略评估位于 `src/icu_sepsis_cmdp/`，各算法位于其 `solvers/` 子目录。指数锥模块保留作后续扩展。
