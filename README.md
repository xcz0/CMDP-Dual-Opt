# CMDP-Dual-Opt

在 `ICU-Sepsis` 表格型无折扣吸收 MDP 上研究约束马尔可夫决策过程（CMDP）的对偶优化：围绕**双临床风险预算线性规划（LP）**与**轨迹级 KL 三预算指数锥规划（EXP）**两条主线，实现精确基准求解器（LP 使用 SciPy/HiGHS，EXP 使用 CVXPY/Clarabel）、三维 EXP 对偶二阶法、6 个主线全手写迭代求解器（策略空间与占有测度分裂两类视角）、同支撑正则化机制对照与平衡点局部谱分析，以及独立的原始–对偶间隙与 KKT 证书验证。

---

## 文档导航

| 文档 | 定位与主要内容 |
|---|---|
| [当前研究进度总结](docs/status.md) | 项目总体完成度、各模块交付状态与 6 条核心定量结论速览 |
| [最终实验结果汇总](docs/results.md) | 全部最终有效实验表格、数值证书与图表（不含阶段性过程记录） |
| [问题数学建模与对偶理论](docs/theory/math_modeling.md) | LP 与 EXP 双主线原/对偶规划、Slater 条件、KKT、Softmax-Bellman 等价与结构跃迁 |
| [求解算法设计](docs/theory/algorithms.md) | 精确基准、三维价格二阶法、6 个主线手写求解器（PD-PG、NPG-PD、ALM-NPG、ADMM-LP、NPG-PD-EXP、ADMM-EXP 及指数锥投影）与同支撑正则化/局部谱线性化 |
| [假设、口径与默认值规范](docs/assumptions_and_defaults.md) | 建模假设与临床边界、数据编码、公式↔代码字段映射、全仓库默认超参与数值容差 |
| [代码架构与数据流说明](docs/architecture.md) | 仓库目录分层、模块依赖图、核心数据结构、输出文件 Schema 与测试覆盖 |
| [未来可能拓展方向](docs/future_work/README.md) | 按理论建模、求解算法、离线评估与工程化分专题维护的拓展计划目录 |
| [测试体系说明](tests/README.md) | 合成数据集成测试、解析回归与数学性质验证 |

---

## 开发环境与测试

在仓库根目录用 uv 创建 Python 3.12+ 环境。`pyproject.toml` 声明数值与求解依赖 NumPy、SciPy、CVXPY、Clarabel，实验依赖 Pandas、Matplotlib、Seaborn、Typer 和 Joblib。开发依赖包括 pytest、Hypothesis、Ruff 与 Pyright。自动化测试使用合成表，无需 ICU-Sepsis 数据。

```bash
uv sync
uv run ruff check src experiments tests
uv run ruff format --check src experiments tests
export OPENBLAS_NUM_THREADS=1
uv run python -m pytest -q --ignore=tests/test_experiments_cli.py
HYPOTHESIS_PROFILE=ci uv run python -m pytest -q
uv run pyright
```

---

## 实验复现

从 [ICU-Sepsis 官方发布页](https://github.com/icu-sepsis/icu-sepsis#model-parameters) 下载 `icu-sepsis-csv-tables.tar.gz`，解压至 Git 忽略的 `data/` 目录并保留 `data/extras/`。默认所有实验结果写入 `results/`（可用 `--out-dir` 指定新目录，各命令支持 `--help` 查看完整参数；报告图表快照保存在 `docs/figures/`）。

数据目录下需有 `metadata.json`、`transitionFunction.csv`、`initialStateDistribution.csv`、`rewardFunction.csv`、`expertPolicy.csv`，以及 `extras/` 中的 `admissibleActions.txt` 和 `sofaScores.csv`。`sensitivity` 还会读取 `extras/stateClusterCenters.csv`。

共用模型参数（`--data-dir`、`--gamma`、`--tau-hard`、`--tau-sofa`、`--w-vp`、`--w-iv`）放在子命令前。`--out-dir` 和实验参数放在子命令后。每个自定义 KL 半径各写一次 `--radii`。

```bash
export OPENBLAS_NUM_THREADS=1

# 1. 模型审计、临床基线与预算探查
uv run python -m experiments audit

# 2. 双临床预算 LP 求解器对照（含双轨计时、对偶间隙与补充 ADMM 罚参数扫描）
uv run python -m experiments clinical
uv run python -m experiments clinical --admm-penalty-scan

# 9 组策略空间方法各做 5,001 次精确评估，结果写入 results/equal_evaluations/
uv run python -m experiments clinical --evaluation-budget 5001 --repeats 1

# 3. 临界状态临床画像、安全阈值与剂量权重敏感性
uv run python -m experiments sensitivity

# 4. 49 点双临床预算 Pareto 曲面扫描（--jobs 1 可串行）
uv run python -m experiments pareto --jobs 4

# 5. 轨迹 KL 三预算（默认 1 nat）精确 EXP 基准、Slater 见证与 KKT/Bellman 证书
uv run python -m experiments reference --kl-budget 1

# 6. LP vs EXP 手写求解器（NPG-PD / ADMM）末次迭代稳定性对照
uv run python -m experiments trajectory

# 7. 轨迹 KL 18 半径前沿与临界状态（187 / 648）局部限幅定价
uv run python -m experiments frontier

# 8. 末次迭代机制隔离、尾窗统计与局部谱半径（--jobs 指定并行配置数）
uv run python -m experiments stability --jobs 4

# 9. 六个 KL 半径上的五种 EXP 求解器，统一精度与双轨计时
uv run python -m experiments exp-race

# 指定数据目录、实验输出目录、初始 KL 半径和两组状态动作
uv run python -m experiments --data-dir ./data frontier --out-dir results/frontier-custom \
  --radii 0.05 --radii 1 --radii 4 --target-a 187 20 --target-b 648 1
```

`frontier` 在临床 LP 最优面上求最小饱和 KL 半径，并用该策略生成饱和段。边界证书见输出目录下的 `summary.json` 和 `kl_radii.npz`。若有限 KL 策略无法达到 LP 最优收益，摘要标记 `no_finite_saturation`。若边界证书或扫描点未通过验收，命令会报错并停止。

### 快速复核与重绘

[重构复核](docs/architecture.md#五重构复核)记录了两版的固定配置、数值差异与源码规模。以下短跑可以快速检查实验流程。重绘只读取对应目录中本版本生成的表格与摘要。使用自定义目录时，重绘也要传入相同的 `--out-dir`。

```bash
# 临床 / 轨迹 / 稳定性机制基准快速全流程验证
export OPENBLAS_NUM_THREADS=1
uv run python -m experiments clinical --iterations 50 --admm-iterations 100 --log-every 10 --admm-log-every 10 --repeats 1 --out-dir results/smoke
uv run python -m experiments clinical --out-dir results/smoke --plot-only
uv run python -m experiments trajectory --iterations 50 --admm-iterations 100 --log-every 10 --out-dir results/trajectory_benchmark-smoke
uv run python -m experiments stability --iterations 20 --log-every 10 --out-dir results/stability-smoke

# 从前文完整实验的默认输出目录重绘
uv run python -m experiments clinical --plot-only
uv run python -m experiments clinical --evaluation-budget 5001 --plot-only
uv run python -m experiments pareto --plot-only
uv run python -m experiments trajectory --plot-only
uv run python -m experiments frontier --plot-only
uv run python -m experiments exp-race --plot-only
uv run python -m experiments stability --plot-only
```

---

## Python 快速调用示例

```python
from icu_sepsis_cmdp import evaluate, expert_budgets, load_model
from icu_sepsis_cmdp.solvers import exp as exp_solvers, lp as lp_solvers

model = load_model("data").model
budgets = expert_budgets(model, factor=0.9)

# 双临床预算精确 LP
lp = lp_solvers.solve_exact(model, budgets, verify_dual=True)
assert lp.status == "optimal", lp.diagnostics
lp_eval = evaluate(model, lp.solutions["last"].policy)
print("LP survival:", lp_eval.reward_return, "prices:", lp.budget_multipliers)

# 三预算轨迹 KL（1 nat）精确 EXP
exp = exp_solvers.solve_exact(model, budgets, kl_budget=1.0)
assert exp.status == "optimal", exp.diagnostics
exp_eval = evaluate(model, exp.solutions["last"].policy)
print("EXP survival:", exp_eval.reward_return, "prices:", exp.budget_multipliers)
```

默认加载会验证安全动作图的吸收性。需要原始医生基线和动作映射报告时，使用 `load_model("data", with_audit=True)`，分别从返回值的 `raw_metrics` 和 `audit` 读取。

LP 和 EXP 均返回 `SolverResult`。`solutions` 按变体保存策略与边占有测度，`certificate_arrays` 保存可归档的锥证书数组。迭代求解器的 `trace` 记录各检查点的乘子和原单位指标。

手写算法也从这两个包调用。`lp_solvers` 提供 `solve_pd_pg`、`solve_npg_pd`、`solve_alm_npg` 和 `solve_admm`。EXP 可调用 `exp_solvers.solve_npg_pd` 和 `exp_solvers.solve_admm`，额外传入 `kl_budget`。两种 NPG-PD 的 `avg` 和 `tail` 都从平均占有测度恢复策略。ADMM 的 `converged` 只表示双残差达标，预算可行性需另看重评结果。

符号定义、返回字段与产出文件格式详见[假设、口径与默认值规范](docs/assumptions_and_defaults.md)和[代码架构与数据流说明](docs/architecture.md)。
