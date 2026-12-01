# CMDP-Dual-Opt

在 ICU-Sepsis 表格模型中，限制逐状态可选动作、严重器官衰竭滞留时长和高剂量药物暴露，比较精确 LP、PD-PG、NPG-PD、ALM-NPG 与占有测度 ADMM。两项预算取安全医生策略期望代价的 90% 时，精确 LP 得到的模型存活率为 **86.9010%**。数学定义见[项目方案](docs/plan.md)，实测结果与适用范围见[中文实验报告](docs/report.md)。

## 开发校验

在仓库根目录运行以下命令。Pyright 使用 Node.js，类型检查覆盖 `src/`。测试使用合成数据，无需下载 ICU-Sepsis 数据。

```bash
uv sync
uv run ruff check src experiments tests
uv run ruff format --check src experiments tests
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
python -m experiments.benchmark clinical
python -m experiments.sensitivity
python -m experiments.benchmark clinical --admm-penalty-scan
python -m experiments.pareto_scan --jobs 4
```

命令默认将结果写入 Git 忽略的 `results/`。下表链接指向本地运行生成的文件，报告中的图表快照保存在 `docs/figures/`。用 `--out-dir` 指定新的运行目录即可保留已有结果。`--jobs 1` 可串行执行完整扫描。各实验入口的 `--help` 列出数据目录和模型参数，基准入口还允许指定预算比例、迭代上限和记录间隔。仅重绘已保存的图表可运行以下命令。

```bash
python -m experiments.benchmark clinical --plot-only
python -m experiments.pareto_scan --plot-only
```

| 实验 | 主要输出 |
|---|---|
| 数据审计 | [模型审计](results/audit.json)、[策略基线](results/baselines.csv)、[预算探查](results/budget_probe.csv) |
| 求解器对照 | [参数与 LP 验证](results/benchmark.json)、[逐步记录](results/trace.csv)、[策略结构与终点指标](results/structure.csv)、[策略概率](results/policies.npz)、[ADMM 罚参数对照](results/admm_penalty_probe.csv) |
| 轨迹 KL 三预算基准 | [预算、独立重评与求解精度](results/exp_reference.json)、[EXP 策略与占有测度](results/exp_reference.npz) |
| Pareto 扫描 | [49 个预算点](results/pareto.csv)、[扫描参数](results/pareto_config.json)、[曲面和等高线](results/pareto.png) |
| 参数敏感性与状态画像 | [阈值与剂量权重扫描](results/sensitivity.csv)、[随机化状态与动作价值](results/state_profiles.csv)、[特征列来源](results/sensitivity_config.json) |

基准默认串行重复每种方法三次。PD-PG 最多更新 600 步，NPG-PD 与 ALM-NPG 各更新 5,000 次策略。ALM 默认每轮 5 步。可用 `--iterations 50 --admm-iterations 100 --repeats 1 --out-dir results/smoke` 快速检查全流程。ALM 的更新上限向上取整到完整内层批次，CSV 同时记录外层轮数和实际更新次数。

两种 benchmark 的 `trace.csv` 使用相同的表头，按 `problem`、`method`、`variant` 和 `iteration` 标识检查点。策略版本取 `last`、`avg` 或 `tail`。`iteration` 是外层迭代数，`updates` 是实际更新次数，ALM 每次外层迭代可包含多步更新。未记录或不适用的指标留空。

临床基准的 `dual_value` 是在原单位非负乘子下用策略迭代得到的上界。`duality_gap` 保留上界减策略收益的符号，`feasible` 表示两项预算偏差均不超过 1e−8。`core_s` 记录核心更新，`init_s` 记录初始化，`diagnostic_s` 包括检查点重评、固定乘子求解和记录。每个时间字段取三次运行的中位数。`benchmark.json` 保存每次运行耗时、单次模型加载及其中的矩阵构造耗时，LP 单列原始求解与独立对偶验证。历史 CSV 仍可用 `--plot-only` 重绘原有图组。

## 轨迹 KL 三预算基准

```bash
OPENBLAS_NUM_THREADS=1 uv run python experiments/exp_reference.py --kl-budget 1
```

该入口在同一个无折扣吸收模型上比较安全医生、双临床预算 HiGHS LP 和三预算 Clarabel EXP。默认 `--budget-factor 0.9`，两项临床上限分别为安全医生 SOFA 和剂量累计代价的 90%。`--kl-budget` 以 nat/病程为单位，默认值为 1。Python 入口为 `exp_cone_solver.solve(model, budgets, kl_budget=1.0)`。

令 $\nu(s)=\sum_a\mu(s,a)$，KL 以候选策略的状态访问次数加权。每条可达、医生先验为正的安全边对应一个指数锥 $(-t_{s,a},\mu(s,a),\nu(s)\pi_{\rm safe}(a\mid s))\in K_{\exp}$，且 $\sum_{s,a}t_{s,a}\le d_{\rm KL}$。有限 KL 将零先验边的占有测度固定为零。半径取零时，求解器直接评估安全医生并检查临床预算。

默认数据上的 1 nat 基准覆盖 2,238 条安全边，EXP 的模型存活率为 **82.1631%**，安全医生为 **78.2014%**，双预算 LP 为 **86.9010%**。LP 策略的轨迹 KL 为 12.6788 nat。

`exp_reference.json` 中的 `reward`、`clinical_costs` 和 `trajectory_kl` 来自恢复策略的独立重评。`budget_deviations` 按 SOFA、剂量、KL 排列，正数表示超额。LP 的 KL 超额仅供对照，无穷偏离记为字符串 `"Infinity"`。`budget_multipliers` 沿用相同顺序，零半径解析解的乘子记为 `null`。`solver_gap` 是 Clarabel 的原始与对偶目标绝对差，`duality_gap` 是对偶目标减去重评收益。正半径下，`optimal` 要求 Clarabel 返回 `Solved`，并通过 $10^{-8}$ 的流量、非负性、预算超额及目标间隙检查。`exp_reference.npz` 保存 `status`、`states`、`actions`，仅在通过验收时包含 `policy` 与 `edge_occupancy`。

### 轨迹 KL 对偶证书与策略结构

| 默认实例 | 双临床预算 LP | 三预算 EXP |
|---|---:|---:|
| 模型存活率 | 86.9010% | 82.1631% |
| 轨迹 KL（nat/病程） | 12.6788 | 1.0000 |
| 随机化状态数 | 2 | 476 |
| 各状态超出首个动作的正质量动作总数 | 2 | 1,525 |

两列均以边占有量 $\mu(s,a)>10^{-9}$ 统计支撑。EXP 的 KL 价格为 0.01711851，在该点每放宽一个微小单位的 KL 预算，模型存活概率的局部变化率约为 0.01712/nat。由固定三乘子独立求得的 Bellman 对偶目标减去锥策略的重评收益为 $5.57\times10^{-10}$，两种策略的访问量加权总变差为 $1.12\times10^{-6}$。

上述命令同时导出以下结果。字段中的三个预算分量均按 SOFA、剂量、KL 排列。

- JSON 的 `slater` 记录严格可行见证。医生本身超出两项临床预算；见证策略实测尚余 0.08916 个高 SOFA 步、0.18698 个加权剂量步和 0.67221 nat。辅助求解未能验证严格余量时标为 `unverified`，零半径标为 `no_strict_witness`。
- `exp.kkt` 记录原始与对偶锥可行性、驻点、逐边互补和两套预算互补乘积。`exp.bellman` 给出独立对偶目标、残差、实际使用的价格和策略差异。正 KL 价格下，其 `budget_slack` 是对偶梯度；接近零时可同时查看原始价格和 `kkt.policy_budget_slack`。零半径解析分支的两份证书均为 `null`。
- NPZ 的 `support_edges` 和 `reachable_states` 将紧凑的 `cone_*` 数组映射回模型索引。`cone_dual` 每行按 $(u,v,w)$ 排列。`bellman_value` 与 `bellman_policy` 使用全模型索引，可达支撑以外分别填零和安全医生策略。`slater_occupancy` 使用全边索引，`slater_t` 按 `support_edges` 排列。符号换算、残差公式和逐项实测值见[数学推导](docs/数学推导.md)。

## LP 与 EXP 手写求解器对照

在同一模型上重算 HiGHS 与 Clarabel 基准，再运行 LP 和 EXP 各自的 NPG-PD 与 ADMM。默认两项临床预算为安全医生代价的 90%，轨迹 KL 预算为 1 nat/病程，NPG-PD 运行 5,000 步，ADMM 最多 20,000 步，每 50 步记录一次。

```bash
OPENBLAS_NUM_THREADS=1 uv run python -m experiments.benchmark trajectory
OPENBLAS_NUM_THREADS=1 uv run python -m experiments.benchmark trajectory --iterations 50 --admm-iterations 100 --log-every 10 --out-dir results/trajectory_benchmark-smoke
```

默认目录 `results/trajectory_benchmark/` 包含 [逐步轨迹](results/trajectory_benchmark/trace.csv)、[参数、参考解与各方法终点](results/trajectory_benchmark/benchmark.json)、[重评用策略及边索引](results/trajectory_benchmark/policies.npz) 和三张并列图。CSV 的 `reward_error` 为策略收益减本问题的精确基准收益，`duality_gap` 为固定价格的 Bellman 上界减策略收益。求上界时将 ADMM 的原始预算价格截到非负，乘子图保留原始估计。`feasible` 按各自问题的全部预算检查，允许 $10^{-8}$ 的数值超额。NPG 的 `avg` 与 `tail` 分别从全程和后半程平均占有测度恢复。JSON 的 `final_window` 统计末次策略轨迹最后 10% 的**已记录检查点**，按 SOFA、剂量、KL 顺序列出最大超额和峰峰值。

Python 接口为 `npg_pd_exp.solve(model, budgets, kl_budget=1.0)` 和 `admm_exp.solve(model, budgets, kl_budget=1.0)`。两者均返回 `SolverResult`。正半径时，`budget_multipliers` 的第三项是每 nat 的 KL 价格。零半径时直接核验安全医生，乘子为 `None`。实验按各自参考求解器的状态决定是否运行对应迭代。[实验结果](docs/report.md#lp-与-exp-求解器的末次迭代对照)

## 轨迹 KL 前沿与临界状态

```bash
OPENBLAS_NUM_THREADS=1 uv run python -m experiments.kl_frontier
```

实验固定安全医生成本的 90% 为临床预算，扫描 KL 半径，并对状态 187 的动作 20 和状态 648 的动作 1 分别及联合施加 1 nat 策略的概率上限。默认输出在 `results/kl_frontier/`，其中 `frontier.csv` 记录逐半径状态和指标，`state_profiles.csv` 记录完整状态动作分配，`local_caps.csv` 汇总三个局部 LP，`summary.json` 保存配置、基线及加密前后的候选肘点。[前沿、动作分配图与收益代价](docs/report.md#轨迹-kl-前沿与临界状态的动作分配)

## 在 Python 中使用

```python
from icu_sepsis_cmdp.env_loader import load_model
from icu_sepsis_cmdp.mdp_ops import evaluate
from icu_sepsis_cmdp.solvers import lp_exact

model = load_model("data")
budgets = 0.9 * evaluate(model, model.expert).cost_returns
result = lp_exact.solve(model, budgets, verify_dual=True)
if result.status == "optimal":
    evaluation = evaluate(model, result.policy)
    print(evaluation.reward_return, evaluation.cost_returns, result.budget_multipliers)
```

策略、动作价值与状态–动作占有测度均按安全边索引，条目 `i` 对应 `(model.states[i], model.actions[i])`。策略文件包含这两列索引和每种方法的最终策略。若存在可行 NPG 检查点，键 `best_feasible_npg` 保存其中收益最高的策略，来源、步数和证书见 `benchmark.json` 的同名字段。`evaluate(...).returns` 依次给出收益、SOFA 高风险步数和加权高剂量步数。默认 `gamma=1`，此时收益等于到达存活终态的概率；改变折扣后输出为贴现收益。

### 公式与 Python 字段

| 方案符号 | Python 字段 | 形状或含义 |
|---|---|---|
| $P_{\mathcal E}$ | `model.edge_transition` | 安全边 × 瞬态后继状态 |
| $\mu^\pi,\ \nu^\pi$ | `evaluation.edge_occupancy`、`evaluation.state_occupancy` | 各安全边、各状态的期望访问次数 |
| $J_R^\pi,\ J_i^\pi$ | `evaluation.reward_return`、`evaluation.cost_returns` | 标量收益；两项累计代价按 SOFA、剂量暴露排列 |
| $V_R^\pi,\ V_i^\pi$ | `evaluation.reward_value`、`evaluation.cost_values` | 状态轴在最后一维 |
| $Q_R^\pi,\ Q_i^\pi$ | `evaluation.reward_q`、`evaluation.cost_q` | 安全边轴在最后一维 |
| $V,\ \lambda$ | `result.flow_dual`、`result.budget_multipliers` | 流量约束的对偶变量和原预算单位的乘子 |
| $\bar\mu^{(K)},\ \bar\mu_{\mathrm{tail}}^{(K)}$ | `result.average_edge_occupancy`、`result.tail_edge_occupancy` | NPG 全程平均与尾平均 |

旧 Python 代码中的 `model.P`、`evaluation.mu`、`evaluation.nu` 分别迁移到上表的转移矩阵和两个占有测度字段。原 `J`、`V`、`Q` 的首个分量对应收益，其余两个分量对应代价。原 `result.mu`、`result.multipliers` 和 `result.dual_values` 分别对应 `edge_occupancy`、`budget_multipliers` 和 `flow_dual`。实验文件沿用 `cost1`、`cost2` 表示 $J_{\mathrm{SOFA}}^\pi$、$J_{\mathrm{dose}}^\pi$，`lambda1`、`lambda2` 表示原单位的 $\lambda_{\mathrm{SOFA}}$、$\lambda_{\mathrm{dose}}$。

`env_loader.py` 校验官方数据并构造安全边矩阵，`mdp_ops.py` 计算策略价值和占有测度。各算法的 `solve` 位于 `solvers/` 对应模块。`experiments/benchmark.py` 分派两个子命令，`clinical_benchmark.py` 和 `trajectory_benchmark.py` 分别管理方法选择、运行和归档。两者都通过 `benchmark_trace.py` 将求解器检查点转换为轨迹行。临床基准的方法配置与重复计时分别在 `benchmark_methods.py` 和 `benchmark_runs.py`。
