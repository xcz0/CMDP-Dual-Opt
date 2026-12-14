# 代码架构与数据流说明

本文档面向开发者与实验复现/分析人员，说明 `CMDP-Dual-Opt` 的目录分层、核心模块职责、关键数据结构、实验管线与输出产物 Schema。参数默认值见[假设、口径与默认值规范](assumptions_and_defaults.md)。

---

## 一、仓库目录与职责分层

```text
CMDP-Dual-Opt/
├── src/icu_sepsis_cmdp/        # 可复用核心库（零 CLI 耦合，完整静态类型标注）
│   ├── _types.py               # 内部 NumPy / Path 类型别名
│   ├── core/                   # CMDP 模型、精确 Bellman 评估、轨迹 KL 与固定价格对偶
│   ├── data/                   # tables.py 读表校验，model.py 构建 LoadedSepsisModel
│   ├── analysis/               # 临床基线、LP 证书核验、状态画像、轨迹 KL 前沿与平衡点局部谱分析
│   ├── plotting/               # 五套科研图表渲染（theme / data / clinical / pareto / trajectory / frontier / stability）
│   └── solvers/                # 公共底座（base / policy_runner / admm_runner / trace）与 LP/EXP 双研究线求解器
├── experiments/                # 基于 Typer 的统一 CLI（python -m experiments <cmd>）与实验批处理/归档（含静态类型标注）
├── tests/                      # 面向核心库与 CLI 的 pytest + Hypothesis 测试（无需真实数据）
├── data/                       # 本地官方 ICU-Sepsis CSV 表（Git 忽略；含 extras/）
├── results/                    # 实验运行默认输出目录（Git 忽略）
└── docs/                       # 项目文档与图表快照（docs/figures/）
```

---

## 二、模块依赖与数据流

```mermaid
flowchart LR
    DATA["data/*.csv & extras/"] --> LOADER["data/<br/>load_tables · build_model · load_model"]
    LOADER --> CORE["core/<br/>evaluate · trajectory_kl · visit_weighted_kl<br/>fixed_price_dual · trajectory_kl_dual"]
    LOADER --> SOLVERS["solvers/<br/>lp/* · exp/* · trace.py"]
    CORE --> SOLVERS
    CORE --> ANALYSIS["analysis/<br/>clinical_baselines · verify_lp_reference<br/>profiles · chord_knee · frontier · stability"]
    SOLVERS --> ANALYSIS

    SOLVERS --> EXP["experiments/__main__.py<br/>audit · clinical · pareto · sensitivity<br/>reference · trajectory · exp-race · frontier · stability"]
    ANALYSIS --> EXP
    EXP --> OUT["results/<br/>CSV · JSON · NPZ"]
    OUT --> PLOT["plotting/<br/>clinical · pareto · trajectory · frontier · stability"]
    EXP --> PLOT
    PLOT --> FIG["实验输出目录中的 PNG"]
```

---

## 三、核心包 `src/icu_sepsis_cmdp/` 详解

### 1. 环境加载与模型对象（`core/model.py` & `data/model.py`）
- `load_tables(data_dir) -> SepsisTables` 与 `build_model(tables, *, gamma, tau_hard, tau_sofa, w_vp, w_iv, with_audit=False) -> LoadedSepsisModel`：将官方 `metadata.json` 与 6 张 CSV/TXT 表的读取校验与安全模型构造解耦，支持参数敏感性扫描一次读盘、多次内存建模；`load_model(...)` 为两步合并入口。
- `Model` 数据类字段（位于 `core/model.py`）：`n`、`states`、`actions`、`edge_transition`（CSR $M\times N$）、`B`（CSC $N\times M$）、`r`、`C`（$2\times M$）、`d0`、`gamma`、`expert`。`LoadedSepsisModel.model` 保存数学模型，`matrix_s` 记录剂量、临床代价与稀疏矩阵的构造时间。所有配置都运行吸收性检查，`gamma=1` 时拒绝存在封闭瞬态子集的配置。仅当 `with_audit=True` 时计算原始医生指标 `raw_metrics` 并生成报告 `audit`，默认两者均为 `None`。
- 辅助函数：`action_levels(actions)`（`core/model.py`）解码 `(IV, VP)` 剂量等级；`cluster_features(data_dir, n)`（`data/tables.py`）读取聚类中心血压与乳酸 z 值，SOFA 直接取自已校验的 `SepsisTables.sofa`。

### 2. MDP 核心算子（`core/`：`evaluation.py`、`kl.py`、`duals.py`）
- `evaluate(model, policy, *, with_kl=False, with_entropy=False) -> Evaluation`：单次 LU 分解同时求状态价值、伴随访问测度、动作价值及可选未来路径 KL 价值 `kl_value` / 累计策略熵价值 `entropy_value`。外部策略在入口检查逐状态归一化与可选 KL 支撑，迭代器的 softmax 更新直接复用同一 Bellman 求解过程。$N \le 1024$ 用稠密列主序 LU，更大规模切换稀疏 `splu`。
- `recover_policy(model, mu)`、`uniform_policy(model)`、`expert_budgets(model, factor)`：边占有测度归一化恢复策略（零访问回退 `model.expert`）、安全均匀策略与相对安全医生的临床预算计算。
- `finite_kl_support(model)` 返回可达状态与正先验边的掩码，供 NPG 更新使用。`finite_kl_subgraph(model)` 进一步构造 `FiniteKLSupport`，供精确 EXP、Bellman 对偶与 ADMM 在相同局部索引上计算。边界半径对约化面的可达性和闭包做完检查后，也用 `FiniteKLSupport.from_masks` 建图，保留原始先验权重。
- `trajectory_kl(model, mu)` 与 `visit_weighted_kl(model, ref_occupancy, ref_policy, policy)`：基于 `scipy.special.rel_entr` 计算无折扣轨迹 KL（nat/病程）及按状态访问加权的策略条件 KL。
- `fixed_price_dual(model, budgets, prices, edges=None, *, tol=1e-12)`：带贪心边热启动的 Howard 策略迭代，返回 `(g, warm_edges, residual)`。
- `trajectory_kl_dual(model, budgets, prices, *, support=None, value=None, tol=1e-12) -> TrajectoryDual`：支持可达子图复用、价值函数热启动与小规模稠密 LU 的正则化牛顿策略迭代。
- `state_softmax`、`active_action_counts` 与 `policy_structure`：逐状态稳定 Softmax 及按 `OCCUPANCY_THRESHOLD` 统计有效动作与随机化支撑结构。

### 3. 求解器子包与分析模块（`solvers/` & `analysis/`）

实验代码从 `solvers.lp` 和 `solvers.exp` 调用 `solve_*` 函数。#16 保留这些入口，移除了按单个策略算法命名的子模块。若需要直接使用内部工具，计时器与通用校验从 `solvers.base` 导入，策略更新算子从 `solvers.policy_runner` 导入。

| 模块 | 职责 |
|---|---|
| `solvers/base.py` | 精确求解验收容差 `REFERENCE_TOL`、公共输出 `PolicySolution`、`Checkpoint` 和 `SolverResult`、`RunTimer` 双轨计时器、预算和迭代参数校验 |
| `solvers/policy_runner.py` | `PolicyRun` 管理 logit 推进、精确评估、占有测度前缀和与检查点。各方法共用价格投影 `project_multipliers`。EXP 和同支撑对照共用复合镜面增量 `mirror_increment` |
| `solvers/admm_runner.py` | `ADMMRun` 检查双残差与迭代上限，在首步、定期和终止步重评恢复策略，按当步罚参数还原价格。仅终点保存策略和真实边占有测度 |
| `solvers/trace.py` | 统一 32 列 `TRACE_COLUMNS`、`FEASIBILITY_TOL`、逐检查点计算热启动对偶界并生成各变体长表行的 `certify_trace`、恢复策略复核与末窗振荡统计 |
| `solvers/lp/exact.py` | 通过 SciPy/HiGHS 求解占有测度 LP 和独立显式对偶，`diagnostics` 中的 `reduced_cost_residual` 比较复算的对偶松弛与 HiGHS 简约代价，`negative_mass` 记录截断前的最大负质量幅度。支持 `action_caps` 条件概率上限。与饱和半径共用 `solve_occupancy_lp`、`occupancy_variables` 和原对偶残差复算 `occupancy_residuals` |
| `solvers/lp/policy.py` | PD-PG、NPG-PD、乐观 NPG-PD 和 ALM-NPG 各自的更新循环及预算缩放 |
| `solvers/lp/admm.py` | 缓存 Cholesky 分解，执行仿射投影、非负投影、超松弛及可选自适应罚参数更新 |
| `solvers/lp/regularized.py` | 同支撑机制对照求解器：可达正先验子模型构造 `support_model`、固定/退火累计熵与固定 KL 单步/精确内层求解 `solve` |
| `solvers/exp/common.py` | 主问题、Phase-I 与半径问题共用的显式锥模型 `ConeVariables`、原始对偶解 `ConicSolution`、策略恢复 `recover_cone_policy`、含恒紧等式的预算重评 `policy_metrics` 与零半径解析分支 `zero_radius` |
| `solvers/exp/policy.py` | 在正先验可达支撑上执行 NPG-PD-EXP，更新两项临床价格和 KL 温度 |
| `solvers/exp/admm.py` | 消去先验边缘等式后缓存稀疏 LU 分解，对锥三元组及预算松弛量更新并计算残差 |
| `solvers/exp/projection.py` | 批量向量化三维指数锥欧氏投影 `project_exp_cone`（分区解析 + 一维牛顿法） |
| `solvers/exp/certificates.py` | 收益与半径问题共用 `primal_within_tolerance`、逐边锥 KKT 复算 `cone_kkt` 和双证书验收 `certified_cone_result`。收益问题用 `verify_bellman_dual` 核查上界，前沿可调用 `refine_prices` 精修价格 |
| `solvers/exp/cone_exact.py` | 基于 CVXPY 向量化 `ExpCone`（Clarabel 后端）的指数锥主求解器 `solve`（返回 `SolverResult`）与 Phase-I 严格可行见证 `slater_witness` |
| `solvers/exp/radii.py` | 最小可行 KL 半径 `solve_min_kl` 与 LP 最优面最小收益饱和半径 `solve_saturation_kl`（含 HiGHS 相对内部 LP 面约化、KKT 与独立最优面 Soft-Bellman 证书） |
| `solvers/exp/dual_second_order.py` | 低维价格对偶 L-BFGS-B 与解析 Hessian 投影阻尼牛顿，返回带计时和独立证书的 `SolverResult` |
| `analysis/clinical.py` | 临床基线、单点预算求解、LP 参考证书核验和等评估次数的尾窗与可行检查点汇总 |
| `analysis/profiles.py` | 状态–动作及混合态画像 |
| `analysis/frontier.py` | 精确边界半径分析 `solve_kl_radii`、前沿边界与单调性核查 `check_kl_frontier`、弦距肘点与局部动作限幅求解 |
| `analysis/stability.py` | 末次迭代机制对照配置生成 `settings`、平衡点求解 `equilibrium`、解析 Jacobian 局部谱半径与精确内层有限差分复核 `equilibrium_spectra` |

LP 与 EXP 共用 `SolverResult`，锥证书数组随结果保存在 `certificate_arrays` 中。结果的 `solutions` 按 `last`、`avg`、`tail` 索引。每项 `PolicySolution` 配对保存策略和边占有测度。精确参考解只在 `status="optimal"` 时提供策略。`infeasible` 表示不可行，`inaccurate` 表示数值证据不足。二阶法即使未通过验收也可保留末次候选策略，使用前需核对 `status` 和 `diagnostics`。

迭代轨迹为 `list[Checkpoint]`。每个检查点共享一次步数、乘子和计时记录，`variants` 按长表列名保存各变体的收益、临床代价、可选 KL 和 ADMM 残差，`solutions` 在指定里程碑及末步保存解；可选字段 `input_prices` 记录生成该步策略所用的更新前价格，供机制内层误差诊断使用。轨迹认证按变体生成 32 列实验表。

**#12 轨迹复核。** 以 `44bf9a8` 为基线，在官方 ICU 表上运行 `clinical` 和 `trajectory`。两者均设 `--iterations 15 --admm-iterations 15 --log-every 3`，临床基准另设 `--admm-log-every 3 --repeats 2`，其余参数取默认值，OpenBLAS 使用单线程。临床轨迹 70 行、LP/EXP 对照轨迹 48 行及临床结构汇总 14 行的全部非计时列逐项相等，两份策略归档中的 16 和 12 个数组也分别完全相等。合成单步模型的最小可行与饱和 KL 半径、策略、占有测度及返回的证书数组在两版间一致。本次 `src/` 和 `experiments/` 下 Python 源码合计净减 72 行。

**#13 模型与评估复核。** 以 `be78897` 为基线，在官方表上用单线程 OpenBLAS 运行默认 `audit`、`sensitivity` 和 `frontier --radii 1`。另运行 `clinical`、`trajectory`，两者均设 `--iterations 15 --admm-iterations 15 --log-every 3`，临床基准另设 `--admm-log-every 3 --repeats 1`。逐项比较得到相同的审计指标、11 行敏感性结果、70 行临床轨迹和 48 行 LP/EXP 对照轨迹。两份策略归档的 28 个数组与 KL 边界归档的 45 个数组逐元素相等。最小可行与饱和半径分别为 0.0436468751 和 12.6787614565 nat/病程。比较时排除了耗时和输出目录。`clinical` 的 `model_load_s` 现只含求解所需的加载和建模工作，`model_matrix_s` 仍单独记录矩阵构造。`src/` 与 `experiments/` 的 Python 源码合计净减 26 行。

### 4. 绘图层（`plotting/`：`theme.py`、`data.py`、`clinical.py`、`pareto.py`、`trajectory.py`、`frontier.py`、`stability.py`）
通过 `plotting/__init__.py` 导出科研图表渲染入口，基于 Seaborn（`relplot`、`lineplot`、`barplot`）与 Pandas long-form DataFrame 消费当前格式实验表，对重复实验行采用 fail-fast 校验并关闭统计平均（`estimator=None, sort=False`）。图表在隔离式 `publication_context()`（`mpl.rc_context()` + `sns.set_theme`）下默认输出 300 DPI 白底 PNG，支持通过 `formats=("png", "pdf")` 同步导出内嵌 TrueType 字体的矢量 PDF。

- `theme.py` 与 `data.py` 提供 STIX Seaborn 主题上下文、颜色/线型映射表、稀疏对数刻度 `symlog` 坐标器、可行域着色带、唯一键校验及当前格式 DataFrame 预处理。
- `plot_benchmark`（`clinical.py`）：临床基准四图——按策略空间与占有测度分裂（ADMM）分面的双轴收敛图（`convergence.png`）和带 $\le 10^{-8}$ 可行域标注的 `symlog` 预算偏差图（`budget_deviations.png`）、跨尺度视窗联动的乘子相图（`dual_phase.png`）及可行检查点原始–对偶间隙图（`duality_gap.png`）。
- `plot_pareto`（`pareto.py`）：保留 Matplotlib 渲染百分比存活率口径下的双预算 3D 曲面（含基线垂直投影杆）与紧致 2D 等值线图（含 90% 主实验工作点与网格外无约束最优解箭头标注，`pareto.png`）。
- `plot_exp_benchmark`（`trajectory.py`）：基于 `melt` 与 `relplot` 的 LP vs EXP 末次迭代对照三图（`budget_deviations.png`、`duality_gap.png`、`multipliers.png`），保留非对称 5 面板横纵刻度与对偶参考价格标注。
- `plot_exp_race`（`trajectory.py`）从竞速汇总表绘制首次通过验收的核心耗时与末次误差。
- `plot_kl_frontier`（`frontier.py`）绘制轨迹 KL 前沿及 Matplotlib 0–1.1 nat 放大视窗（`frontier.png`），并以 Seaborn 分组柱状图与折线图按 `(IV, VP)` 临床剂量等级展示状态 187/648 的动作分配与演化（`state_actions.png`）。放大视窗使用精确 `min_feasible_kl` 标出可行性边界。
- `plot_spectrum`（`stability.py`）：基于 long-form DataFrame 与 `relplot` 按方法族绘制步长与正则强度的单因素局部谱半径扫描图（`spectrum.png`）；退火面板默认采用末步冻结温度，其余冻结点保留在 `spectrum.csv` 中。

---

## 四、实验管线 `experiments/` 与产物 Schema

### 1. 模块分工

通过 `uv run python -m experiments [模型选项] <command> [实验选项]` 调用全部 9 个实验子命令。

| 模块 / 子命令 | 类型 | 职责 |
|---|---|---|
| `__main__.py` / `common.py` | CLI 与 I/O | 顶层 Typer 回调创建 `ModelOptions`，各子命令直接声明实验参数并记录运行配置。`clinical` 与 `trajectory` 共用 `run_benchmark_method` 求解、认证和重评快照，并由 `write_benchmark` 写出 CSV、JSON 和 NPZ。共有轨迹通过 `trace_frame`、`write_trace` 和 `read_trace` 使用统一的列顺序及类型。 |
| `audit.py`（`audit`） | CLI 子命令 | 审计模型并输出 `audit.json`、`baselines.csv`、`budget_probe.csv` |
| `clinical.py`（`clinical`） | CLI 子命令 | 双临床预算 LP 求解器对照、ADMM 6 点罚参数扫描（`--admm-penalty-scan`）、平台复查、三次重复中位数计时、最佳可行 NPG 归档与 `--plot-only` |
| `pareto.py`（`pareto`） | CLI 子命令 | 基于 Joblib（`loky` 后端，显式限制子进程 BLAS 单线程）多进程（`--jobs`）扫描 49 个临床预算点、校验单调性并绘图（支持 `--plot-only`） |
| `sensitivity.py`（`sensitivity`） | CLI 子命令 | 单次读表缓存下提取混合状态生理画像并扫描安全阈值与剂量权重敏感性 |
| `reference.py`（`reference`） | CLI 子命令 | 在单预算点对比安全医生、LP 与 EXP，输出完整证书 `exp_reference.json` / `.npz` |
| `exp_race.py`（`exp-race`） | CLI 子命令 | 五方法统一精度竞速，默认在 `results/exp_race/` 输出 `benchmark.json`、`summary.csv`、`radius_<半径>/trace.csv` 和 `exp_race.png`。`--plot-only` 读取汇总表 |
| `trajectory.py`（`trajectory`） | CLI 子命令 | LP vs EXP 手写求解器末次迭代稳定性对照与 `--plot-only` |
| `stability.py`（`stability`） | CLI 子命令 | 在可达正先验支撑上执行 6 类方法（38 组配置）的末次迭代消融与 52 行平衡点局部谱分析，生成 `config.json`、`trace.csv`、`mechanisms.csv`、`tail.csv`、`spectrum.csv` 及 `spectrum.png`（支持 `--jobs` 与 `--plot-only`） |
| `frontier.py`（`frontier`） | CLI 子命令 | 精确求解最小可行 KL 与最小饱和半径（导出 `kl_radii.npz` 与 `summary.json` 证书）、扫描 18 个 KL 半径、识别肘点并求解状态 187/648 三个局部限幅 LP（支持 `--plot-only`） |

### 2. 核心输出文件 Schema

- **统一轨迹表 `trace.csv`**（`results/trace.csv`、`results/equal_evaluations/trace.csv`、`results/trajectory_benchmark/trace.csv`、`results/exp_race/radius_*/trace.csv` 与 `results/stability/trace.csv` 共用同一 32 列表头）：
  - `problem`、`method`、`variant` 为字符串，三项计数为 64 位整数，`feasible` 为布尔值，其他列为双精度浮点数。重绘时按相同类型读取。
  - 标识列：`problem`（`LP`/`EXP`）、`method`、`variant`（`last`/`avg`/`tail`）、`iteration`（外层步数）、`updates`（实际策略/投影更新次数）、`evaluations`。
  - 指标列：`reward`、`reward_error`（策略收益减参考最优收益）、`cost1`、`cost2`、`trajectory_kl`、`violation1`、`violation2`、`violation_kl`、`feasible`（全部适用预算偏差 $\le10^{-8}$，表示数值验收）。
  - 对偶与残差列：`lambda1`、`lambda2`、`tau`（算法原始估计）、`dual_lambda1`、`dual_lambda2`、`dual_tau`（求固定价格对偶值所用非负投影价格）、`dual_value`、`duality_gap`（有符号数值间隙，不保证严格上界）、`dual_suboptimality`、`bellman_residual`、`rho`、`primal_residual`、`dual_residual`。残差停机与恢复策略预算验收应分别报告。
  - 计时列：`elapsed_s`、`init_s`、`core_s`、`diagnostic_s`（不适用字段留空）。
- **基准摘要 `benchmark.json`**：
  - `clinical`：保存运行配置、单次模型加载与矩阵构造耗时、LP 原/对偶验证证书、各方法三次重复的逐次与中位数耗时，以及 `best_feasible_npg` 最佳可行检查点元数据。
  - `trajectory`：保存 LP/EXP 参考解、各方法 `last`/`avg`/`tail` 终点重评及 `final_window`（最后 10% 已记录检查点的最大超额与峰峰值）。
- **等评估次数基准 `equal_evaluations/`**：`clinical --evaluation-budget` 写入本次参考解、参数和计时（`benchmark.json`），各方法的统一轨迹（`trace.csv`），末次价格距离、可行性、预算尾窗峰峰值与最高收益可行点证书（`summary.csv`），以及原预算单位的 `dual_phase.png`。
- **策略归档 `policies.npz`**：始终包含安全边索引 `states`、`actions` 与各方法终点策略；临床基准若存在可行 NPG 检查点则额外写入 `best_feasible_npg`。
- **EXP 证书 `exp_reference.json` 与 `exp_reference.npz`**：
  - JSON 含 `safe_expert`、`lp`、`exp`（内嵌 `kkt` 与 `bellman` 证书）及 `slater` 严格可行报告；无穷偏离序列化为 `"Infinity"`，零半径乘子与证书为 `null`。
  - NPZ 仅在验收通过时保存 `policy` 与 `edge_occupancy`；同时以 `reachable_states`、`support_edges` 映射紧凑锥数组 `cone_mu`、`cone_t`、`cone_nu`、`cone_dual`（按 `(u, v, w)` 排列）、`cone_flow_dual`、`cone_marginal_dual`、`budget_multipliers`，并附全模型索引的 `bellman_value`、`bellman_policy` 以及 `slater_occupancy`、`slater_t`。
- **KL 边界半径证书 `results/kl_frontier/summary.json` 与 `kl_radii.npz`**：
  - `summary.json` 中的 `min_feasible_kl.min_kl` 与 `saturation_kl.saturation_kl` 给出通过认证的半径。两组结果均含 `clinical_costs`、`budget_deviations` 和 `cone_prices`。摘要内嵌 `min_feasible_kl`（最小可行 KL 半径的策略指标、预算乘子、锥 KKT 与 $\tau=1$ 独立 Bellman 下界证书）和 `saturation_kl`（另附 `face_certificate` 记录 LP 最优面约化维数、约束矩阵秩、紧预算集合、简约代价分离度与支撑 LP 对偶间隙；有限支撑不可达时标记 `status="no_finite_saturation"` 且 `trajectory_kl="Infinity"`）。
  - `kl_radii.npz` 以 `min_kl_*` / `sat_kl_*` 前缀归档两个边界半径的恢复策略、占有测度、紧凑锥原对偶数组及独立 Bellman 价值与策略。执行面约化时，文件另存有限支撑边索引、候选坐标掩码、相对内部原始见证和对偶向量。见证按有限支撑边、两项已缩放预算的松弛量排列；饱和解还保存原 LP 的流量与预算乘子和边界乘子。
- **机制对照与局部谱产物 `results/stability/`**：
  - `config.json`：记录可达正先验子模型规模（`states`、`edges`）、LP 与精修 EXP 参考价格及收益、`anneal_steps`、`tail_fraction`、`feasibility_tolerance` 与全部 38 组 `settings` 配置。
  - `mechanisms.csv`（8 列）：逐配置、逐检查点记录 `method`、`iteration`、生成当步策略所用的更新前价格（`input_lambda1`、`input_lambda2`）、`temperature`、内层拉格朗日最优值差 `inner_gap`、`inner_bellman_residual` 与旧 logit 保留系数 `logit_retention`。
  - `tail.csv`：按 38 组配置汇总尾窗起始步 `first_iteration`、检查点数 `checkpoints`、末次收益 `reward`、`feasible`、`final_inner_gap` 及各项预算偏差的峰峰值与最大正超额（`*_peak_to_peak`、`*_max_excess`）。
  - `spectrum.csv`：记录 52 行平衡点局部谱分析结果（含退火族的 `frozen_step`），涵盖平衡点温度/收益/价格、对偶曲率极值（`dual_curvature_min/max`）、稳定性分类（`stability`、`unit_tolerance`）、联合与策略块谱半径（`spectral_radius`、`policy_radius`）、投影方向分支区间（`projection`、`branch_radius_min/max`）以及平衡点一步残差、互补残差与精确内层有限差分复核误差（`fd_hessian_error`、`fd_radius_error`）。

## 五、重构复核

### 1. 固定配置与复现命令

将 #10 之前的 `a090a8f` 与 #17 工作树比较。后者的 `src/` 和 `experiments/` 与 `d181d77` 相同。两版使用同一份官方 ICU-Sepsis 数据（713 个瞬态状态、2,238 条安全边）、默认模型、90% 双临床预算和 1 nat/病程的 EXP 参考预算。转移表 SHA-256 为 `f802c197b563d0a23f71239e5285030ab99f453df30931a235ccfd9696cd84ca`。

在仓库根目录执行 `uv sync` 后，可用以下 Bash 命令在同一环境中运行两版。基线通过 `git archive` 提取，`PYTHONPATH` 指向对应版本的源码。实测环境为 Python 3.12.16、NumPy 2.5.5、SciPy 1.18.1、CVXPY 1.9.4、Clarabel 0.11.1、Pandas 3.1.2、Joblib 1.6.0、Matplotlib 3.11.2、Seaborn 0.13.2、Typer 0.29.3。仓库未跟踪 `uv.lock`，新环境解析出的版本可能不同。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
root=$PWD
baseline=$(mktemp -d)
git archive a090a8f | tar -x -C "$baseline"
ln -s "$root/data" "$baseline/data"

run_comparison() (
  cd "$1"
  export PYTHONPATH="$PWD/src"
  out="$root/results/issue17/$2"
  python_bin="$root/.venv/bin/python"
  "$python_bin" -m experiments reference --out-dir "$out/reference"
  "$python_bin" -m experiments frontier --out-dir "$out/frontier"
  "$python_bin" -m experiments clinical --out-dir "$out/clinical" \
    --iterations 50 --admm-iterations 100 --log-every 10 --admm-log-every 10 --repeats 1
  "$python_bin" -m experiments trajectory --out-dir "$out/trajectory" \
    --iterations 50 --admm-iterations 100 --log-every 10
)
run_comparison "$baseline" before
run_comparison "$root" after
```

### 2. 数值结果与限制

两版 `reference/exp_reference.json` 中策略重评结果相同。LP 的固定价格对偶值取自 `clinical/benchmark.json` 的 `reference.dual_value`，EXP 取 `exp.bellman.objective`。两版 Slater 见证均通过。

| 模型 | 收益 | SOFA 代价 | 剂量代价 | KL（nat/病程） | Bellman 对偶值 | 本模型预算验收 |
|---|---:|---:|---:|---:|---:|---|
| LP | 0.869009648656 | 0.660687670125 | 1.756060664102 | 12.678761456418 | 0.869009648656 | 两项通过 |
| EXP | 0.821630569854 | 0.660687670070 | 1.756060664041 | 0.999999967607 | 0.821630570411 | 三项通过 |

- LP 独立显式对偶间隙由 `9.33e-15` 变为 `9.21e-15`，独立对偶目标相差 `1.11e-16`。新增的简约代价残差为 `2.21e-12`，负质量幅度为零。EXP 的独立 Bellman 间隙保持 `5.57e-10`，新增的 `kkt.cone_budget_violation` 为零。
- 最小可行与饱和 KL 半径分别保持 **0.043646875098** 和 **12.678761456476** nat/病程。两个半径的锥预算松弛量和互补残差仅有舍入差异，最大绝对差小于 `7e-16`。18 个扫描点、102 行状态动作画像与 3 行局部限幅结果逐项相同。0、0.01、0.025 nat 不可行，0.05、0.1 nat 经 Bellman 价格精修通过。
- 按 `(problem, method, variant, iteration)` 对齐 `trace.csv`，排除 `init_s`、`core_s`、`diagnostic_s`、`elapsed_s`。临床 90 行、LP/EXP 对照 58 行的其余字段逐项相同，含六种手写算法的收益、代价、适用的 KL、乘子、对偶界、间隙与残差。分别有 14 行和 6 行通过预算验收。两份策略归档、EXP 参考证书、KL 半径归档分别有 17、12、18、45 个数组，均逐元素相同。
- 短跑均达到迭代上限，只检验固定步数下的轨迹。默认长跑结果见 [#16 复核](status.md#六手写求解器重构复核16)。实测各命令并发执行，以上命令为便于检查改为串行。加载审计、LP 建模与离线认证的计时范围有变化，详见[计时口径](assumptions_and_defaults.md#四数值容差与计时口径)。本次不推断性能变化。

### 3. 单次计时记录

下表以秒为单位。LP 取 `clinical/benchmark.json` 中的 `lp_diagnostics.core_s`，EXP 与两个半径取各自的 `solve_time_s`。半径行仅计最终的 Clarabel 锥求解，另行求解的 LP、策略重评与独立证书耗时未计入。

| 求解阶段 | 重构前 | 重构后 |
|---|---:|---:|
| 临床 LP 原问题 | 12.754 | 12.727 |
| 1 nat EXP 主问题 | 18.716 | 18.782 |
| 最小可行半径 | 2.587 | 2.486 |
| 饱和半径 | 1.335 | 1.387 |

### 4. Python 源码规模

按 Git 跟踪的 `*.py` 文件统计原始字节数，计入注释、文档字符串和空文件。可在每个提交用 `git ls-tree -rl REV | awk '/\.py$/ {n++; bytes += $4} END {print n, bytes}'` 复算。按实际基线计算，#9 整轮精简比例低于探索目标 35%–47%。保留了独立证书、退化最优面和数值失败回归。

| 范围 | #9 前 `a090a8f` 文件数 / 字节 | #17 前 `d181d77` 文件数 / 字节 | #17 后文件数 / 字节 | 相对 #9 前字节减少 |
|---|---:|---:|---:|---:|
| `src/` | 45 / 295,195 | 42 / 255,930 | 42 / 255,930 | 13.30% |
| `experiments/` | 12 / 80,910 | 12 / 73,578 | 12 / 73,578 | 9.06% |
| `tests/` | 14 / 116,458 | 14 / 128,664 | 12 / 108,677 | 6.68% |
| 合计 | 71 / 492,563 | 68 / 458,172 | 66 / 438,185 | **11.04%** |

#17 单独减少 2 个测试文件、19,987 字节，测试源码减少 **15.53%**，全部 Python 源码减少 **4.36%**。[测试说明](../tests/README.md)列出核心回归和实验冒烟的独立命令。
