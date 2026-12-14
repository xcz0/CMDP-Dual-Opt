# 代码架构与产物格式

可复用代码位于 [src/icu_sepsis_cmdp/](../src/icu_sepsis_cmdp/)。[experiments/](../experiments/) 负责命令行、实验编排与文件读写。[复现指南](reproduction.md)列出各命令的输入、默认输出目录和重绘方式，[参数表](assumptions_and_defaults.md)解释符号、单位与验收标准。

## 数据流

```mermaid
flowchart LR
    D["官方表"] --> L["data · 读表与建模"]
    L --> M["core · Model"]
    M --> E["core · 评估、KL 与固定价格对偶"]
    M --> S["solvers · LP 与 EXP"]
    E --> S
    E --> A["analysis · 基线、画像、前沿与局部谱"]
    S --> A
    S --> X["experiments · 实验编排与认证"]
    A --> X
    X --> O["CSV / JSON / NPZ"]
    X --> P["plotting · 绘图"]
    O -->|重绘所需的表格与摘要| P
    P --> F["实验目录中的 PNG"]
```

## 建模与评估

- `data/tables.py` 的 `load_tables` 校验官方表。`data/model.py` 的 `build_model` 可复用同一批表构造多个配置，每次检查吸收性，拒绝无折扣下存在封闭瞬态子集的配置。`load_model` 合并上述两步。
- `LoadedSepsisModel.model` 保存 `core.Model`，`matrix_s` 记录代价和矩阵构造耗时。仅在 `with_audit=True` 时计算原始医生指标 `raw_metrics` 和动作审计 `audit`。状态与动作的对应关系由 `model.edge_states` 和 `model.edge_actions` 给出，见[符号与字段](assumptions_and_defaults.md#二数据编码与符号映射)。
- `core/policy.py` 负责策略校验、按状态归一化和占有测度恢复。`recover_policy` 在零访问状态回退到 `model.reference_policy`。
- `core/evaluation.py` 提供两个入口。外部策略用 `evaluate`，内部已归一化且满足支撑条件的策略可用 `evaluate_normalized`。两者均返回 `Evaluation`，由 `with_kl` 与 `with_entropy` 控制可选价值项。
- `core/bellman.py` 按状态数选择稠密或稀疏线性求解。单次 LU 分解同时用于价值和访问量计算，也为 Newton-Bellman 迭代提供线性求解。
- `core/kl.py` 计算轨迹 KL 和访问加权 KL。`core/support.py` 提供 `support_model`，将模型限制在从初始分布可达的正先验边上。`FiniteKLSupport` 管理局部索引、策略、价值和占有测度的映射。约化最优面保留原始先验质量，独立 Bellman 认证时将先验归一化的修正项计入奖励。
- `core/duals.py` 的 `fixed_price_dual` 返回 `FixedPriceDual`，以 `greedy_edges` 热启动下一次 LP 求值。`trajectory_kl_dual` 返回包含策略重评结果 `evaluation` 的 `TrajectoryDual`，可复用支撑和价值向量。两个对象均有 `objective` 和 `bellman_residual`。

## 输入验证与结果验收

- Typer 解析参数类型、正整数和预算比例，命令检查互斥选项、等评估网格和无折扣要求。建模参数的定义域由 `build_model` 统一检查，直接调用 Python 接口也经过此处。
- 外部策略交给 `evaluate`，外部占有测度交给 `trajectory_kl`。内部的 `evaluate_normalized`、`occupancy_kl` 与访问加权 KL 使用已有边序的浮点数组。策略更新、占有测度平均和有限支撑映射沿用模型的索引。
- `solvers/base.py` 中的 `budget_vector` 和 `validate_iterations` 供求解入口检查临床预算和算法参数。`exp/common.py` 的 `trajectory_budgets` 还检查无折扣条件和指定的 KL 半径。对外的固定价格求值函数检查预算、价格和容差。检查点认证与内层迭代直接调用 `howard_iteration` 或 `trajectory_iteration`，复用同一模型的热启动结果。
- LP 求解器验收原对偶残差，在 `verify_dual=True` 时还检查显式对偶间隙。临床分析另用 Howard 迭代核对最优值并重评恢复策略。EXP 按原始单位核查流量、预算、锥 KKT 和 Bellman 证书。检查点仍逐次检查固定价格上界，并独立重评保存的策略。

## 求解器与分析

从 `icu_sepsis_cmdp.solvers` 导入 `lp`、`exp`，调用两者导出的 `solve_*` 函数。[算法设计](theory/algorithms.md)给出更新方程和数值原理。

| 需求 | 入口与职责 |
|---|---|
| 双预算 LP 参考解 | `lp.solve_exact` 求解占有测度 LP，支持 `action_caps` 和独立显式对偶校验。`lp/exact.py` 与饱和半径求解器共享 LP 组装、变量提取和残差复算 |
| 三预算 EXP 参考解 | `exp.solve_exact`、`exp.slater_witness` 和两个边界半径求解器共用 `exp/common.py` 的显式锥建模与策略恢复。`exp/certificates.py` 负责 KKT、Bellman 核查和价格精修 |
| KL 边界与低维对偶 | `exp.solve_min_kl` 与 `exp.solve_saturation_kl` 在 `exp/radii.py` 中求解最小 KL。`exp/faces.py` 识别临床可行面和 LP 最优面，核查独立支撑 LP 与相对内部见证。`exp.solve_dual_second_order` 在三维价格空间求解收益问题 |
| 策略迭代 | 两个包的 `policy.py` 定义各自的更新。`policy_runner.py` 中的 `PolicyRun` 推进策略并记录检查点，`MirrorStep` 计算镜面更新，`OccupancyAverager` 维护全程与尾段平均占有测度。`lp/regularized.py` 提供共同支撑上的正则化对照 |
| 占有测度分裂 | 两个包的 `solve_admm` 通过 `admm_runner.py` 共用停机与策略恢复。各自的 `admm.py` 维护投影与矩阵分解，EXP 批量投影在 `exp/projection.py` |
| 实验分析 | `analysis/clinical.py` 汇总基线和 LP 证书，`profiles.py` 提取状态画像，`frontier.py` 核查前沿与局部限幅，`stability.py` 生成机制对照与局部谱 |

## 求解结果与检查点

`solvers/base.py` 定义两条主线共用的对象。

| 对象 | 如何读取 |
|---|---|
| `SolverResult` | 先看 `status` 和 `diagnostics`，有末次解时可直接读取 `last_solution`。其他字段包括 `solutions`、预算乘子 `budget_multipliers`、流量对偶变量 `flow_dual` 与锥证书 `certificate_arrays` |
| `PolicySolution` | `policy` 与 `edge_occupancy` 成对保存。`last` 是末次策略，支持平均的算法另有 `avg` 与 `tail`，均从平均占有测度恢复 |
| `Checkpoint` | `result.trace` 中每个检查点共享步数、更新次数、评估次数、价格与计时。`variants` 按轨迹列名存标量，`solutions` 只在指定节点存快照。`input_prices` 可保留更新前价格 |

精确参考求解器在 `optimal` 时提供验收通过的策略。`infeasible` 表示不可行，`inaccurate` 表示数值证据不足，缺失必要证书时可返回 `failed`。二阶法可能保留未通过验收的候选策略。ADMM 的 `converged` 仅表示残差停机，仍需独立检查恢复策略的预算偏差和间隙。

求解库或 Bellman 迭代抛出的异常直接传播。证书核查遇到异常时停止，二阶法也不会用上一检查点替代异常的试探步。正常返回的 `iteration_limit` 保留迭代诊断，`no_finite_saturation` 仍需最优面与有限支撑证据。

## 实验产物

`experiments/__main__.py` 注册 Typer 子命令，`common.py` 管理共用参数、计时与序列化。`solvers/trace.py` 在每个检查点认证一次价格，按策略变体展开长表。`analysis/traces.py` 按问题和方法选取末次策略尾窗，汇总各项预算偏差，并在单个半径内分别提取竞速首次通过点和末点。`plotting/` 直接读取实验传入的表格和摘要。`traces.py` 按迭代顺序整理检查点，拒绝重复记录，为 LP 和 EXP 提供共用的分面绘图和预算偏差绘图函数。`theme.py` 只设置 Seaborn 样式、保存 PNG 和关闭画布。其余数据整理与标注放在对应的实验绘图文件中。

### 统一轨迹

临床基准、等评估、轨迹对照、各竞速半径和稳定性实验各写一份 `trace.csv`。用 Pandas 按列名读取，列顺序不作约定。每行对应一个检查点的一种策略变体。某项指标对整次实验都不适用时可以省略该列，例如纯 LP 轨迹没有 KL 预算偏差。混合表中不适用的单元格留空。

- 标识列：`problem`（`LP`/`EXP`）、`method`、`variant`（`last`/`avg`/`tail`）、`iteration`（外层步数）、`updates`（实际策略/投影更新次数）、`evaluations`。
- 指标列：`reward`、`reward_error`（策略收益减参考收益）、`cost1`、`cost2`、`trajectory_kl`、`violation1`、`violation2`、`violation_kl`、`feasible`（按适用预算判断数值可行性）。
- 对偶与残差列：`lambda1`、`lambda2`、`tau`（算法原始估计）、`dual_lambda1`、`dual_lambda2`、`dual_tau`（求固定价格对偶值所用非负投影价格）、`dual_value`、`duality_gap`（有符号数值间隙，不保证严格上界）、`dual_suboptimality`、`bellman_residual`、`rho`、`primal_residual`、`dual_residual`。残差停机与恢复策略预算验收应分别报告。
- 计时列：`elapsed_s`、`init_s`、`core_s`、`diagnostic_s`（不适用字段留空）。

### 求解器对照

- **基准摘要 `benchmark.json`**：
  - `clinical`：保存运行配置、单次模型加载与矩阵构造耗时、LP 原/对偶验证证书、各方法的逐次与中位数耗时，以及 `best_feasible_npg` 最佳可行检查点元数据。`lp_runs` 和 `methods.<方法>.runs` 只存逐次计时。确定性求解的诊断和状态各存一次，迭代法状态见 `methods.<方法>.status`。
  - `trajectory`：保存 LP/EXP 参考解、参数、状态和求解器诊断。经独立重评核对的各变体终点从 `trace.csv` 按 `(problem, method, variant)` 取最后一行。`tail.csv` 按 `(problem, method)` 记录尾窗起始步、检查点数、各预算的最大正超额与峰峰值，字段与机制对照一致。
- **等评估次数基准 `equal_evaluations/`**：`clinical --evaluation-budget` 写入本次参考解、参数和计时（`benchmark.json`），各方法的统一轨迹（`trace.csv`），末次价格距离、可行性、预算尾窗峰峰值与最高收益可行点证书（`summary.csv`），以及原预算单位的 `dual_phase.png`。
- **策略归档 `policies.npz`**：始终包含安全边索引 `states`、`actions` 与各方法终点策略；临床基准若存在可行 NPG 检查点则额外写入 `best_feasible_npg`。
- **EXP 竞速**：`exp_race/benchmark.json` 保存配置与版本，`summary.csv` 按半径和方法汇总。`accepted` 表示末点验收结果，`first_iteration`、`first_core_s` 和 `first_elapsed_s` 记录首次通过的位置和耗时，从未通过时留空。只对 `last` 检查验收，首次通过后末点仍可能未通过。

### 参考解与边界证书

- **EXP 证书 `exp_reference.json` 与 `exp_reference.npz`**：
  - JSON 含 `safe_expert`、`lp`、`exp`（内嵌 `kkt` 与 `bellman` 证书）及 `slater` 严格可行报告；无穷偏离序列化为 `"Infinity"`，零半径解析分支的预算乘子为 `null`，无需锥证书。
  - NPZ 仅在验收通过时保存 `policy` 与 `edge_occupancy`；有相应证书时，以 `reachable_states`、`support_edges` 映射紧凑锥数组 `cone_mu`、`cone_t`、`cone_nu`、`cone_dual`（按 `(u, v, w)` 排列）、`cone_flow_dual`、`cone_marginal_dual`、`budget_multipliers`，并附全模型索引的 `bellman_value`、`bellman_policy` 以及 `slater_occupancy`、`slater_t`。
- **KL 边界半径证书 `results/kl_frontier/summary.json` 与 `kl_radii.npz`**：
  - 先看 `summary.json` 中 `min_feasible_kl` 和 `saturation_kl` 各自的 `status`。通过验收后，分别从 `min_feasible_kl.min_kl` 和 `saturation_kl.saturation_kl` 读取半径。若为 `no_finite_saturation`，该块的 `trajectory_kl` 为 `"Infinity"`，不写数值半径字段。
  - 两个已验收的半径均报告策略重评、锥 KKT 和独立单位温度 Bellman 下界。饱和半径另有 `face_certificate`，记录最优面维数、约束矩阵秩、紧预算集合、简约代价分离度及支撑 LP 对偶间隙。
  - `kl_radii.npz` 以 `min_kl_*` / `sat_kl_*` 前缀归档两个边界半径的恢复策略、占有测度、紧凑锥原对偶数组及独立 Bellman 价值与策略。执行面约化时，文件另存有限支撑边索引、候选坐标掩码、相对内部原始见证和对偶向量。见证按有限支撑边、两项已缩放预算的松弛量排列；饱和解还保存原 LP 的流量与预算乘子和边界乘子。

### 机制与局部谱

- **机制对照与局部谱产物 `results/stability/`**：
  - `config.json`：记录可达正先验子模型规模（`states`、`edges`）、LP 与精修 EXP 参考价格及收益、`anneal_steps`、`tail_fraction`、`feasibility_tolerance` 与全部 38 组 `settings` 配置。
  - `mechanisms.csv`（8 列）：逐配置、逐检查点记录 `method`、`iteration`、生成当步策略所用的更新前价格（`input_lambda1`、`input_lambda2`）、`temperature`、内层拉格朗日最优值差 `inner_gap`、`inner_bellman_residual` 与旧 logit 保留系数 `logit_retention`。
  - `tail.csv`：按 38 组配置汇总尾窗起始步 `first_iteration`、检查点数 `checkpoints`、末次收益 `reward`、`feasible`、`final_inner_gap` 及各项预算偏差的峰峰值与最大正超额（`*_peak_to_peak`、`*_max_excess`）。
  - `spectrum.csv`：记录 52 行平衡点局部谱分析结果（含退火族的 `frozen_step`），涵盖平衡点温度/收益/价格、对偶曲率极值（`dual_curvature_min/max`）、稳定性分类（`stability`、`unit_tolerance`）、联合与策略块谱半径（`spectral_radius`、`policy_radius`）、投影方向分支区间（`projection`、`branch_radius_min/max`）以及平衡点一步残差、互补残差与精确内层有限差分复核误差（`fd_hessian_error`、`fd_radius_error`）。
