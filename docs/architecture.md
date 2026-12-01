# 代码架构与数据流说明

本文档面向开发者与实验复现/分析人员，说明 `CMDP-Dual-Opt` 的目录分层、核心模块职责、关键数据结构、实验管线与输出产物 Schema。参数默认值见[假设、口径与默认值规范](assumptions_and_defaults.md)。

---

## 一、仓库目录与职责分层

```text
CMDP-Dual-Opt/
├── src/icu_sepsis_cmdp/        # 可复用核心库（零 CLI 耦合，受 pyright 类型检查覆盖）
│   ├── env_loader.py           # 数据校验、安全动作集构建、递归吸收性审计 -> Model
│   ├── mdp_ops.py              # 精确 Bellman 评估、占有测度、轨迹 KL、LP/EXP 固定价格对偶
│   ├── plotting.py             # 四套实验图表渲染（临床基准 / Pareto / 轨迹对照 / KL 前沿）
│   └── solvers/                # 精确基准求解器与手写迭代算法（统一返回 SolverResult/ExpResult）
├── experiments/                # 可复现实验 CLI 入口与通用批处理/归档工具
├── tests/                      # 基于合成 MDP 的 48 项单元测试（无需真实数据）
├── data/                       # 本地官方 ICU-Sepsis CSV 表（Git 忽略；含 extras/）
├── results/                    # 实验运行默认输出目录（Git 忽略）
└── docs/                       # 项目文档与图表快照（docs/figures/）
```

---

## 二、模块依赖与数据流

```mermaid
flowchart LR
    DATA["data/*.csv & extras/"] --> LOADER["env_loader.py<br/>load_model() -> Model"]
    LOADER --> OPS["mdp_ops.py<br/>evaluate / trajectory_kl /<br/>fixed_price_dual / trajectory_kl_dual"]
    LOADER --> SOLVERS["solvers/<br/>lp_exact · exp_cone_solver<br/>pd_pg · npg_pd · alm_npg · admm_lp<br/>npg_pd_exp · admm_exp"]
    OPS --> SOLVERS

    SOLVERS --> EXP["experiments/<br/>data_audit · benchmark (clinical/trajectory)<br/>exp_reference · kl_frontier<br/>pareto_scan · sensitivity"]
    OPS --> EXP
    EXP --> OUT["results/<br/>CSV · JSON · NPZ"]
    OUT --> PLOT["plotting.py"]
    EXP --> PLOT
    PLOT --> FIG["results/*.png &<br/>docs/figures/*.png"]
```

---

## 三、核心包 `src/icu_sepsis_cmdp/` 详解

### 1. 环境加载与模型对象（`env_loader.py`）
- `load_model(data_dir, gamma, tau_hard, tau_sofa, w_vp, w_iv) -> Model`：读取官方 `metadata.json` 与 6 张 CSV/TXT 表，校验转移概率/奖励/终态哨兵规则，按 `tau_hard` 构造安全边并执行 `_absorption_layers` 递归吸收性验证，同时评估原始医生指标（`raw_metrics`）并写入完整 `audit` 字典。
- `Model` 数据类字段：`n`、`states`、`actions`、`edge_transition`（CSR $M\times N$）、`B`（CSC $N\times M$）、`r`、 `C`（$2\times M$）、`d0`、`gamma`、`expert`、`raw_metrics`、`audit`。
- 辅助函数：`action_levels(actions)` 解码 `(IV, VP)` 剂量等级；`clinical_features(data_dir, n)` 读取 SOFA 与聚类中心血压/乳酸 z 值。

### 2. MDP 核心算子（`mdp_ops.py`）
- `evaluate(model, policy, *, with_kl=False) -> Evaluation`：单次 LU 分解同时求状态价值、伴随访问测度、动作价值及可选未来路径 KL 价值 `kl_value`；$N \le 1024$ 用稠密列主序 LU，更大规模切换稀疏 `splu`。
- `recover_policy(model, mu)`：边占有测度归一化恢复策略，零访问状态回退至 `model.expert`。
- `finite_kl_support(model)`：计算从 `d0 > 0` 出发沿 `expert > 0` 边的可达状态与边掩码。
- `trajectory_kl(model, mu)`：基于 `scipy.special.rel_entr` 计算无折扣轨迹 KL（nat/病程）。
- `fixed_price_dual(model, budgets, prices, edges=None, *, tol=1e-12)`：带热启动的 Howard 策略迭代，返回 `(g, warm_edges, residual)`。
- `trajectory_kl_dual(model, budgets, prices, *, tol=1e-12) -> TrajectoryDual`：正则化牛顿策略迭代，返回 `objective`、`value`、`policy`、`budget_slack`、`bellman_residual`。
- `state_softmax` 与 `active_action_counts`：数值稳定逐状态 Softmax 及按 `OCCUPANCY_THRESHOLD` 统计有效动作数。

### 3. 求解器子包（`solvers/`）

| 模块 | 职责 |
|---|---|
| `common.py` | 公共输出类 `SolverResult`（含 `policy`, `edge_occupancy`, `budget_multipliers`, `trace`, `status`, `diagnostics`, `average_*`, `tail_*`, `flow_dual`, `checkpoints`）及参数校验、投影乘子、轨迹行构造 |
| `exp_common.py` | 轨迹 KL 公共校验、`REFERENCE_TOL`、策略三预算重评 `policy_metrics` 与零半径解析分支 `zero_radius` |
| `policy_run.py` | `PolicyRun` 状态机：统一管理策略空间迭代器的 logit 推进、精确评估、前缀和占有测度平均（`avg`/`tail`）、里程碑策略快照以及 `init_s`/`core_s`/`diagnostic_s` 双轨计时 |
| `lp_exact.py` | HiGHS 对偶单纯形 LP、独立显式对偶验证与 `action_caps` 条件概率上限 |
| `exp_cone_solver.py` | Clarabel 指数锥求解器（返回继承自 `SolverResult` 的 `ExpResult`，附加 `certificate_arrays`）、`slater_witness` 与 `refine_prices` |
| `exp_projection.py` | 批量向量化三维指数锥欧氏投影 `project_exp_cone`（分区解析 + 一维牛顿法） |
| `pd_pg.py` / `npg_pd.py` / `alm_npg.py` / `admm_lp.py` | 双临床预算 LP 线的 4 个手写迭代求解器 |
| `npg_pd_exp.py` / `admm_exp.py` | 轨迹 KL 三预算 EXP 线的 2 个手写迭代求解器 |

### 4. 绘图层（`plotting.py`）
提供四个顶层绘图入口，统一 160 DPI 白底输出：
- `plot_benchmark`：临床基准四图（`convergence.png`、`budget_deviations.png`、`dual_phase.png`、`duality_gap.png`）。
- `plot_pareto`：双预算 3D 存活率曲面与 2D 等高线叠加基线坐标（`pareto.png`）。
- `plot_exp_benchmark`：LP vs EXP 末次迭代对照三图（`budget_deviations.png`、`duality_gap.png`、`multipliers.png`）。
- `plot_kl_frontier`：轨迹 KL 前沿肘点图与状态 187/648 动作分配图（`frontier.png`、`state_actions.png`）。

---

## 四、实验管线 `experiments/` 与产物 Schema

### 1. 模块分工

| 模块 | 类型 | 职责 |
|---|---|---|
| `cli.py` / `files.py` / `baselines.py` | 共享工具 | 通用模型 CLI 参数与运行元数据、CSV/JSON 读写、4 组临床基线与单预算点 LP 封装 |
| `benchmark_trace.py` | 共享工具 | 将 LP 与 EXP 检查点统一转换为 32 列 `trace.csv` 格式（兼顾旧轨迹兼容读取） |
| `benchmark_methods.py` / `benchmark_runs.py` | 共享工具 | 临床基准算法配置、ADMM 6 点罚参数扫描、条件平台复查、重复运行中位数计时与最优可行 NPG 归档 |
| `data_audit.py` | CLI 入口 | 审计模型并输出 `audit.json`、`baselines.csv`、`budget_probe.csv` |
| `benchmark.py` | CLI 分派器 | 提供 `clinical`（委托 `clinical_benchmark.py`）和 `trajectory`（委托 `trajectory_benchmark.py`）两个子命令 |
| `exp_reference.py` | CLI 入口 | 在单预算点对比安全医生、LP 与 EXP，输出完整证书 `exp_reference.json` / `.npz` |
| `kl_frontier.py` | CLI 入口 | 扫描 18 个 KL 半径、识别肘点并求解状态 187/648 三个局部限幅 LP |
| `pareto_scan.py` | CLI 入口 | 多进程（`--jobs`）扫描 49 个临床预算点、校验单调性并绘图 |
| `sensitivity.py` | CLI 入口 | 提取混合状态生理画像并扫描安全阈值与剂量权重敏感性 |

### 2. 核心输出文件 Schema

- **统一轨迹表 `trace.csv`**（`results/trace.csv` 与 `results/trajectory_benchmark/trace.csv` 共用同一 32 列表头）：
  - 标识列：`problem`（`LP`/`EXP`）、`method`、`variant`（`last`/`avg`/`tail`）、`iteration`（外层步数）、`updates`（实际策略/投影更新次数）、`evaluations`。
  - 指标列：`reward`、`reward_error`（策略收益减参考最优收益）、`cost1`、`cost2`、`trajectory_kl`、`violation1`、`violation2`、`violation_kl`、`feasible`（全部适用预算偏差 $\le 10^{-8}$）。
  - 对偶与残差列：`lambda1`、`lambda2`、`tau`（算法原始估计）、`dual_lambda1`、`dual_lambda2`、`dual_tau`（求对偶上界所用的非负投影价格）、`dual_value`、`duality_gap`、`dual_suboptimality`、`bellman_residual`、`rho`、`primal_residual`、`dual_residual`。
  - 计时列：`elapsed_s`、`init_s`、`core_s`、`diagnostic_s`（不适用字段留空）。
- **基准摘要 `benchmark.json`**：
  - `clinical`：保存运行配置、单次模型加载与矩阵构造耗时、LP 原/对偶验证证书、各方法三次重复的逐次与中位数耗时，以及 `best_feasible_npg` 最佳可行检查点元数据。
  - `trajectory`：保存 LP/EXP 参考解、各方法 `last`/`avg`/`tail` 终点重评及 `final_window`（最后 10% 已记录检查点的最大超额与峰峰值）。
- **策略归档 `policies.npz`**：始终包含安全边索引 `states`、`actions` 与各方法终点策略；临床基准若存在可行 NPG 检查点则额外写入 `best_feasible_npg`。
- **EXP 证书 `exp_reference.json` 与 `exp_reference.npz`**：
  - JSON 含 `safe_expert`、`lp`、`exp`（内嵌 `kkt` 与 `bellman` 证书）及 `slater` 严格可行报告；无穷偏离序列化为 `"Infinity"`，零半径乘子与证书为 `null`。
  - NPZ 仅在验收通过时保存 `policy` 与 `edge_occupancy`；同时以 `reachable_states`、`support_edges` 映射紧凑锥数组 `cone_mu`、`cone_t`、`cone_nu`、`cone_dual`（按 `(u, v, w)` 排列）、`cone_flow_dual`、`cone_marginal_dual`，并附全模型索引的 `bellman_value`、`bellman_policy` 以及 `slater_occupancy`、`slater_t`。

---

## 五、测试体系 `tests/`

全部 48 项测试均构建小型解析/合成 MDP 运行，**不依赖本地 ICU-Sepsis 数据表**：

| 测试文件 | 覆盖范围 |
|---|---|
| `tests/test_cmdp.py` | 环境校验、精确策略评估、LP 原/对偶一致性、PD-PG / NPG-PD / ALM-NPG / ADMM-LP 的正确性与边界处理 |
| `tests/test_benchmark_trace.py` | `benchmark clinical` 命令行端到端记录（外层/内层步数映射）及历史轨迹格式兼容读取 |
| `tests/test_exp_reference.py` | 轨迹 KL 加权定义、二元解析边界与乘子、不可达状态与零先验保护、Soft-Bellman 梯度检验、Slater 严格见证与命令行归档 |
| `tests/test_exp_methods.py` | 三维指数锥投影 Moreau 正交分解验证、EXP NPG-PD 与 ADMM-EXP 活性边界收敛、约化仿射投影与稠密等式一致性、`benchmark trajectory` 归档 |
| `tests/test_kl_frontier.py` | 局部条件概率限幅 `action_caps` 对偶校验、KL 前沿网格加密与局部/全局定价分离、Bellman 价格精修回归 |
