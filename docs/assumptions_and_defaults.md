# 模型假设、口径约定与默认参数规范

本文档集中记录 `CMDP-Dual-Opt` 的建模假设、临床解释边界、数据编码、数学符号与代码字段映射、默认超参数及数值验收容差。参数与数值沿用现有实验报告；理论解释与数值验收应区分。

---

## 一、核心建模假设与解释边界

1. **固定表格转移模型**：所有策略评估与优化均在官方发布的 `ICU-Sepsis` 表格转移矩阵上进行精确线性代数计算。报告中的模型存活率差异衡量**固定模型下的策略表现**，不包含状态聚类误差、转移估计方差或患者层面的统计置信区间，不直接等同于临床因果疗效。
2. **无折扣吸收随机最短路（SSP）**：默认折扣因子 $\gamma = 1$，每一步代表 **4 小时**临床决策窗口。每次构建模型（含敏感性扫描中的新配置）时通过递归剔除验证安全动作图不存在封闭瞬态子集（实测 2 轮即可全部消除），确保任意安全平稳策略都在有限期望步数内吸收。
3. **人群期望预算 vs 个体轨迹**：两项临床代理预算和轨迹 KL 预算约束按初始状态分布加权的人群期望累计值，不限制每条患者轨迹或每一状态的最大风险/偏离。SOFA 依据聚类状态均值而非个体阈值；剂量暴露不是毒性事件。死亡和存活均终止计数，提前死亡可能降低累计代价，故还需检查病程长度、结局分层和亚群风险。实际累计时长/步数的解释仅在无折扣情形成立。
4. **原始医生 vs 安全医生口径**：
   - **原始医生（Raw expert）**：按官方发布的全动作转移表评估；官方表对非容许动作以该状态容许动作的平均转移进行填充。仅在请求审计或生成 Pareto 基线时求解全动作医生的访问量。按该访问量加权，其决策有 **12.10%** 的概率质量落在安全动作集之外。
   - **安全医生（Safe expert, $\pi_0$）**：将医生策略限制在安全动作集 $\mathcal A_{\mathrm{safe}}(s)$ 内后逐状态重新归一化（若安全集上原医生质量为零，则退回容许集中概率最大的动作并赋予概率 1）。所有优化基准与预算比例均以安全医生为参照。这里“安全”仅指官方容许与行为统计支持，不构成临床安全保证。
5. **不可达状态回退规则**：由占有测度恢复策略时，若某状态边缘访问量 $\nu(s) = 0$，策略回退至安全医生 $\pi_0(\cdot \mid s)$。
6. **轨迹 KL 定义域假设**：轨迹 KL 仅在无折扣情形（$\gamma=1$）下定义；EXP 在从 $d_0$ 出发沿正先验边可达的支撑集上建模，零温度时亦不放开该支撑。零 KL 唯一确定轨迹分布及占有测度，而非不可达状态的策略。
7. **局部概率上限约束语义**：`action_caps` 通过 $\mu(s,a)\le p\sum_b\mu(s,b)$ 约束实际访问状态的条件概率；零访问状态不受该线性不等式限制，回退策略未必满足概率上限。

---

## 二、数据编码与符号映射

### 1. 状态与动作编码

| 实体 | 约定 / 编码公式 | 数据来源 |
|---|---|---|
| 瞬态生理状态 | $s \in \{0, 1, \dots, 712\}$（$N = 713$） | `transitionFunction.csv` 前 $N$ 行、`initialStateDistribution.csv` |
| 死亡 / 存活 / 吸收哨兵 | $s_{\text{dead}} = 713$、$s_{\text{alive}} = 714$、$s_{\text{abs}} = 715$ | 仅到达 714 时获单位奖励 1，713/714 之后必转入 715 |
| 动作 $5\times 5$ 剂量网格 | $a \in \{0,\dots,24\}$；输液等级 $i_{\mathrm{IV}} = \lfloor a / 5 \rfloor$，升压药等级 $i_{\mathrm{VP}} = a \bmod 5$ | [官方 `create_rl_table.py`](https://github.com/icu-sepsis/icu-sepsis/blob/main/packages/icu_sepsis_helpers/icu_sepsis_helpers/mdp_creation/create_rl_table.py#L106-L108) |
| 高剂量暴露判定 | $i_{\mathrm{VP}} \ge 3$ 记权重 $w_{\mathrm{VP}}$，$i_{\mathrm{IV}} \ge 3$ 记权重 $w_{\mathrm{IV}}$，两者可叠加 | `data/model.py` |
| 状态临床画像特征 | SOFA 取状态样本平均原始评分；平均动脉压 z 值取 `stateClusterCenters.csv` 第 9 列，动脉乳酸 z 值取第 30 列（0-based） | `extras/sofaScores.csv`、`extras/stateClusterCenters.csv` |

### 2. 数学符号、Python 字段与实验列名对照

| 数学符号 | Python 属性 / 变量 | 实验 CSV / JSON 字段 | 含义与顺序 |
|---|---|---|---|
| $P_{\mathcal{E}}$ | `model.edge_transition` | — | 稀疏矩阵 $(M \times N)$，安全边到瞬态后继状态 |
| $B$ | `model.B` | — | 流量守恒矩阵 $(N \times M)$，$I_{\text{inc}} - \gamma P_{\mathcal{E}}^\top$ |
| $r,\ C$ | `model.r`、`model.C` | — | 即时存活奖励 $(M,)$；代价矩阵 $(2, M)$，行序为 `[SOFA, dose]` |
| $\mu^\pi,\ \nu^\pi$ | `ev.edge_occupancy`、`ev.state_occupancy` | `edge_occupancy` | 各安全边、各瞬态状态的期望（折扣）访问次数 |
| $J_R^\pi,\ (J_1^\pi, J_2^\pi)$ | `ev.reward_return`、`ev.cost_returns` | `reward`、`cost1`、`cost2` | 存活收益；SOFA 高危步数、加权高剂量步数 |
| $J_{\mathrm{KL}}(\pi)$ | `trajectory_kl(model, mu)` | `trajectory_kl` | 相对安全医生的全病程轨迹 KL（单位：nat/病程） |
| $V_R^\pi,\ V_i^\pi,\ V_{\mathrm{KL}}^\pi,\ V_{\mathrm{ent}}^\pi$ | `ev.reward_value`、`ev.cost_values`、`ev.kl_value`、`ev.entropy_value` | — | 状态价值函数（状态轴在最后一维）；后两项为可选未来路径 KL / 累计策略熵价值 |
| $Q_R^\pi,\ Q_i^\pi$ | `ev.reward_q`、`ev.cost_q` | — | 动作价值函数（安全边轴在最后一维） |
| $V,\ (\lambda_1, \lambda_2, \tau)$ | `res.flow_dual`、`res.budget_multipliers` | `lambda1`、`lambda2`、`tau` | 流量对偶变量；原预算单位下的 SOFA、剂量、KL 影子价格 |
| $\bar\mu^{(K)},\ \bar\mu_{\mathrm{tail}}^{(K)}$ | `res.solutions["avg"].edge_occupancy`、`res.solutions["tail"].edge_occupancy` | `variant=avg / tail` | NPG 全程平均与后半程尾平均占有测度 |
| $J_i^\pi - d_i$ | — | `violation1`、`violation2`、`violation_kl` / `budget_deviations` | 预算有符号偏差（正数表示超支） |
| $g(\lambda)-J_R^\pi$ | — | `duality_gap` | 固定价格 Bellman 对偶值的数值近似减策略收益（保留符号）；非无误差的严格上界 |

> 策略、动作价值与边占有测度均按安全边索引，条目 `i` 对应 `(model.states[i], model.actions[i])`。

轨迹表中 `dual_lambda1`、`dual_lambda2`、`dual_tau` 是将当前乘子投影到非负域后的认证价格。`reward_error` 和 `dual_suboptimality` 分别用策略收益和 `dual_value` 减去同一参考收益。`exp-race` 使用该半径下首个末点通过验收的方法作为参考，无通过者时这两列留空。`reference` 在 `lp.budget_deviations` 中也列出相对 KL 预算的偏差，评估双预算 LP 的可行性时只看前两项。

---

## 三、默认参数配置总表

### 1. 模型与实验预算默认值

模型选项位于子命令之前，输出目录及其余实验选项位于子命令之后。自定义前沿目标用 `--target-a STATE ACTION` 与 `--target-b STATE ACTION`，每个自定义扫描半径用一次 `--radii`。`frontier` 允许零半径并始终补入 0 和 1 nat。`exp-race` 只接受正半径，按输入顺序去重。

| 参数 | CLI 选项 | 默认值 | 说明 |
|---|---|---|---|
| 数据目录 / 输出目录 | `--data-dir` / `--out-dir` | `data` / `results` | `trajectory`、`frontier`、`stability`、`exp-race` 分别默认写入 `results/` 下的 `trajectory_benchmark/`、`kl_frontier/`、`stability/`、`exp_race/`。等评估模式在指定输出目录下追加 `equal_evaluations/` |
| 折扣因子 $\gamma$ | `--gamma` | `1.0` | 无折扣吸收模型；轨迹 KL 实验强制要求 `1.0` |
| 安全动作频率阈值 $\tau_{\text{hard}}$ | `--tau-hard` | `0.01` | 默认保留 2,238 对安全边（与官方全部容许对一致） |
| 高危 SOFA 阈值 $\tau_{\text{sofa}}$ | `--tau-sofa` | `10.0` | 默认识别 90 个高危瞬态状态 |
| 剂量暴露权重 $(w_{\mathrm{VP}}, w_{\mathrm{IV}})$ | `--w-vp` / `--w-iv` | `1.0` / `0.5` | 升压药等级 $\ge 3$ 权重 1.0，输液等级 $\ge 3$ 权重 0.5 |
| 主临床预算比例 | `--budget-factor` | `0.9` | 安全医生代价的 90%：`(0.6606876701, 1.7560606641)` |
| 默认轨迹 KL 预算 $d_{\mathrm{KL}}$ | `--kl-budget` | `1.0` | 单位：nat/病程 |

### 2. 各扫描实验固定网格

| 实验子命令（`python -m experiments`） | 默认扫描范围 |
|---|---|
| `audit`（`experiments/audit.py`） | 预算比例探查 `(0.80, 0.85, 0.90, 0.95, 1.00)` |
| `pareto`（`experiments/pareto.py`） | 双预算比例网格 `0.60, 0.70, ..., 1.20`（$7 \times 7 = 49$ 点） |
| `sensitivity`（`experiments/sensitivity.py`） | 阈值 $\tau_{\text{hard}} \in \{0.01, 0.02, 0.05, 0.10\}$（固定预算与当组 90% 双口径）；权重 $(w_{\mathrm{VP}}, w_{\mathrm{IV}}) \in \{(1, 0), (1, 0.5), (1, 1)\}$ |
| `frontier`（`experiments/frontier.py`） | 初始 14 半径 `(0, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 6, 8, 10, 12)` + 肘点两侧加密 `(3, 5)` + 最小饱和半径与其 1.1 倍（默认共 18 点，无有限饱和半径时跳过这两点）；局部限幅默认目标 `(187, 20)` 与 `(648, 1)` |
| `exp-race`（`experiments/exp_race.py`） | 0.05、0.1、1、3、4、12 nat/病程，每个半径冷启动五种求解器 |
| `stability`（`experiments/stability.py`） | 6 类方法族（`lp`、`entropy`、`annealed`、`fixed_kl`、`exact_kl`、`exp`）基准与适用步长/温度单因素 `0.5× / 2×` 扫描（共 38 组配置）；退火族在 `0`、`iterations // 2`、`iterations - 1` 三个冻结点计算局部谱（共 52 行） |

### 3. 求解器默认超参数（库函数默认 vs 基准实验设置）

| 求解器 | 库函数默认值 | `clinical` 基准配置 | `trajectory` 基准配置 |
|---|---|---|---|
| `lp.solve_pd_pg` | `max_iter=500, log_every=1, eta=1.0, dual_step=0.02` | `max_iter=min(600, iterations), eta=1.0, dual_step=0.02, log_every=50` | — |
| `lp.solve_npg_pd` | `max_iter=500, log_every=1, eta=0.5, dual_step=0.02, normalize=False` | 原尺度与归一化两组：`max_iter=5000, eta=0.5, dual_step=0.02, log_every=50` | 原尺度：`max_iter=5000, eta=0.5, dual_step=0.02, log_every=50` |
| `lp.solve_optimistic_npg_pd` | `max_iter=500, log_every=1, eta=0.5, dual_step=0.02, normalize=False` | 等评估模式：2,500 轮预测–校正，原尺度与归一化各一组 | — |
| `lp.solve_alm_npg` | `max_iter=100, log_every=1, eta=0.5, rho=0.2, inner_steps=5, normalize=False` | 原尺度与归一化两组：`outer=ceil(5000/5)=1000, inner_steps=5, eta=0.5, rho=0.2` | — |
| `lp.solve_admm` | `max_iter=5000, log_every=50, rho=1.0, tol=1e-6, alpha=1.0, adaptive=False` | 四组对照：`max_iter=20000, tol=1e-9, log_every=50`，分别取 `(\rho,\alpha,\text{adaptive})=(1,1,\text{F}), (1,1.6,\text{F}), (1,1.6,\text{T}), (4,1,\text{F})` | `max_iter=20000, rho=1.0, alpha=1.0, tol=1e-9, log_every=50` |
| `lp.solve_regularized` | `tau` 必填；`entropy=False, anneal=False, exact_inner=False, eta=0.5, dual_step=0.02, max_iter=5000, log_every=50` | 等评估模式：固定/退火弱熵；机制对照见 §3.4 | — |
| `exp.solve_npg_pd` | `max_iter=5000, log_every=50, eta=0.5, dual_step=0.02, kl_step=0.02` | — | `max_iter=5000, eta=0.5, dual_step=0.02, kl_step=0.02, log_every=50` |
| `exp.solve_admm` | `max_iter=20000, log_every=50, rho=1.0, tol=1e-9, alpha=1.0` | — | `max_iter=20000, rho=1.0, alpha=1.0, tol=1e-9, log_every=50` |

> `clinical` 基准中，若归一化 NPG-PD 或 ALM-NPG 在 5,000 步与 LP 的收益差仍大于 0.1 个百分点且后 2,000 步进展小于 0.1 个百分点，会自动触发 `plateau_controls` 做步长/罚参数 $\times 0.5$、$\times 2.0$ 对照（默认数据上未触发）。

`clinical --evaluation-budget 5001` 在无折扣、正先验可达支撑上重算 LP，以相同安全医生策略和零乘子启动九组对照。计数包含一次初始化，外梯度每轮消耗两次，ALM 每轮消耗 `inner_steps` 次，其余每步一次。预算减一及 `--log-every` 均须是 2 和 `inner_steps` 的公倍数。末点始终记录。默认每 50 次评估记录一次，最后 11 个末次检查点计入尾窗。弱熵初温为 $10^{-3}$，退火沿用下节温度日程。所有证书均按原 LP 收益与价格离线计算。独立重评和证书计入诊断时间。

### 4. 末次迭代机制实验 `stability`

临床预算取安全医生代价的 90%，EXP 半径取 1 nat/病程，默认输出目录为 `results/stability`、并行度 `--jobs 1`（`loky` 后端且显式限制子进程 BLAS 单线程）。在可达正先验边集上重算 LP 和 EXP 参考解，以互补性精修后的 EXP 温度作为匹配的固定 KL 系数。基准步长为 $(\eta_\pi,\eta_\lambda,\eta_\tau)=(0.5,0.02,0.02)$，固定熵初温为 $10^{-3}$，退火周期常数 `ANNEAL_STEPS = 500`。对每种方法，将适用的单个步长或初温乘以 0.5 或 2，其余参数固定，共 38 组。精确内层的 `evaluations` 计入每轮 Soft-Bellman 策略评估和最终返回策略评估；离线计算证书和内层误差的开销另计。默认 5,000 步每 50 步记录一次（含第 0 步），尾窗比例 `TAIL_FRACTION = 0.1`（取末次策略最后 10% 的检查点，向上取整）。

### 5. EXP 统一精度对照 `exp-race`

`exp.solve_dual_second_order` 默认 `method="newton"`，另可选 `"lbfgsb"`。两种方法均从价格 `(0, 0, 0.1)` 起步，默认 `max_iter=200`。NPG-PD 与 ADMM 分别沿用 `trajectory` 的 5,000 与 20,000 步上限。二阶法每步、NPG-PD 与 ADMM 默认每 50 步及末点独立认证，Clarabel 认证返回的候选点。汇总表分别给出首次通过的检查点与末点，含核心时间、累计时间、三项有符号偏差和独立间隙。`accepted` 要求末次策略的 `max_excess` 和 `abs(duality_gap)` 均不超过 `1e-8`。`first_iteration`、`first_core_s` 和 `first_elapsed_s` 记录首次通过的位置和耗时，未通过时留空。重绘用 `exp-race --plot-only`。

## 四、数值容差与计时口径

| 检查 / 指标项 | 容差 / 常量 | 源码位置 |
|---|---|---|
| 原始数据转移概率 / 初始分布 / 医生策略归一化校验 | `1e-9` | `data/tables.py` |
| 策略动作概率和校验（`evaluate`） | `1e-10` | `core/evaluation.py` |
| 占有测度有效动作支撑统计阈值 | `OCCUPANCY_THRESHOLD = 1e-9` | `core/evaluation.py` |
| HiGHS 双单纯形原始与对偶可行性容差（含相对内部 LP） | `1e-9` | `solvers/lp/exact.py` |
| Clarabel 绝对间隙、相对间隙与可行性容差（`qdldl`） | `1e-9` | `solvers/exp/cone_exact.py` |
| Clarabel 最小可行/饱和 KL 半径及有限支撑 LP 容差（`qdldl`） | `1e-10` | `solvers/exp/radii.py` |
| 相对内部 LP 原对偶见证与 0/1 指示量验收容差 | `FACE_INDICATOR_TOL = 1e-8` | `solvers/exp/radii.py` |
| LP 与 EXP 参考解、Slater 与最小可行/饱和半径验收容差（流残差/预算/KKT/Bellman 间隙） | `REFERENCE_TOL = 1e-8` | `solvers/base.py` |
| 基准检查点预算可行判定容差（`feasible`） | `FEASIBILITY_TOL = 1e-8` | `solvers/trace.py` |
| 固定价格 Bellman / Soft-Bellman 策略迭代残差容差 | `tol = 1e-12`（最多 1,000 步） | `core/duals.py` |
| Bellman 互补价格精修 `least_squares` 容差 | `xtol = ftol = gtol = 1e-13`（最多 100 次求值） | `solvers/exp/certificates.py` |
| 一维牛顿三维指数锥投影相对收敛容差 | `2e-14`（最多 80 步） | `solvers/exp/projection.py` |
| 局部谱近单位圆数值分类容差 / 精确内层有限差分复核容差 | `band = max(1e-8, fd_radius_error)` / 相对容差 `1e-6` | `analysis/stability.py` |
| 计时环境与汇总口径 | `OPENBLAS_NUM_THREADS=1`；`clinical` 默认串行重复 `3` 次，各时间列（`init_s`、`core_s`、`diagnostic_s`、`elapsed_s`）独立取中位数 | `experiments/clinical.py` |

**容差解释**：`feasible` 表示数值验收通过，不等同于精确数学可行。ADMM 残差停机、恢复策略预算验收与最优性验收为不同判据。独立中位数之和也不必等于总耗时中位数。

精确 LP 将约束组装记入 `init_s`，原问题的 SciPy `linprog` 调用墙钟时间记入 `core_s`，独立对偶建模与求解、KKT 复算和策略恢复计入 `diagnostic_s`。历史 CVXPY 版将编译时间计入初始化。EXP 继续按 Clarabel 报告的求解耗时计算核心时间。

`clinical` 和 `trajectory` 将求解器初始化记入 `init_s`，将算法更新记入 `core_s`。两者的 `diagnostic_s` 与 `elapsed_s` 均计入检查点后的 Bellman 认证（含有限 KL 支撑构造）和已保存策略的独立重评。#12 之前的 `trajectory` 轨迹只计求解器内部耗时。临床结构指标复用同一次独立重评。运行配置在 `benchmark.json` 中记录软件版本，确定性表格求解的 `random_seed` 为 `null`。
