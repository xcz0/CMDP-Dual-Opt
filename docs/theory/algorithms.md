# 求解算法设计

本文说明如何计算参考解、更新策略与价格、恢复可评估策略，并分析平衡点附近的动力学。原始问题和对偶符号见[数学建模](math_modeling.md)，步长、迭代上限与验收阈值见[实验口径与默认参数](../assumptions_and_defaults.md)。

---

## 一、算法体系总览

| 类别 | 算法名称 | 问题 | 优化空间 | 核心数学机制 | 源码模块 |
|---|---|---|---|---|---|
| **精确基准** | HiGHS LP | LP | 占有测度 $\mu$ | SciPy `linprog`（HiGHS 对偶单纯形）+ 独立显式对偶验证 + 可选局部动作限幅 | `solvers/lp/exact.py` |
| **精确基准** | Clarabel EXP | EXP | $(\mu, \nu, t)$ | CVXPY 向量化 `ExpCone` 建模（Clarabel 内点法后端）+ Phase-I Slater 见证 + KKT/Bellman 复算、价格精修及最小可行/饱和半径精确求解 | `solvers/exp/cone_exact.py`、`certificates.py`、`radii.py` |
| **LP 手写迭代** | PD-PG | LP | 策略参数 $\theta$ | Softmax 精确策略梯度 + 投影对偶下降 | `solvers/lp/policy.py` 的 `solve_pd_pg` |
| **LP 手写迭代** | 乐观 NPG-PD | LP | 策略与两项价格 | 策略 KL 镜面步与价格投影的外梯度预测–校正 | `solvers/lp/policy.py` 的 `solve_optimistic_npg_pd` |
| **LP 手写迭代** | NPG-PD | LP | 策略空间 $\pi$ | 逐状态 KL 镜面上升（乘法权重）+ 投影对偶下降 + 均匀/尾平均与预算归一化 | `solvers/lp/policy.py` 的 `solve_npg_pd` |
| **LP 手写迭代** | ALM-NPG | LP | 策略空间 $\pi$ | Rockafellar-Wets 不等式增广拉格朗日 + 动态有效乘子 NPG 内循环 | `solvers/lp/policy.py` 的 `solve_alm_npg` |
| **LP 手写迭代** | ADMM-LP | LP | 占有测度 $\mu$ | 变量分裂 + 预缓存 $AA^\top$ Cholesky 分解 + 可选超松弛与自适应 $\rho$ | `solvers/lp/admm.py` |
| **EXP 手写迭代** | NPG-PD-EXP | EXP | 策略空间 $\pi$ | 正则化性能差引理 + 复合镜面上升几何平均更新 + 三项乘子的投影对偶下降 | `solvers/exp/policy.py`、`solvers/policy_runner.py` |
| **EXP 手写迭代** | ADMM-EXP | EXP | 锥三元组 $(-t, \mu, z)$ | 消元约化稀疏 LU 仿射投影 + 向量化一维牛顿三维指数锥欧氏投影 | `solvers/exp/admm.py`、`solvers/exp/projection.py` |
| **EXP 对偶二阶法** | L-BFGS-B / 投影阻尼牛顿 | EXP | 三维价格 | 热启动 Soft-Bellman 精确梯度，拟牛顿近似或解析 Hessian 与 Armijo 回溯 | `solvers/exp/dual_second_order.py` |
| **机制对照** | Regularized NPG-PD | LP（同支撑正则化） | 策略空间 $\pi$ | 可达正先验支撑上的固定/退火累计熵、固定 KL 单步复合镜面上升与精确 Soft-Bellman 内层 | `solvers/lp/regularized.py`、`solvers/policy_runner.py` |

---

## 二、公共基础算子

### 1. 精确策略评估（Exact Policy Evaluation）

给定安全策略 $\pi$，组装状态转移矩阵 $(P_\pi)_{s, s'} = \sum_{a \in \mathcal{A}_{\text{safe}}(s)} \pi(a \mid s) P_{\mathcal{E}}[(s, a), s']$ 以及状态期望信号 $r_\pi, c_{i,\pi} \in \mathbb{R}^N$（EXP 模式下额外组装逐状态单步 KL 向量 $k_\pi(s) = D_{\mathrm{KL}}(\pi(\cdot \mid s) \Vert \pi_0(\cdot \mid s))$）：

$$(I - \gamma P_\pi) V_R^\pi = r_\pi, \qquad (I - \gamma P_\pi) V_i^\pi = c_{i,\pi}, \qquad (I - \gamma P_\pi^\top) \nu^\pi = d_0$$

对同一矩阵做**单次 LU 分解**同时求解原方程（价值函数）与转置伴随方程（状态访问测度 $\nu^\pi$），再一步稀疏矩阵乘得到动作价值 $Q_R^\pi, Q_i^\pi$ 与全局指标 $J_R^\pi = d_0^\top V_R^\pi$、$J_i^\pi = d_0^\top V_i^\pi$。实现中在 $N \le 1024$ 时采用列主序稠密 LU（避免稀疏填充开销），更大状态空间自动回退至稀疏 `splu`。

### 2. 占有测度全程平均与尾平均

对提供平均策略的 NPG 类算法，在第 $K > 0$ 步记录检查点时，取 $h = \lfloor K / 2 \rfloor$，利用更新后的边占有测度 $\mu^{\pi^{(k)}}$ 维护前缀和，定义全程平均与尾平均占有测度：

$$\bar\mu^{(K)} = \frac{1}{K}\sum_{k=1}^K \mu^{\pi^{(k)}}, \qquad \bar\mu_{\mathrm{tail}}^{(K)} = \frac{1}{K - h}\sum_{k=h+1}^K \mu^{\pi^{(k)}}$$

第 0 步两个平均均取初始策略占有测度。通过边缘归一化 $\bar\pi(a \mid s) = \bar\mu(s, a)/\bar\nu(s)$（零访问状态回退至 $\pi_0$）恢复对应平均策略。

### 3. 价格更新与预算无量纲化

这里的原问题最大化收益，对偶问题最小化价格函数。给定策略时，拉格朗日函数对价格的梯度是预算余量 $d-J_C^\pi$。因此投影下降沿超额 $J_C^\pi-d$ 更新价格，超支时提高相应价格。若策略是当前价格下的内层最优解，该余量就是对偶函数的一个次梯度。

当 `normalize=True`（且 $d_i > 0$）时，LP 线的 NPG-PD、乐观 NPG-PD 与 ALM-NPG 将代价按预算缩放为 $\tilde c_i = c_i / d_i$（对应单位预算 1），在缩放空间更新内部乘子 $\hat\lambda_i$，而计算复合动作价值和对外记录轨迹时始终换回原预算单位 $\lambda_i = \hat\lambda_i / d_i$。

### 4. 固定价格对偶求值

- **LP 对偶固定价格求值**：给定非负价格 $\lambda$，使用带稳定平局打破与热启动的 Howard 策略迭代求解复合奖励的最优状态价值，直到 Bellman 残差不超过指定容差。
- **EXP 对偶固定价格求值**：在可达正先验支撑上求解 Soft-Bellman 不动点。$\tau>0$ 时以 $\max_a Q$ 中心化并用 log1p/expm1 保证大温度数值精度；每步求解 $(I-P_{\pi_{\mathrm{greedy}}})\Delta V=T(V)-V$，等价于正则化策略迭代。$\tau=0$ 时使用同一支撑上的硬最大。有限残差下返回的是对偶值的数值近似，严格上界需另做误差修正，见[数学建模](math_modeling.md)。

---

## 三、精确参考求解器

### 1. HiGHS 精确 LP（`solvers/lp/exact.py`）

- 调用 SciPy `linprog(method="highs-ds")` 最小化 $-r^\top\mu$，变量下界为零。临床预算行排在局部限幅行之前。没有临床预算时仍可单独传入 `action_caps`。
- 从 `x` 读取占有测度。因目标取负，$V$ 和不等式乘子分别取 `-eqlin.marginals` 与 `-ineqlin.marginals`。全部不等式参与 KKT 复算，返回的双临床价格只含预算对应的两项。简约代价直接取 `lower.marginals`，保留基变量的精确零值。
- `verify_dual=True` 时另建显式对偶 LP，用同一对偶单纯形方法独立求解。流量变量自由，预算和限幅乘子非负。检查负质量、流平衡、预算与限幅、对偶可行性、简约代价、互补松弛和目标间隙，残差超过参考解验收容差时返回 `inaccurate`。

### 2. Clarabel 精确指数锥规划（`solvers/exp/cone_exact.py`、`certificates.py`）

- 在可达正先验支撑上以 CVXPY 变量 $(\mu, t, \nu)$ 与向量化 `cp.constraints.ExpCone(-t, mu, R @ nu)` 声明式构造指数锥规划，指定 `cp.CLARABEL` 后端（`qdldl` 直接线性求解器）求解并直接从约束对象提取结构化对偶变量 `ConicSolution`。
- 主问题、Phase-I 与边界半径共用支撑图构造、流量和边缘等式及显式锥。保留逐边 $t$ 和锥乘子，便于独立复核驻点与互补性。`cp.rel_entr` 将这些变量置于内部锥规约中。单次调用独立建模，不缓存跨半径的 `cp.Parameter` 或 DPP 编译结果。
- **验收与双重证书**：正半径解必须返回 `optimal`，并按参考解容差核查负质量、流残差、独立策略重评预算超额、锥 KKT（驻点/原始锥/对偶锥/逐边互补/预算互补）以及独立 Soft-Bellman 对偶间隙。数值不准确或残差超限时标记为 `inaccurate`。缺少必要的锥证书时返回 `failed`。`infeasible_inaccurate` 不能证明不可行。求解器抛出的异常直接传播。
- **Phase-I Slater 见证**：引入自由共同余量 $\delta$，将三项预算右端收紧为 $d_i-\delta\max(1,|d_i|)$ 并最大化 $\delta$。若取得正余量，将占有测度与安全医生按保留至少一半临床余量的比例 $\alpha$ 混合，确保全可达支撑严格正质量。由于医生 KL 为零，凸性保证混合不增加 KL；再为各 $t_e$ 分配总量小于剩余 KL 余量的正上境余量。数值见证应以独立重评核查。
- **Bellman 价格精修**：在极小 KL 半径（如 0.05、0.1 nat）内点法恢复策略出现微超额时，以锥乘子为初值，在三维非负乘子空间上用 scipy.optimize.least_squares 求解互补方程 $\min(\lambda_i,d_i-J_i(\pi_{\lambda,\tau}^\star))=0$（第三项以 $\tau$ 为乘子），再独立验收预算、Bellman 残差和间隙。正温度下的闭式策略适合该过程；零温度时可能需要在并列最优动作之间恢复满足预算的混合策略，不能保证任一贪心策略均可行。
- **最小可行 KL 半径与最小收益饱和半径（`solvers/exp/faces.py`、`solvers/exp/radii.py`）**：
  - `solve_min_kl` 先评估安全医生。若其满足临床预算，返回解析零半径。一般情形下，先求临床可行面的最大支撑，保留原先验权重，再在该面上最小化 $\sum_e t_e$。这也涵盖预算强制某些正先验动作占有量为零的情形。半径锥问题单独设置 Clarabel 容差，再按参考解标准验收策略重评、锥 KKT 和该面上的单位温度 Soft-Bellman 间隙。
  - `solve_saturation_kl` 以 HiGHS 对偶单纯形求原安全边 LP，复算原对偶可行性、目标间隙与互补性。基变量的界乘子直接读自单纯形结果。正简约代价强制边占有量为零，正预算乘子强制松弛量为零。将这些条件与有限 KL 支撑相交，再求最大支撑。独立 Clarabel 支撑 LP 提供收益上界；支撑临床不可行，或交集不可行且上界低于原 LP 收益时，报告 `no_finite_saturation`。无法判别的简约代价和 `infeasible_inaccurate` 等未认证状态保留为 `inaccurate`。
  - 两个问题共用一个相对内部 LP。设 $Ax=b,\ x\ge0$ 的坐标为候选边占有量和允许的预算松弛量，预算行先按二的幂缩放。令 $x=(z+h)/t$，在 $A(z+h)=bt,\ 0\le z\le1,\ h\ge0,\ t\ge1$ 下最大化 $\sum_i z_i$。对各可正坐标的可行见证取平均并放大 $t$，即可同时取得 $z_i=1$。复算原始见证及对偶 $y$：在保留坐标上 $A_i^\top y=0$，在强制零坐标上 $A_i^\top y\ge1$，且 $b^\top y=0$。用此结果剔除强制零边、标记恒紧预算。最优面维数按保留边数减去流量行与恒紧预算行的堆叠矩阵数值秩计算。

---

## 四、双临床预算手写迭代求解器（LP 主线）

所有策略空间算法均从安全医生 $\pi_0$（零先验边在 LP 模式下用 $\log 10^{-12}$ 初始化以允许探索）与零乘子 $\lambda^{(0)} = 0$ 启动。记复合优势函数 $A_\lambda^\pi(s, a) = Q_\lambda^\pi(s, a) - V_\lambda^\pi(s)$。

### 1. Vanilla Primal-Dual PG（`solvers/lp/policy.py` 的 `solve_pd_pg`）

采用逐状态 Softmax 参数化 $\pi_\theta(a \mid s) \propto \exp(\theta_{s,a})$：

$$\theta_{s,a}^{(k+1)} = \theta_{s,a}^{(k)} + \eta_\theta\,\nu^{\pi^{(k)}}(s)\,\pi^{(k)}(a \mid s)\,A_{\lambda^{(k)}}^{\pi^{(k)}}(s, a)$$

$$\lambda_i^{(k+1)} = \max\!\Big(0,\; \lambda_i^{(k)} + \eta_\lambda\big(J_i^{\pi^{(k+1)}} - d_i\big)\Big), \qquad i \in \mathcal{I}$$

当状态访问测度 $\nu(s)$ 极小或策略靠近边界时，因子 $\nu(s)\pi(a \mid s)$ 导致梯度严重病态，用作收敛速度的反面基准。

### 2. Natural Policy Gradient Primal-Dual（`solvers/lp/policy.py` 的 `solve_npg_pd`）

以逐状态 KL 散度作为 Bregman 邻近正则（Fisher 信息矩阵预条件），消去 $\nu(s)\pi(a \mid s)$ 畸变：

$$\pi^{(k+1)}(\cdot \mid s) = \arg\max_{p \in \Delta(\mathcal{A}_{\text{safe}}(s))} \left\{\big\langle p, Q_{\lambda^{(k)}}^{\pi^{(k)}}(s, \cdot) \big\rangle - \frac{1}{\eta_\pi} D_{\mathrm{KL}}\big(p \,\Vert\, \pi^{(k)}(\cdot \mid s)\big)\right\}$$

闭式更新在 logit 空间等价于加上 $\eta_\pi A_{\lambda^{(k)}}^{\pi^{(k)}}(s, a)$，随后执行投影对偶下降（支持可选预算无量纲化及占有测度全程/尾平均恢复）。

#### 乐观 NPG-PD（Extragradient / Mirror-Prox）

以 $z_k$ 表示策略 logits，$\pi_k=\operatorname{softmax}_s(z_k)$。令 $S=I$（原尺度）或 $S=\operatorname{diag}(d)$（预算归一化），内部乘子为 $u_k$，原单位价格为 $\lambda_k=S^{-1}u_k$。从 $(z_k,u_k)$ 同时预测策略和乘子：

$$\tilde z=z_k+\eta_\pi A_{\lambda_k}^{\pi_k},\qquad
\tilde u=[u_k+\eta_\lambda S^{-1}(J_C^{\pi_k}-d)]_+.$$

在预测策略 $\tilde\pi=\operatorname{softmax}_s(\tilde z)$ 上重新求解价值与占有测度，以预测价格 $\tilde\lambda=S^{-1}\tilde u$ 计算复合优势。校正仍以本轮起点为基准：

$$z_{k+1}=z_k+\eta_\pi A_{\tilde\lambda}^{\tilde\pi},\qquad
u_{k+1}=[u_k+\eta_\lambda S^{-1}(J_C^{\tilde\pi}-d)]_+.$$

第二次策略评估给出校正策略的占有测度，并供下一轮预测复用。经过 $k$ 轮共需 $1+2k$ 次精确策略评估，其中一次用于初始化。求解器对校正点计算全程平均、尾平均和原单位价格轨迹。预测价格保存在检查点的 `input_prices`。

### 3. Augmented Lagrangian NPG（`solvers/lp/policy.py` 的 `solve_alm_npg`）

针对不等式约束 $J_i^\pi - d_i \le 0$，采用 Rockafellar-Wets 精确增广拉格朗日函数（惩罚参数 $\rho > 0$）：

$$\mathcal{L}_\rho(\pi, \lambda) = J_R^\pi - \frac{1}{2\rho}\sum_{i \in \mathcal{I}} \Big(\big[\lambda_i + \rho(J_i^\pi - d_i)\big]_+^2 - \lambda_i^2\Big)$$

其策略梯度等价于在**动态有效乘子** $\lambda_{i,\mathrm{eff}}(\pi) = \max\big(0,\, \lambda_i + \rho(J_i^\pi - d_i)\big)$ 下的标准复合策略梯度：
- **内层循环**（$T_{\text{in}}$ 步）：固定外层 $\lambda^{(k)}$，每步重算 $\lambda_{\mathrm{eff}}^{(k,t)}$ 并执行一步 NPG logit 更新 $\theta \leftarrow \theta + \eta_\pi A_{\lambda_{\mathrm{eff}}^{(k,t)}}^{\pi^{(k,t)}}$；
- **外层更新**：$\lambda_i^{(k+1)} = \max\big(0,\, \lambda_i^{(k)} + \rho(J_i^{\pi^{(k+1)}} - d_i)\big)$。

### 4. Occupancy-Space ADMM（`solvers/lp/admm.py`）

引入非负松弛变量 $s \in \mathbb{R}_+^2$，令 $x = [\mu^\top, s^\top]^\top \in \mathbb{R}^{M+2}$，构造

$$A = \begin{bmatrix} B & 0 \\ C & I_2 \end{bmatrix}, \qquad b = \begin{bmatrix} d_0 \\ d \end{bmatrix}, \qquad \tilde c = \begin{bmatrix} -r \\ 0 \\ 0 \end{bmatrix}$$

将 (P-LP) 写为标准分裂形式 $\min_{x=z}\; \tilde c^\top x + \mathbb{I}_{\{Ax=b\}}(x) + \mathbb{I}_{\{z \ge 0\}}(z)$。因 $A$ 行满秩，迭代前仅对对称正定 Gram 矩阵 $G = AA^\top \in \mathbb{R}^{(N+2)\times(N+2)}$ 做**一次 Cholesky 分解** $G = LL^\top$：

1. **仿射投影 $x$-更新**：$w^{(k)} = z^{(k)} - u^{(k)} - \tilde c/\rho_k$，解 $(LL^\top) y^{(k+1)} = A w^{(k)} - b$，令 $x^{(k+1)} = w^{(k)} - A^\top y^{(k+1)}$；
2. **可选超松弛与非负投影 $z$-更新**：$\tilde x^{(k+1)} = \alpha x^{(k+1)} + (1-\alpha) z^{(k)}$（$\alpha \in (0, 2)$），$z^{(k+1)} = \max(0,\, \tilde x^{(k+1)} + u^{(k)})$；
3. **缩放对偶更新**：$u^{(k+1)} = u^{(k)} + \tilde x^{(k+1)} - z^{(k+1)}$。

第 $k+1$ 步的预算乘子估计为 $\rho_k y^{(k+1)}_{[-2:]}$。当真实一致性残差 $\|x-z\|_\infty$ 与记录的对偶残差 $\rho_k\|z^{(k+1)}-z^{(k)}\|_\infty$ 均不超 tol 时终止。开启自适应罚参数时，每 50 步按两残差 10 倍比值调整 $\rho$ 并同步重缩放 $u$。上述是迭代停机判据，不等价于恢复策略的预算可行性或统一最优性精度；应独立重评真实占有测度和预算，并报告数值对偶间隙。近似流残差在策略恢复时可被 $(I-\gamma P_\pi^\top)^{-1}$ 放大；超松弛配置下也应独立核查驻点残差。

---

## 五、轨迹 KL 三预算手写迭代求解器（EXP 主线）

### 1. 复合镜面上升 NPG-PD-EXP（`solvers/exp/policy.py`）

记未来正则动作价值（**不含当步 KL 项**，仅含转移后的未来累计路径 KL 价值 $V_{\mathrm{KL}}^\pi$）：

$$Q_{\lambda, \tau}^{\pi}(s, a) := r(s, a) - \sum_{i=1}^2 \lambda_i c_i(s, a) + \sum_{s'} P(s' \mid s, a)\Big(V_R^\pi(s') - \sum_{i=1}^2 \lambda_i V_i^\pi(s') - \tau V_{\mathrm{KL}}^\pi(s')\Big)$$

由正则化性能差引理，保留当步凸 KL 项不作线性化，以逐状态 KL 作为 Bregman 邻近步长，第 $k$ 步复合镜面上升子问题为：

$$\pi^{(k+1)}(\cdot\mid s)=\arg\max_{p\in\Delta(\mathcal A_+(s))}\{\langle p,Q_{\lambda^{(k)},\tau^{(k)}}^{\pi^{(k)}}(s,\cdot)\rangle-\tau^{(k)}D_{\mathrm{KL}}(p\Vert\pi_0(\cdot\mid s))-\eta_\pi^{-1}D_{\mathrm{KL}}(p\Vert\pi^{(k)}(\cdot\mid s))\}$$

其中 $\mathcal A_+(s)=\{a:(s,a)\in\mathcal E_+\}$，零温度时仍固定该支撑。

在可达正先验支撑 $\mathcal{E}_+$ 上，一阶最优性条件给出严格闭式的**几何平均–指数权重更新**（在 logit 空间执行）：

$$\pi^{(k+1)}(a \mid s) \propto \pi^{(k)}(a \mid s)^{\frac{1}{1 + \eta_\pi \tau^{(k)}}}\,\pi_0(a \mid s)^{\frac{\eta_\pi \tau^{(k)}}{1 + \eta_\pi \tau^{(k)}}}\exp\!\left(\frac{\eta_\pi}{1 + \eta_\pi \tau^{(k)}} Q_{\lambda^{(k)}, \tau^{(k)}}^{\pi^{(k)}}(s, a)\right)$$

当 $\tau^{(k)}=0$ 时，在正先验可达支撑上退化为 LP NPG-PD；只有有效支撑一致时才与原始 LP 更新等价。当 $\tau^{(k)}>0$ 时，系数 $1/(1+\eta_\pi\tau^{(k)})<1$ 显式阻尼旧对数概率项，但动作价值及乘子也依赖于迭代状态，因此这并不是整体更新映射的收缩性证明。随后执行三项非负乘子的投影对偶下降（即对约束超额进行正向修正）：

$$\lambda_i^{(k+1)} = \big[\lambda_i^{(k)} + \eta_\lambda (J_{C_i}^{\pi^{(k+1)}} - d_i)\big]_+, \qquad \tau^{(k+1)} = \big[\tau^{(k)} + \eta_\tau (J_{\mathrm{KL}}^{\pi^{(k+1)}} - d_{\mathrm{KL}})\big]_+$$

### 2. 指数锥占有测度 ADMM（`solvers/exp/admm.py`、`projection.py`）

为每条可达正先验边 $e \in \mathcal{E}_+$ 定义锥三元组 $x_e = (-t_e,\, \mu_e,\, z_e)$ 及三项预算非负松弛变量 $s \in \mathbb{R}_+^3$。仿射可行集由四组等式定义：先验边缘关系 $z_e = \pi_0(e)(H\mu)_{s(e)}$、流量守恒 $B\mu = d_0$、临床预算 $C\mu + s_{1:2} = d_{1:2}$ 及 KL 预算 $-\sum_e (-t_e) + s_3 = d_{\mathrm{KL}}$；锥可行集为 $x_e \in K_{\exp}$ 与 $s \ge 0$。

**1. 消元约化的稀疏 LU 仿射投影（`solvers/exp/admm.py`）**：
不直接对 $O(M)$ 维等式求逆，而是利用块结构解析消去全部 $M$ 条 $z_e = \pi_0(e)(H\mu)_{s(e)}$ 约束：
- 先将 $(\mu, z)$ 正交投影到子空间 $\mathcal{G} = \{(\mu, z) \mid z = (\pi_0 \odot H^\top H\mu)\}$ 上，其 $\mu$–$\mu$ 块投影算子为 $I - H^\top \operatorname{diag}(\gamma_s) H$，其中 $\gamma_s = \frac{\sum_{a} \pi_0(s,a)^2}{1 + \vert\mathcal{A}_+(s)\vert \sum_a \pi_0(s,a)^2}$；
- 在该子空间内，流守恒与双临床预算 $F = \begin{bmatrix} B \\ C \end{bmatrix}$ 的约化 Gram 矩阵仅为 $(N_+ + 2) \times (N_+ + 2)$ 维稀疏矩阵：
  $$G_{\text{red}} = F F^\top - (F H^\top)\operatorname{diag}(\gamma_s)(F H^\top)^\top + \operatorname{diag}(0_{N_+}, 1, 1)$$
  迭代前仅做一次 `splu(G_red)` 预分解；
- KL 预算等式完全解耦，其仿射投影等式乘子为 $y_{\mathrm{KL}}=(-\sum_e(-t_e)+s_3-d_{\mathrm{KL}})/(M_++1)$（右侧取待投影点的分量）；与 ADMM 预算价格估计对应时需乘以当步罚参数 $\rho$，不应把未缩放投影乘子直接解释为 KL 影子价格。

**2. 批量一维牛顿三维指数锥欧氏投影（`solvers/exp/projection.py`）**：
对输入点集 $(a, b, c) \in \mathbb{R}^{M_+ \times 3}$ 先按行无穷范数归一化，分四个互不相交区域处理：
- 锥内部（$b>0, c>0, a \le b\log(c/b)$）：原样返回；
- 极锥 $-K_{\exp}^*$（$a>0, c<0, b \le a(1 + \log(-c/a))$）：投影至原点 $(0,0,0)$；
- 平坦边界面（$a \le 0, b \le 0$）：投影至 $(a, 0, \max(c, 0))$；
- 曲面边界区域：以射线参数 $k=x/y$ 表示候选最近点 $y(k,1,e^k)$ 及法向量 $d(1,1-k,-e^{-k})$，由前两维解出 $y(k),d(k)\ge0$，求第三维残差 $y(k)e^k-d(k)e^{-k}-c=0$。当前实现的数值搜索区间为 $[-45,45]$，带二分兜底的一维牛顿法容差 $2\times10^{-14}$、上限 80 步。真实曲面参数域为 $\mathbb R$，输入归一化不限制 $x/y$，故固定区间本身不能证明全局精确投影。可用 Moreau 条件核查 $p\in K_{\exp}$、$v-p\in-K_{\exp}^*$、$\langle p,v-p\rangle=0$。全域误差验证见[锥投影与数值认证](../future_work/algorithms_and_solvers.md)。

### 3. 三维价格对偶上的 L-BFGS-B 与投影阻尼牛顿

记 $x=(\lambda_1,\lambda_2,\tau)$，$d$ 为三项预算。在正先验可达支撑上，$\tau>0$ 时，固定价格的 Soft-Bellman 最优策略 $\pi_x$ 给出

$$
g(x)=d_0^\top V_x+x^\top d,\qquad
\nabla g(x)=d-(J_{C_1},J_{C_2},J_{\rm KL})(\pi_x).
$$

两种方法均从 $(0,0,0.1)$ 出发。每次价格变化后将上一次的价值函数交给内层 Bellman 牛顿迭代，同时取得目标值、梯度与策略。L-BFGS-B 只用目标和一阶导数更新曲率近似。若线搜索因目标差达到浮点精度而停机、策略仍未通过验收，最多重启一次。取重启点 $a$，按下式计算小目标差，其中 KL 按 $\pi_a$ 的状态访问量加权：

$$
g(x)-g(a)=(x-a)^\top\nabla g(a)
+\tau_x D_{\rm KL}(P_{\pi_a}\|P_{\pi_x}).
$$

阻尼牛顿法直接构造 $3\times3$ Hessian。令 $A_{C_i}=Q_{C_i}-V_{C_i}$，$A_R=Q_R-V_R$。在软最优策略的正占有边上，正则化优势为零，故 $A_{\rm KL}=(A_R-\lambda^\top A_C)/\tau$。对 Soft-Bellman 方程求导，得到访问量加权的动作优势外积

$$
H(x)=\frac{1}{\tau}\sum_{s,a}\mu_x(s,a)\,u(s,a)u(s,a)^\top,\qquad
u=(A_{C_1}, A_{C_2}, A_{\rm KL})^\top.
$$

对价格为正或梯度为负的自由分量求解 $(H_{FF}+\delta I)p_F=-\nabla_Fg$，其中 $\delta=10^{-10}\max(1,\|H_{FF}\|_\infty)$。对投影后的实际位移做 Armijo 回溯，必要时回退到投影负梯度。每次试探保留至少十分之一的当前温度。平滑搜索采用 $10^{-10}$ 的温度下界。触及下界时用零温度 Bellman 上界检查极限策略，必要时从同支撑临床 LP 恢复并列动作的混合策略。若 LP 顶点超过 KL 半径，则在该最优面上最小化 KL，并单独验证所得混合策略。正温度搜索在接近零温度时停滞也会触发这项检查。半径为零时直接检查安全医生策略。

末点按返回策略重新评估收益和三项代价，从冷启动独立复算对偶上界。最大预算超额与绝对对偶间隙均不超过 $10^{-8}$ 才记为通过。[六半径实测](../results.md#八exp-三维对偶与五种求解器竞速)

---

## 六、末次迭代机制对照与局部谱

### 1. 同支撑正则化更新与精确/单步内层

`stability` 在同一正先验可达边集上比较双预算 LP、累计熵、固定 KL 与可学习 KL 价格。从安全医生策略和零可学习乘子出发。两预算组的轨迹证书和收益偏差均按支撑受限的原 LP 计算，三预算组按 EXP 计算。另在每个检查点独立计算产生该策略的**上一步价格**下的内层拉格朗日最优值与策略值之差。差值保留符号，便于识别浮点舍入量级。第 0 步记录初始化误差。

记逐状态未归一化的权重为 $w$。累计熵取 $w=1$，固定或可学习 KL 取 $w=\pi_0$。定义单步正则代价 $\ell=\log(\pi/w)$，从状态出发的累计代价为 $V_\ell^\pi$。在相对 logit 坐标中，更新为

$$
x^+=a x+b\,\Delta_s[Q_R^\pi-\lambda^\top Q_C^\pi-\tau P V_\ell^\pi+\tau\log w],
\qquad a=(1+\eta_\pi\tau)^{-1},\quad b=\eta_\pi a.
$$

$\Delta_s$ 表示在各状态减去同一参考动作的值。正则化精确内层复用 Soft-Bellman 迭代。熵组用均匀先验和额外的逐步收益 $\tau\log|\mathcal A_+(s)|$ 求内层最优值，保留策略改变状态访问次数产生的熵收益。固定与退火熵均使用完整未来熵价值。退火温度为 $\tau_k=\tau_0/\sqrt{1+k/500}$。

### 2. 平衡点解析线性化与局部谱半径

在正温度平衡点，策略最优性使正则化策略价值对逐状态策略扰动的一阶变分为零。因此固定价格时策略块为 $aI$。对各紧预算构造代价动作价值向量 $u(s,a)$。临床预算使用 $Q_{C_i}$，学习温度时额外使用 $\log(\pi/\pi_0)+PV_{\rm KL}$。记 $v_s$ 为期望访问量，$D$ 为活跃价格的步长对角阵，则

$$
G=\sum_s v_s\operatorname{Cov}_{a\sim\pi_s}[u(s,a)],\qquad
h_i=\operatorname{eig}_i(D^{1/2}GD^{1/2}).
$$

策略对价格的灵敏度由动作价值差给出，预算对 logit 的灵敏度由访问量加权的中心化动作价值给出，二者乘积为 $G$。价格使用**更新后**策略的超额，由此每个 $h_i>0$ 的耦合模态满足

$$
z^2-(1+a-b h_i)z+a=0 .
$$

对 $0<a<1$，该二次式的两根都在单位圆内的条件为 $0<b h_i<2(1+a)$。其余独立策略方向的特征值为 $a$，互不独立的紧约束可留下价格方向特征值 1。严格松弛的零价格在投影后的导数为零。价格与松弛同时接近零时，方向导数使用 $\max(0,\delta p+D\,\delta C^+)$，表中给出候选线性分支谱半径范围。精确内层消去策略坐标，对偶 Hessian 为 $G/\tau$，价格迭代的特征值为 $1-h_i/\tau$。实验以独立 Soft-Bellman 松弛量差分复核该谱半径。

LP 的零概率动作使用单侧概率坐标。最优面内随机化动作对应 $a=1$ 的耦合模态，面外动作按 $\exp(\eta_\pi A^\star(s,a))$ 增长。局部谱计算同时包含这两部分。退火在起始、中点及末步温度各自的平衡点冻结分析。所有谱值都经过平衡点残差和预算互补性检查，按[近单位圆容差](../assumptions_and_defaults.md#四数值容差与计时口径)单列数值临界情形。谱半径描述指定平衡点附近的一阶动力学，有限步尾窗与全局收敛另行判断。
