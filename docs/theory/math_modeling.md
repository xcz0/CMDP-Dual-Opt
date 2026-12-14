# 问题数学建模与对偶理论

从同一组安全动作和临床代理代价出发，先构造双预算占有测度 LP，再加入轨迹 KL 约束，推导 EXP 的锥对偶与正则化 Bellman 方程。本文讨论数学可行性、最优解结构和证书成立条件。[实验口径与默认参数](../assumptions_and_defaults.md)给出数据编码和数值阈值，[求解算法](algorithms.md)说明如何计算这些量。

---

## 一、底层环境、安全动作集与临床指标

设瞬态生理状态集合为 $\mathcal{S}_{\text{trans}} = \{0, 1, \dots, N-1\}$（ICU-Sepsis 中 $N = 713$），结局终态为 $\{s_{\text{dead}}, s_{\text{alive}}\} = \{N, N+1\}$（随后均进入吸收哨兵状态 $N+2$），初始状态分布为 $d_0 \in \Delta(\mathcal{S}_{\text{trans}})$，折扣因子为 $\gamma \in (0, 1]$（默认无折扣 $\gamma = 1$）。全文用 $e = (s, a) \in \mathcal{E}$ 索引安全边，用 $i \in \mathcal{I} = \{\mathrm{SOFA}, \mathrm{dose}\}$（或记 $1, 2$）索引两项临床代价。

### 1. 第一层硬约束：逐状态安全动作集

结合官方容许动作集 $\mathcal{A}_{\text{adm}}(s)$ 与医生策略 $\pi_{\text{expert}}(a \mid s)$，设定低频截断阈值 $\tau_{\text{hard}} \in [0, 1]$，构造安全动作子集：

$$\mathcal{A}_{\text{safe}}(s) = \Big\{a \in \mathcal{A}_{\text{adm}}(s) \;\Big\vert{}\; \pi_{\text{expert}}(a \mid s) \ge \tau_{\text{hard}}\Big\} \cup \Big\{\arg\max_{a \in \mathcal{A}_{\text{adm}}(s)} \pi_{\text{expert}}(a \mid s)\Big\}$$

安全状态–动作支撑集为 $\mathcal{E} = \{(s, a) \mid s \in \mathcal{S}_{\text{trans}},\; a \in \mathcal{A}_{\text{safe}}(s)\}$，维数 $M = \vert\mathcal{E}\vert$（默认 $M = 2{,}238$）。将医生策略限制在 $\mathcal{A}_{\text{safe}}(s)$ 上重新归一化（保留质量为零时取容许集中首个最大概率动作），得到安全医生策略 $\pi_0 \equiv \pi_{\text{safe}}$。

在无折扣模型（$\gamma=1$）下，加载器递归剔除所有必然可逃逸至终态的状态，验证安全动作图不存在封闭瞬态子集。因此任意安全平稳策略均满足 $\rho(P_\pi)<1$；有限状态动作集进一步给出统一的有限期望吸收时间上界 $H_{\max}=\sup_{\pi,s}\mathbb E_s^\pi[T]<\infty$。这里的安全动作集是统计行为支持约束，并非临床安全保证。

### 2. 主目标与双临床代价

在安全边集 $\mathcal{E}$ 上定义即时收益与两项临床代价向量 $r, c_{\mathrm{SOFA}}, c_{\mathrm{dose}} \in \mathbb{R}^M$：

- **主目标（90 天存活概率）**：一步转移到存活终态的概率 $r(s, a) = P(s_{\text{alive}} \mid s, a)$。当 $\gamma = 1$ 时，$J_R^\pi = \mathbb{E}_\pi\big[\sum_{t=0}^{T-1} r(s_t, a_t)\big]$ 严格等于模型存活率。
- **临床约束 1（高平均 SOFA 状态滞留时长代理）**：
  $$c_{\mathrm{SOFA}}(s,a)=\mathbb I(\overline{\mathrm{SOFA}}(s)\ge\tau_{\mathrm{sofa}})$$
  每步对应 4 小时临床窗口；$\gamma=1$ 时约束模型中高平均 SOFA 聚类状态的期望累计滞留时间不超过 $4d_{\mathrm{SOFA}}$ 小时。聚类均值阈值不等价于个体 SOFA 阈值。
- **临床约束 2（高剂量升压药与输液暴露代理）**：将动作 $a\in\{0,\dots,24\}$ 映射为 $i_{\mathrm{IV}}(a)=\lfloor a/5\rfloor$ 与 $i_{\mathrm{VP}}(a)=a\bmod 5$，定义
  $$c_{\mathrm{dose}}(s,a)=w_{\mathrm{VP}}\mathbb I(i_{\mathrm{VP}}(a)\ge3)+w_{\mathrm{IV}}\mathbb I(i_{\mathrm{IV}}(a)\ge3).$$
  无折扣时约束全病程期望加权暴露步数，不直接衡量药物毒性事件；$\gamma<1$ 时两项代价均为折扣累计量，不能直接解释为实际累计时长或步数。死亡与存活均终止计数，因此较短病程（包括提前死亡）可能降低累计代价；人群收益最大化并不排除亚群风险转移。

---

## 二、双临床预算 CMDP：占有测度线性规划（LP 主线）

### 1. 原问题（P-LP）与策略恢复

对任意安全平稳策略 $\pi$，定义状态–动作占有测度 $\mu^\pi(s, a) = \mathbb{E}_\pi\big[\sum_{t=0}^{T-1} \gamma^t \mathbb{I}(s_t = s, a_t = a)\big]$ 与边缘状态访问测度 $\nu^\pi(s) = \sum_{a \in \mathcal{A}_{\text{safe}}(s)} \mu^\pi(s, a)$。记次随机边转移矩阵 $P_{\mathcal{E}} \in \mathbb{R}^{M \times N}$ 为 $P_{\mathcal{E}}[(s,a), s'] = P(s' \mid s, a)$，构造 Bellman 流量守恒矩阵 $B \in \mathbb{R}^{N \times M}$、代价矩阵 $C \in \mathbb{R}^{2 \times M}$ 与预算向量 $d = (d_{\mathrm{SOFA}}, d_{\mathrm{dose}})^\top$：

$$B_{s', (s, a)} = \mathbb{I}(s' = s) - \gamma P_{\mathcal{E}}[(s,a), s'], \qquad C = \begin{bmatrix} c_{\mathrm{SOFA}}^\top \\ c_{\mathrm{dose}}^\top \end{bmatrix}$$

双临床预算 CMDP 严格等价于如下有限维线性规划：

$$\begin{aligned}
\text{(P-LP)} \qquad \max_{\mu \in \mathbb{R}^M} \quad & r^\top \mu \\
\text{s.t.} \quad & B \mu = d_0 \qquad (\text{Bellman 流量守恒}) \\
& C \mu \le d \qquad (\text{双临床风险预算}) \\
& \mu \ge 0
\end{aligned}$$

若追加局部概率上限 $p\in[0,1]$，记对应约束行为 $D_j\mu=\mu(s,a)-p\sum_b\mu(s,b)\le0$，多条约束组成 $D\mu\le0$。当 $\nu(s)=0$ 时它平凡满足，因此仅约束实际访问状态的条件概率，不保证不可达状态的回退策略满足限幅。若要求所有状态均限幅，零访问状态必须另行选择满足局部上限的概率分布，并检查该分布是否存在。

求得最优占有测度 $\mu^\star$ 后，最优平稳随机策略由下式恢复：

$$\pi^\star(a \mid s) = \begin{cases} \dfrac{\mu^\star(s, a)}{\nu^\star(s)}, & \nu^\star(s) > 0 \\ \pi_0(a \mid s), & \nu^\star(s) = 0 \text{（不可达状态回退至安全医生）} \end{cases}$$

### 2. 显式对偶规划（D-LP）、Slater 条件与 KKT

为等式 $B\mu = d_0$ 引入自由变量 $V \in \mathbb{R}^N$，为不等式 $C\mu \le d$ 引入非负乘子 $\lambda = (\lambda_{\mathrm{SOFA}}, \lambda_{\mathrm{dose}})^\top \in \mathbb{R}_+^2$，得拉格朗日函数：

$$\mathcal{L}(\mu, V, \lambda) = d_0^\top V + d^\top \lambda + \big(r - B^\top V - C^\top \lambda\big)^\top \mu$$

对 $\mu \ge 0$ 取上确界即得显式对偶线性规划：

$$\begin{aligned}
\text{(D-LP)} \qquad \min_{V \in \mathbb{R}^N,\; \lambda \in \mathbb{R}_+^2} \quad & d_0^\top V + \lambda_{\mathrm{SOFA}} d_{\mathrm{SOFA}} + \lambda_{\mathrm{dose}} d_{\mathrm{dose}} \\
\text{s.t.} \quad & V(s) \ge r_\lambda(s, a) + \gamma \sum_{s' \in \mathcal{S}_{\text{trans}}} P_{\mathcal{E}}[(s,a), s'] V(s'), \quad \forall (s, a) \in \mathcal{E}
\end{aligned}$$
若原问题追加 $D\mu\le0$，则对偶追加乘子 $\kappa\ge0$，约束变为 $B^\top V+C^\top\lambda+D^\top\kappa\ge r$，目标仍为 $d_0^\top V+d^\top\lambda$，另有 $\kappa_j(D_j\mu)=0$。下文未特别说明时均指不含局部限幅的基准问题。

其中复合即时奖励 $r_\lambda = r - \lambda_{\mathrm{SOFA}} c_{\mathrm{SOFA}} - \lambda_{\mathrm{dose}} c_{\mathrm{dose}}$。对固定 $\lambda \ge 0$，最小化 $d_0^\top V$ 恰在无约束复合 MDP 的最优价值 $V_\lambda^\star$ 处达到，从而拉格朗日对偶函数为 $g(\lambda) = d_0^\top V_\lambda^\star + d^\top \lambda$。

- **Slater 条件与强对偶**：有界可行 LP 自动满足强对偶性；进一步地，只要存在严格可行策略 $\bar\pi$ 使 $J_i^{\bar\pi} < d_i$（$i \in \mathcal{I}$），最优乘子集 $\Lambda^\star$ 有界，保证原始–对偶一阶算法收敛分析的前提成立。最优乘子是预算最优值函数的超梯度；在最优值可微处，$\lambda_i^\star = \partial J_R^\star / \partial d_i$ 给出预算放宽的边际存活率估值。
- **KKT 互补松弛**：在 $(\mu^\star, V^\star, \lambda^\star)$ 处满足零对偶间隙 $r^\top \mu^\star = d_0^\top V^\star + (\lambda^\star)^\top d$，以及：
  1. 策略支撑最优性：$\mu^\star(s, a) > 0 \implies Q_{\lambda^\star}(s, a) = V^\star(s)$；
  2. 预算紧性：$\lambda_i^\star (c_i^\top \mu^\star - d_i) = 0$（$i \in \mathcal{I}$）。

### 3. 有限随机化结构与对偶折角震荡根源

由 Altman (1999) CMDP 基本定理（本质为 LP 基本可行解的非零基变量数界），具有 $m=2$ 个全局线性预算约束的表格 CMDP 必存在最优平稳策略 $\pi^\star$，满足：

$$\sum_{s:\,\nu^\star(s) > 0} \Big(\big\vert\operatorname{supp}(\pi^\star(\cdot \mid s))\big\vert - 1\Big) \le 2$$

该定理是存在性结论：存在至多在 2 个实际访问状态随机化的最优平稳策略，并不意味着每个最优策略都如此，也不意味着最优解一定需要随机化。LP 对偶函数是有限个确定性策略对应仿射函数的逐点最大值。由 Danskin 定理（将函数延拓至整个价格空间），

$$\partial g(\lambda)=\operatorname{conv}\{d-J_C^\pi:\pi\in\arg\max_{\pi'}[J_R^{\pi'}-\lambda^\top(J_C^{\pi'}-d)]\}.$$

故在同一价格下存在不同累计代价向量的内层最优策略，才会导致对偶不可微；动作价值并列本身不充分。固定其他状态策略，在其中一个正访问状态将混合策略替换为一个并列的纯动作，仍满足复合奖励 Bellman 最优性。由性能差引理，新策略与原混合策略的累计代价之差等于新策略在该状态的正访问量乘以该动作相对原混合策略的代价优势；若两个混合动作的代价动作价值不同，至少一个代价优势非零，故存在不同累计代价向量的内层最优策略。[临界状态的动作价值](../results.md#3-两个随机化状态的临床画像与互补松弛权衡)给出该判据的数值实例。折角和内层策略切换是末次迭代波动的可能机制，而非任意原始–对偶算法必然震荡的证明。

---

## 三、轨迹级 KL 三预算 CMDP：非对称指数锥规划（EXP 主线）

本节在无折扣吸收模型（$\gamma = 1$）与双临床预算之上，叠加全病程轨迹级 KL 散度预算 $d_{\mathrm{KL}} \ge 0$，约束候选策略对安全医生 $\pi_0$ 的期望行为偏离。

### 1. 轨迹 KL 定义、有限支撑与联合凸性

轨迹级 KL 散度定义为全病程逐状态条件相对熵的期望累计：

$$J_{\mathrm{KL}}(\pi) = \mathbb{E}_\pi\!\left[\sum_{t=0}^{T-1} D_{\mathrm{KL}}\big(\pi(\cdot \mid s_t) \,\Vert{}\, \pi_0(\cdot \mid s_t)\big)\right]$$

有限轨迹 KL 要求在零医生先验边上不能分配正占有量，因此 EXP 构造**可达正先验支撑集** $\mathcal E_+\subseteq\mathcal E$ 与可达状态集 $\mathcal S_+\subseteq\mathcal S_{\mathrm{trans}}$：从 $\{s:d_0(s)>0\}$ 出发，仅沿满足 $\pi_0(a\mid s)>0$ 的安全边和正概率后继做可达闭包。默认阈值下安全边的先验均为正，但仍须区分可达与不可达状态；当 $\tau_{\mathrm{hard}}=0$ 时还可能存在零先验安全边。记 $\Pi_+=\{\pi\in\Pi_{\mathrm{safe}}:J_{\mathrm{KL}}(\pi)<\infty\}$，所有 EXP 对偶价格（包括零温度）均使用这一固定定义域。在相同初始分布、相同转移核且轨迹几乎必然吸收的条件下，轨迹概率比中的初始分布和转移概率相消，KL 链式法则给出 $J_{\mathrm{KL}}=D_{\mathrm{KL}}(\mathbb P_\pi\Vert\mathbb P_{\pi_0})$。

在占有测度空间中，代入 $\pi(a \mid s) = \mu(s, a) / \nu(s)$ 得：

$$J_{\mathrm{KL}}(\mu) = \sum_{(s, a) \in \mathcal{E}_+} \mu(s, a) \log \frac{\mu(s, a)}{\nu(s)\,\pi_0(a \mid s)}$$

约定连续延拓 $0\log(0/v) = 0$（$\forall v \ge 0$）。因为 $f(z) = z \log z$ 在 $\mathbb{R}_+$ 上凸，其透视变换 $(\mu, \nu) \mapsto \nu\pi_0 f(\mu/(\nu\pi_0))$ 关于 $(\mu, \nu)$ **联合凸**，故 $J_{\mathrm{KL}}(\mu)$ 关于 $\mu$ 为凸函数。

### 2. 标准三维指数锥规约（P-EXP）

闭三维指数锥定义为：

$$K_{\exp} = \left\{(x, y, z) \in \mathbb{R}^3 \;\middle\vert{}\; y > 0,\; y e^{x/y} \le z\right\} \cup \left\{(x, 0, z) \in \mathbb{R}^3 \;\middle\vert{}\; x \le 0,\; z \ge 0\right\}$$

为每条边 $(s, a) \in \mathcal{E}_+$ 引入标量上境图变量 $t_{s,a} \in \mathbb{R}$，等价关系

$$\mu(s, a)\log \frac{\mu(s, a)}{\nu(s)\pi_0(a \mid s)} \le t_{s,a} \iff \big(-t_{s,a},\, \mu(s, a),\, \nu(s)\pi_0(a \mid s)\big) \in K_{\exp}$$

在 $\mu(s,a) > 0$ 与边界 $\mu(s,a)=0$ 处均精确成立且自动蕴含 $\mu(s,a)\ge 0$。三预算融合原问题化为标准线性目标指数锥规划：

$$\begin{aligned}
\text{(P-EXP)} \qquad \max_{\mu, \nu, t} \quad & \sum_{(s, a) \in \mathcal{E}_+} r(s, a)\mu(s, a) \\
\text{s.t.} \quad & \nu(s) - \sum_{(s', a') \in \mathcal{E}_+} P(s \mid s', a')\mu(s', a') = d_0(s), \qquad \forall s \in \mathcal{S}_+ \\
& \sum_{a:\,(s,a)\in\mathcal{E}_+} \mu(s, a) - \nu(s) = 0, \qquad \forall s \in \mathcal{S}_+ \\
& \sum_{(s, a) \in \mathcal{E}_+} c_i(s, a)\mu(s, a) \le d_i, \qquad i \in \{1, 2\} \\
& \sum_{(s, a) \in \mathcal{E}_+} t_{s,a} \le d_{\mathrm{KL}} \\
& \big(-t_{s,a},\, \mu(s, a),\, \nu(s)\pi_0(a \mid s)\big) \in K_{\exp}, \qquad \forall (s, a) \in \mathcal{E}_+
\end{aligned}$$

边界情形 $d_{\mathrm{KL}}=0$ 直接解析处理：零 KL 要求策略在实际访问状态上与 $\pi_0$ 一致，故其轨迹分布和占有测度唯一且等于安全医生的；不可达状态的动作概率不影响该结论。直接评估 $\pi_0$ 并核查两项临床预算即可。

### 3. 三预算 Slater 条件

当临床预算收紧至医生代价的 90% 时，安全医生占有测度 $\mu_0$ 虽满足 $J_{\mathrm{KL}}(\mu_0) = 0$，却违背两项临床预算，不能直接作为 Slater 见证点。记临床可行多面体 $\mathcal{F}_{\text{clin}} = \{\mu \ge 0 \mid B\mu = d_0,\; C\mu \le d\}$（限制在 $\mathcal{E}_+$ 上），定义满足两项临床预算所需的**最小行为偏离下界**：

$$d_{\mathrm{KL}}^{\min}(d_1, d_2) := \min_{\mu \in \mathcal{F}_{\text{clin}}} J_{\mathrm{KL}}(\mu)$$

**命题（三预算 Slater 条件）**：设存在满足两项临床严格余量的 $\mu_{\mathrm{strict}}\in\mathcal F_{\mathrm{clin}}$。则当且仅当 $d_{\mathrm{KL}}>d_{\mathrm{KL}}^{\min}(d_1,d_2)$ 时，(P-EXP) 满足 Slater 条件；此时强对偶成立、对偶最优解可达且三预算最优乘子集合有界。反之，Slater 不成立本身并不推出存在对偶间隙。若 $\mathcal F_{\mathrm{clin}}$ 为空，约定最小 KL 为 $+\infty$。

**证明概要**：取达到 $d_{\mathrm{KL}}^{\min}$ 的 $\mu_{\min} \in \mathcal{F}_{\text{clin}}$，令 $\mu_\alpha = (1-\alpha)\mu_{\min} + \alpha \mu_{\text{strict}}$（$\alpha \in (0,1)$）。由流守恒线性性与 $J_{\mathrm{KL}}$ 凸性，临床预算严格满足，且充分小的 $\alpha$ 保证 $J_{\mathrm{KL}}(\mu_\alpha) < d_{\mathrm{KL}}$；再混入极小比例的 $\mu_0$ 并为 $t_{s,a}$ 分配正上境余量，即得严格落于锥内部 $\operatorname{int}(K_{\exp})$ 的 Slater 见证点。

### 4. 非对称锥对偶与 Softmax-Bellman 等价推导

指数锥的非对称对偶锥为：

$$K_{\exp}^* = \left\{(u, v, w) \in \mathbb{R}^3 \;\middle\vert{}\; u < 0,\; -u e^{v/u - 1} \le w\right\} \cup \left\{(0, v, w) \in \mathbb{R}^3 \;\middle\vert{}\; v \ge 0,\; w \ge 0\right\}$$

引入等式乘子 $V(s), \psi(s) \in \mathbb{R}$、预算乘子 $\lambda_1, \lambda_2, \tau \ge 0$ 及锥对偶变量 $(u_{s,a}, v_{s,a}, w_{s,a}) \in K_{\exp}^*$。记复合动作价值算子 $Q_{\lambda, V}(s, a) := r(s, a) - \lambda_1 c_1(s, a) - \lambda_2 c_2(s, a) + \sum_{s' \in \mathcal{S}_+} P(s' \mid s, a) V(s')$。由拉格朗日函数对自由变量 $(t, \mu, \nu)$ 取上确界得显式锥对偶：

$$\begin{aligned}
\text{(D-EXP)} \qquad \min_{V, \psi, \lambda, \tau, u, v, w} \quad & d_0^\top V + \lambda_1 d_1 + \lambda_2 d_2 + \tau d_{\mathrm{KL}} \\
\text{s.t.} \quad & u_{s,a} = -\tau, \qquad v_{s,a} = \psi(s) - Q_{\lambda, V}(s, a), \qquad \forall (s, a) \in \mathcal{E}_+ \\
& \sum_{a:\,(s,a)\in\mathcal{E}_+} w_{s,a}\pi_0(a \mid s) = V(s) - \psi(s), \qquad \forall s \in \mathcal{S}_+ \\
& (u_{s,a}, v_{s,a}, w_{s,a}) \in K_{\exp}^*, \qquad \lambda_1, \lambda_2, \tau \ge 0
\end{aligned}$$

消去辅助变量 $(\psi, u, v, w)$ 可精确化简为动态规划对偶：

1. **激活情形（$\tau > 0$）**：将 $u_{s,a} = -\tau$ 代入 $K_{\exp}^*$ 定义并对 $a$ 以 $\pi_0(a \mid s)$ 加权求和，令 $x_s = V(s) - \psi(s) \ge 0$ 与 $Z_s = \sum_a \pi_0(a \mid s) \exp(Q_{\lambda, V}(s, a)/\tau)$，得 $\tau e^{-V(s)/\tau} Z_s \le x_s e^{1 - x_s/\tau}$。因 $h(x) = x e^{1 - x/\tau}$ 在 $x^* = \tau$ 处取唯一最大值 $\tau$，存在可行 $(\psi, w)$ 当且仅当满足 **Soft Bellman 最优性不等式**：
   $$V(s) \ge \tau \log \sum_{a:\,(s,a)\in\mathcal{E}_+} \pi_0(a \mid s) \exp\!\left(\frac{Q_{\lambda, V}(s, a)}{\tau}\right), \qquad \forall s \in \mathcal{S}_+$$
2. **零温度情形（$\tau=0$）**：由对偶锥边界 $v_{s,a}\ge0,w_{s,a}\ge0$，退化为在 $\mathcal E_+$ 上的硬最大 Bellman 不等式 $V(s)\ge\max_{a:(s,a)\in\mathcal E_+}Q_{\lambda,V}(s,a)$，也是 $\tau\to0^+$ 的极限。它仅在有效可达动作支撑相同的条件下等价于原始安全边 LP；即使预算紧，最优乘子也可能为零。

对任意固定非负乘子 $(\lambda_1, \lambda_2, \tau)$，由于均匀吸收性，Soft Bellman 算子具有唯一不动点 $V_{\lambda, \tau}^\star$，且锥对偶目标最小值与策略空间拉格朗日对偶函数精确相等：

$$g(\lambda_1,\lambda_2,\tau):=\max_{\pi\in\Pi_+}\{J_R(\pi)-\sum_{i=1}^2\lambda_i(J_{C_i}(\pi)-d_i)-\tau(J_{\mathrm{KL}}(\pi)-d_{\mathrm{KL}})\}=d_0^\top V_{\lambda,\tau}^\star+\lambda_1d_1+\lambda_2d_2+\tau d_{\mathrm{KL}}.$$

固定 $\Pi_+$ 避免在零温度时出现 $0\cdot\infty$。

### 5. KKT 互补松弛、唯一 Softmax 闭式策略与可复算残差

在 Slater 条件下，原–对偶最优解满足零对偶间隙、三项预算互补松弛（$\lambda_i^\star(c_i^\top \mu^\star - d_i) = 0$、$\tau^\star(J_{\mathrm{KL}}(\mu^\star) - d_{\mathrm{KL}}) = 0$）以及逐边非对称锥互补松弛：

$$(-t_{s,a}^\star) u_{s,a}^\star + \mu^\star(s, a) v_{s,a}^\star + \nu^\star(s)\pi_0(a \mid s) w_{s,a}^\star = 0$$

当 $\tau^\star > 0$ 时，将 $\psi^\star(s) = V^\star(s) - \tau^\star$ 与最优对偶表达式代入并利用 $a\log(a/b) - a + b \ge 0$（仅在 $a=b$ 取等），证明所有可达状态的最优策略**唯一**且呈带先验的 Boltzmann/Softmax 闭式结构：

$$\pi^\star(a \mid s) = \frac{\pi_0(a \mid s)\exp\!\left(Q_{\lambda^\star, V^\star}(s, a) / \tau^\star\right)}{\sum_{a':\,(s,a')\in\mathcal{E}_+} \pi_0(a' \mid s)\exp\!\left(Q_{\lambda^\star, V^\star}(s, a') / \tau^\star\right)}, \qquad \forall (s, a) \in \mathcal{E}_+$$

**Clarabel 实算符号换算与驻点残差**：记状态–边关联矩阵 $H_{s,e} = \mathbb{I}(s = s(e))$。求解器采用等式 $B\mu = d_0$ 与 $H\mu - \nu = 0$（对应乘子 $V, h$），与上文 $\psi$ 的关系为 $\psi = V + h$。按变量 $(\mu, t, \nu)$ 排列，三组 KKT 驻点残差为：

$$B^\top V + H^\top h + C^\top \lambda - r - v, \qquad \tau \mathbf{1} + u, \qquad -h - H(\pi_0 \odot w)$$

对偶锥可行性通过等价关系 $(u, v, w) \in K_{\exp}^* \iff (-v, -u, e\,w) \in K_{\exp}$ 逐边检验。

### 6. 最小可行 KL 半径与最小收益饱和半径

1. **最小可行 KL 半径（P-MIN-KL）**：在可达正先验临床可行多面体 $\mathcal F_{\mathrm{clin}}^+=\{\mu\ge0\mid B_+\mu=d_{0+},\;C_+\mu\le d\}$ 上直接最小化 KL 上境变量之和：
   $$\begin{aligned}
   \text{(P-MIN-KL)} \qquad d_{\mathrm{KL}}^{\min}(d_1,d_2) = \min_{\mu,\nu,t}\quad & \sum_{(s,a)\in\mathcal E_+} t_{s,a} \\
   \text{s.t.}\quad & B_+\mu=d_{0+},\qquad H\mu-\nu=0,\qquad C_+\mu\le d \\
   & (-t_{s,a},\,\mu(s,a),\,\nu(s)\pi_0(a\mid s))\in K_{\exp},\qquad \forall(s,a)\in\mathcal E_+
   \end{aligned}$$
   若安全医生 $\pi_0$ 本身满足 $C_+\mu_0\le d$，则 $d_{\mathrm{KL}}^{\min}=0$，且 $(V,h,\lambda,u,v,w)=(0,-\mathbf 1,0,-\mathbf 1,-\mathbf 1,\mathbf 1)$ 给出零间隙解析 KKT 证书。一般情形下，对偶目标（下界）为 $D_{\min}(V,\lambda)=-(d_{0+}^\top V+d^\top\lambda)$，三组驻点条件与 (D-EXP) 相同，仅将 $r$ 置零且将 $\tau$ 固定为 $1$（即 $u=-\mathbf 1$）。由于 $\tau=1>0$，独立 Soft-Bellman 检验等价于零即时收益、单位温度下的不动点 $V_{\lambda,1}^\star$，提供下界 $d_{\mathrm{KL}}^{\min}\ge -(d_{0+}^\top V_{\lambda,1}^\star+\lambda^\top d)$；最优乘子 $\lambda_i^\star\ge 0$ 在可微处给出放宽单位临床预算所减少的最小 KL 偏离 $-\partial d_{\mathrm{KL}}^{\min}/\partial d_i$。若临床预算强制若干边为零，可在临床可行面的相对内部支撑上使用下文的先验质量修正；此时锥与 Bellman 下界均针对该约化面，恒紧预算的等式乘子允许带符号。若 $\mathcal F_{\mathrm{clin}}^+$ 为空，约定 $d_{\mathrm{KL}}^{\min}=+\infty$。

2. **最小收益饱和半径（P-SAT-FACE）**：记原安全边集 $\mathcal E$ 上的临床 LP 最优值为 $J_R^{\mathrm{LP}\star}$，受限于有限 KL 支撑 $\mathcal E_+$ 的临床 LP 最优值为 $J_R^{\mathrm{LP}+}=\max_{\mu\in\mathcal F_{\mathrm{clin}}^+}r_+^\top\mu\le J_R^{\mathrm{LP}\star}$。最小收益饱和半径定义为 LP 最优面与有限 KL 支撑交集 $\mathcal F_{\mathrm{LP}}^+=\{\mu\in\mathcal F_{\mathrm{clin}}^+\mid r_+^\top\mu=J_R^{\mathrm{LP}\star}\}$ 上的最小轨迹 KL：
   $$d_{\mathrm{KL}}^{\mathrm{sat}}(d_1,d_2) := \min_{\mu\in\mathcal F_{\mathrm{LP}}^+} J_{\mathrm{KL}}(\mu)$$
   - **有限饱和半径存在判据**：$\mathcal F_{\mathrm{LP}}^+\ne\emptyset$ 当且仅当 $J_R^{\mathrm{LP}+}=J_R^{\mathrm{LP}\star}$。若 $\mathcal F_{\mathrm{clin}}^+$ 为空或 $J_R^{\mathrm{LP}+}<J_R^{\mathrm{LP}\star}$（由受限 LP 的对偶上界 $D_{\mathrm{LP}+}<J_R^{\mathrm{LP}\star}$ 严格认证），则不存在有限的收益饱和半径，记 $d_{\mathrm{KL}}^{\mathrm{sat}}=+\infty$。
   - **严格互补最优面约化**：在全支撑 $\mathcal E_+$ 上直接附加 $r_+^\top\mu\ge J_R^{\mathrm{LP}\star}$ 会迫使所有正简约代价边恒满足 $\mu_e=0$ 而落于 $\partial K_{\exp}$，且因 $\tau\to 0^+$ 导致该收益约束的拉格朗日乘子 $\beta=1/\tau\to+\infty$，破坏 Slater 条件与对偶可达性。当有限支撑 LP 与原 LP 同值时，由强对偶性，对受限 LP 的任意最优对偶 $(V^{\mathrm{LP}},\lambda^{\mathrm{LP}})$，令简约代价 $s_e^{\mathrm{LP}}=(B_+^\top V^{\mathrm{LP}}+C_+^\top\lambda^{\mathrm{LP}}-r_+)_e\ge0$，恒等式
     $$J_R^{\mathrm{LP}\star}-r_+^\top\mu = (s^{\mathrm{LP}})^\top\mu + (\lambda^{\mathrm{LP}})^\top(d-C_+\mu)$$
     表明 $\mu\in\mathcal F_{\mathrm{LP}}^+$ 当且仅当 $s_e^{\mathrm{LP}}>0\implies\mu_e=0$ 且 $\lambda_i^{\mathrm{LP}}>0\implies c_i^\top\mu=d_i$。实现从原安全边 LP 的一个最优对偶出发，将互补条件与有限支撑相交，再以相对内部 LP 确定可取正质量的边与可取正值的预算松弛量（见[求解算法](algorithms.md)）。核查从 $\{s:d_{0+}(s)>0\}$ 出发的前向可达闭包后，约化至自封闭最优面子图 $(\mathcal S_{\mathrm{face}},\mathcal E_{\mathrm{face}})$ 及紧/松预算划分 $(\mathcal I_{\mathrm{eq}},\mathcal I_{\mathrm{ub}})$，并保留原始未归一化先验 $\pi_0(e)$ 求解约化指数锥规划：
     $$\begin{aligned}
     \text{(P-SAT-FACE)} \qquad \min_{\mu_f,\nu_f,t_f}\quad & \sum_{e\in\mathcal E_{\mathrm{face}}} t_e \\
     \text{s.t.}\quad & B_f\mu_f=d_{0,f},\qquad H_f\mu_f-\nu_f=0 \\
     & C_{\mathcal I_{\mathrm{eq}}}\mu_f=d_{\mathcal I_{\mathrm{eq}}},\qquad C_{\mathcal I_{\mathrm{ub}}}\mu_f\le d_{\mathcal I_{\mathrm{ub}}} \\
     & (-t_e,\,\mu_e,\,\pi_0(e)\nu_{s(e)})\in K_{\exp},\qquad \forall e\in\mathcal E_{\mathrm{face}}
     \end{aligned}$$
     此时紧预算乘子 $\lambda_{f,i}\in\mathbb R$（$i\in\mathcal I_{\mathrm{eq}}$）可带符号，松预算乘子满足 $\lambda_{f,i}\ge0$（$i\in\mathcal I_{\mathrm{ub}}$）。记最优面先验质量和 $Z_0(s)=\sum_{a:(s,a)\in\mathcal E_{\mathrm{face}}}\pi_0(a\mid s)\in(0,1]$ 与条件归一化先验 $\tilde\pi_0(a\mid s)=\pi_0(a\mid s)/Z_0(s)$，在最优面子 MDP 上以折算即时奖励 $\tilde r(s,a)=\log Z_0(s)-\lambda_f^\top c(s,a)$ 和 $\tau=1$ 求解独立 Soft-Bellman 不动点 $V_f^\star$，即得满足 $-\log Z_0(s)+D_{\mathrm{KL}}(\pi(\cdot\mid s)\Vert\tilde\pi_0(\cdot\mid s))=D_{\mathrm{KL}}(\pi(\cdot\mid s)\Vert\pi_0(\cdot\mid s))$ 的独立对偶下界 $d_{\mathrm{KL}}^{\mathrm{sat}}\ge -(d_{0,f}^\top V_f^\star+d^\top\lambda_f)$。

---

## 四、理论性质跃迁（LP vs EXP）与统一原始–对偶间隙证书

| 理论维度 | 双临床预算 LP | 轨迹 KL 三预算 EXP（$\tau^\star>0$） |
|---|---|---|
| **锥几何结构** | 对称自对偶锥 $\mathbb R_+^M$ | 非对称非自对偶锥 $K_{\exp}^{\lvert\mathcal E_+\rvert}$ |
| **最优策略支撑** | 存在至多 2 个访问状态随机化的最优解 | 可达正先验支撑上全支撑严格正概率 |
| **内层解唯一性** | 可能存在多个内层最优策略 | 固定正温度时逐状态严格凹的正则 Bellman 子问题给出唯一可达策略及占有测度 |
| **对偶函数光滑性** | 分段线性；当最优策略的累计代价向量不同才存在折角 | 在 $\tau>0$ 上连续可微，梯度为预算余量；不自动意味着强凸或耦合迭代收敛 |
| **乘子边际含义** | 最优乘子是预算价值函数的超梯度，在可微处等于边际收益 | KL 最优乘子同理，在可微处给出每 nat 的局部边际存活率收益 |

**独立原始–对偶间隙证书**：对任意精确满足全部预算的可行策略 $\pi$（允许预算取等号）以及任意非负价格，使用精确的固定价格 Bellman 对偶值 $g$，有

$$0\le J_R^\star-J_R(\pi)\le g(\lambda)-J_R(\pi).$$

EXP 的价格向量含 $\tau$，且定义域固定为 $\Pi_+$。实际浮点计算中，预算偏差满足[容差](../assumptions_and_defaults.md#四数值容差与计时口径)仅表示数值验收通过，Bellman 残差达标也不保证近似对偶值严格为上界。因此记录有符号间隙，允许数值量级的负值，并称其为**数值最优性证书**，不宣称无容差的严格次优度保证。

若需严格证书，可在无折扣 SSP 下使用经证明的统一吸收时间上界 $H_{\max}$：若 $\|\widehat V-T\widehat V\|_\infty\le\epsilon_B$，则 $g(\lambda)\le\widehat g(\lambda)+H_{\max}\epsilon_B$，由固定策略评估及 Bellman 最优性得到。对于轻微超额的真实策略占有测度 $\mu$，若有 Slater 见证 $\mu_w$，令各预算偏差 $v_i=[J_i(\mu)-d_i]_+$、见证余量 $s_i=d_i-J_i(\mu_w)>0$，取 $\alpha\ge\max_i v_i/(v_i+s_i)$，则 $\widetilde\mu=(1-\alpha)\mu+\alpha\mu_w$ 满足所有预算（KL 使用凸性）。对修复策略重评后可与修正对偶上界配对；若要涵盖浮点舍入，还须使用经过验证的误差界。以上是理论上的证书增强方案，非当前实验已实施的严格验证。
