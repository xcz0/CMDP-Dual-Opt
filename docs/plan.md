## 一、双层硬约束 CMDP 的严格数学规划建模

在 `ICU-Sepsis` 环境中，设瞬态生理状态集合为 $\mathcal{S}_{\text{trans}} = \{0, 1, \dots, 712\}$（记 $N = \vert{}\mathcal{S}_{\text{trans}}\vert{} = 713$），终态集合为 $\{s_{\text{dead}}, s_{\text{alive}}\} = \{713, 714\}$，初始状态分布为 $d_0 \in \Delta(\mathcal{S}_{\text{trans}})$。

全文用 $e=(s,a)\in\mathcal E$ 索引安全边，用 $i\in\mathcal I=\{\mathrm{SOFA},\mathrm{dose}\}$ 索引临床代价。代价向量始终按严重器官衰竭滞留步数、加权高剂量暴露步数排列。策略上标 $\pi$ 表示在该策略下评估，上标 $(k)$ 表示外层迭代，$\star$ 表示最优解。

### 1. 第一层：逐状态安全动作集（红线硬约束）

结合官方容许动作集 $\mathcal{A}_{\text{adm}}(s)$ 与真实医生策略 $\pi_{\text{expert}}(a \mid s)$，设定低频截断阈值 $\tau_{\text{hard}}$（如 $0.01$ 或 $0.02$），定义每个状态的安全动作子集：


$$\mathcal{A}_{\text{safe}}(s) = \Big\{a \in \mathcal{A}_{\text{adm}}(s) \;\Big\vert{}\; \pi_{\text{expert}}(a \mid s) \ge \tau_{\text{hard}}\Big\} \cup \Big\{\arg\max_{a \in \mathcal{A}_{\text{adm}}(s)} \pi_{\text{expert}}(a \mid s)\Big\}$$


由此构造合法的状态-动作支撑集 $\mathcal{E} = \{(s, a) \mid s \in \mathcal{S}_{\text{trans}},\; a \in \mathcal{A}_{\text{safe}}(s)\}$，记总决策变量维数 $M = \vert{}\mathcal{E}\vert{}$。所有策略 $\pi$ 必须严格满足 $\operatorname{supp}(\pi(\cdot \mid s)) \subseteq \mathcal{A}_{\text{safe}}(s)$，从根源上杜绝 OOD 致命动作。

### 2. 目标函数与双临床代价定义

在支撑集 $\mathcal{E}$ 上定义即时收益与两项临床代价向量 $r, c_{\mathrm{SOFA}}, c_{\mathrm{dose}} \in \mathbb{R}^M$：

* **主目标（90 天存活概率）**：单步期望即时奖励为一步转移到存活终态的概率：

$$r(s, a) = P(s_{\text{alive}} \mid s, a)$$



当折扣因子 $\gamma = 1$ 时，$J_R^{\pi} = \mathbb{E}_\pi\big[\sum_{t=0}^{T-1} r(s_t, a_t)\big]$ 严格等于患者存活率。
* **约束 1（高危器官衰竭滞留时长，来自 `extras/sofaScores.csv`）**：

$$c_{\mathrm{SOFA}}(s, a) = \mathbb{I}\big(\text{SOFA}(s) \ge \tau_{\text{sofa}}\big) \quad (\text{例如 } \tau_{\text{sofa}} = 10)$$



由于每一步对应 4 小时临床窗口，约束 $J_{\mathrm{SOFA}}^{\pi} \le d_{\mathrm{SOFA}}$ 的物理意义是**患者处于严重多器官衰竭状态的期望滞留时间不超过 $4 d_{\mathrm{SOFA}}$ 小时**。
* **约束 2（高剂量升压药/输液毒性暴露，来自 $5 \times 5$ 动作剂量网格）**：
将动作 $a \in \{0, \dots, 24\}$ 映射为静脉输液等级 $i_{\text{IV}}(a) \in \{0,\dots,4\}$ 与血管升压药等级 $i_{\text{VP}}(a) \in \{0,\dots,4\}$（*实操中需先通过脚本核验 `a // 5` 与 `a % 5` 的对应维度*），定义单步毒性暴露代价：

$$c_{\mathrm{dose}}(s, a) = w_{\text{VP}} \cdot \mathbb{I}\big(i_{\text{VP}}(a) \ge 3\big) + w_{\text{IV}} \cdot \mathbb{I}\big(i_{\text{IV}}(a) \ge 3\big)$$



例如取 $w_{\text{VP}} = 1.0, w_{\text{IV}} = 0.5$（或单纯聚焦高剂量升压药 $w_{\text{VP}}=1, w_{\text{IV}}=0$），$J_{\mathrm{dose}}^{\pi} \le d_{\mathrm{dose}}$ 严格限制整个救治周期内高毒性药物暴露的期望加权步数。

### 3. 原问题：占有测度线性规划（Primal LP）

对任意平稳策略 $\pi$，定义（贴现或无贴现 $\gamma \in (0, 1]$）状态-动作占有测度 $\mu^\pi(s, a) = \mathbb{E}_\pi\big[\sum_{t=0}^{T-1} \gamma^t \mathbb{I}(s_t = s, a_t = a)\big]$。

状态访问测度为 $\nu^\pi(s)=\sum_a\mu^\pi(s,a)$，累计代价为 $J_i^\pi=c_i^\top\mu^\pi$。在 LP 中直接优化占有测度，记决策变量为 $\mu$。安全边到瞬态后继的次随机矩阵 $P_{\mathcal E}\in\mathbb R^{M\times N}$ 的元素为 $P_{\mathcal E}[e,s']=P(s'\mid s,a)$。

定义流量守恒矩阵 $B \in \mathbb{R}^{N \times M}$ 与代价矩阵 $C \in \mathbb{R}^{2 \times M}$：


$$B_{s', (s, a)} = \mathbb{I}(s' = s) - \gamma P_{\mathcal E}[(s,a),s'], \qquad C = \begin{bmatrix} c_{\mathrm{SOFA}}^\top \\ c_{\mathrm{dose}}^\top \end{bmatrix}, \qquad d = \begin{bmatrix} d_{\mathrm{SOFA}} \\ d_{\mathrm{dose}} \end{bmatrix}$$

则双临床指标 CMDP 严格等价于如下有限维线性规划：


$$\begin{aligned} \text{(P)} \qquad \max_{\mu \in \mathbb{R}^M} \quad & r^\top \mu \\ \text{s.t.} \quad & B \mu = d_0 \qquad (\text{Bellman 流量守恒方程}) \\ & C \mu \le d \qquad (\text{双临床风险硬约束}) \\ & \mu \ge 0 \end{aligned}$$

求得最优占有测度 $\mu^\star$ 后，边缘状态访问测度为 $\nu^\star(s) = \sum_{a \in \mathcal{A}_{\text{safe}}(s)} \mu^\star(s, a)$。最优平稳随机策略由下式唯一恢复：


$$\pi^\star(a \mid s) = \begin{cases} \dfrac{\mu^\star(s, a)}{\nu^\star(s)}, & \text{若 } \nu^\star(s) > 0 \\ \pi_{\text{expert}}^{\text{safe}}(a \mid s), & \text{若 } \nu^\star(s) = 0 \text{（不可达状态回退至安全医生策略）} \end{cases}$$

---

## 二、拉格朗日对偶、强对偶性与最优策略结构分析

这部分是《最优化理论》课程报告的核心理论得分点。

### 1. 显式对偶线性规划（Dual LP）

为等式约束 $B\mu = d_0$ 引入自由对偶变量 $V \in \mathbb{R}^N$，为不等式约束 $C\mu \le d$ 引入非负对偶乘子 $\lambda = (\lambda_{\mathrm{SOFA}}, \lambda_{\mathrm{dose}})^\top \in \mathbb{R}_+^2$，构造拉格朗日函数：


$$\mathcal{L}(\mu, V, \lambda) = r^\top \mu + V^\top(d_0 - B\mu) + \lambda^\top(d - C\mu) = d_0^\top V + d^\top \lambda + \big(r - B^\top V - C^\top \lambda\big)^\top \mu$$


对 $\mu \ge 0$ 取上确界，要求括号内系数非正（$B^\top V \ge r - C^\top \lambda$），由此得到极具物理意义的**对偶线性规划**：


$$\begin{aligned} \text{(D)} \qquad \min_{V \in \mathbb{R}^N,\; \lambda \in \mathbb{R}_+^2} \quad & d_0^\top V + \lambda_{\mathrm{SOFA}} d_{\mathrm{SOFA}} + \lambda_{\mathrm{dose}} d_{\mathrm{dose}} \\ \text{s.t.} \quad & V(s) \ge \big(r(s, a) - \lambda_{\mathrm{SOFA}} c_{\mathrm{SOFA}}(s, a) - \lambda_{\mathrm{dose}} c_{\mathrm{dose}}(s, a)\big) + \gamma \sum_{s' \in \mathcal{S}_{\text{trans}}} P_{\mathcal E}[(s,a),s'] V(s'), \quad \forall (s, a) \in \mathcal{E} \end{aligned}$$

对固定的 $\lambda$，流量约束乘子 $V$ 满足复合奖励 $r_\lambda=r-\sum_{i\in\mathcal I}\lambda_i c_i$ 的 Bellman 不等式。取该奖励下的最优状态价值 $V_\lambda^\star$ 即可达到固定乘子的对偶上界 $g(\lambda)=d_0^\top V_\lambda^\star+d^\top\lambda$。最优预算乘子 $\lambda_i^\star$ 给出预算放宽时模型最优收益的边际估值。在最优收益关于预算可微处，$\lambda_i^\star=\partial J_R^\star/\partial d_i$。

### 2. Slater 条件、强对偶性与 KKT 条件

* **可行域与 Slater 条件**：只要存在一个严格可行策略 $\bar{\pi}$（满足 $J_{\mathrm{SOFA}}^{\bar{\pi}} < d_{\mathrm{SOFA}}$ 且 $J_{\mathrm{dose}}^{\bar{\pi}} < d_{\mathrm{dose}}$），原问题 (P) 满足线性规划的强对偶性（即使不满足严格不等式，只要有界可行，LP 依然满足强对偶性；但 **Slater 条件保证了最优对偶乘子集合 $\Lambda^\star$ 有界**，这是后续所有 Primal-Dual 算法收敛证明的必要前提）。
* **强对偶与互补松弛（KKT）**：在最优解 $(\mu^\star, V^\star, \lambda^\star)$ 处，零对偶间隙 $r^\top \mu^\star = d_0^\top V^\star + (\lambda^\star)^\top d$ 成立，且满足两条互补松弛条件：
1. **策略支撑最优性**：若 $\mu^\star(s, a) > 0$，则该动作必使 $Q_{\lambda^\star}(s, a) = r_{\lambda^\star}(s, a) + \gamma \sum_{s'} P_{\mathcal E}[(s,a),s'] V^\star(s')$ 达到最大值 $V^\star(s)$。
2. **预算紧性**：$\lambda_i^\star \big(c_i^\top \mu^\star - d_i\big) = 0$（$i\in\mathcal I$）。



### 3. 关键陷阱预警：最优策略的“有限随机化”与原始-对偶震荡

根据 Altman (1999) 的 CMDP 基本定理（本质是 LP 基本可行解的基变量个数定理）：

> 具有 $m = 2$ 个全局线性约束的表格型 CMDP，必然存在一个最优平稳策略 $\pi^\star$，它在几乎所有状态上都是确定性的，**至多在 2 个状态上进行随机化**（更准确地说，所有状态中超出确定性选择的多余正概率动作总数 $\sum_{s: \nu^\star(s)>0} \big(\vert{}\operatorname{supp}(\pi^\star(\cdot\vert{}s))\vert{} - 1\big) \le 2$）。

**这一结构特征直接解释了为什么简单优化算法会失效**：
记 $\mathbf J_C^\pi=(J_{\mathrm{SOFA}}^\pi,J_{\mathrm{dose}}^\pi)^\top$。当最优解需要随机化时，拉格朗日对偶函数 $g(\lambda) = \max_\pi \big[J_R^{\pi} - \lambda^\top (\mathbf J_C^{\pi} - d)\big]$ 在最优乘子 $\lambda^\star$ 处**不可微（存在折角 / 尖点）**——因为任意微小的乘子扰动 $\lambda^\star \pm \epsilon$ 都会导致内层无约束 MDP 的确定性最优策略在两个顶点策略之间来回跳变！这正是我们要设计增广拉格朗日法（ALM）、镜面下降（NPG-PD）与 ADMM 来加以对比和克服的核心数学动机。

---

## 三、零黑盒手写对比算法套件设计

为了在课程项目中同时展现“RL 策略空间优化”**与**“凸优化占有测度分裂”两大视角，建议构建 **1 个精确基准 + 4 个全手写核心算法**的对照实验体系：

| 算法角色 | 算法名称 | 优化空间 | 核心数学机制 | 预期实验现象与理论看点 |
| --- | --- | --- | --- | --- |
| **Ground Truth** | 精确占有测度 LP（SciPy HiGHS 对偶单纯形法） | 占有测度 $\mu$ | 对偶单纯形法 | 提供机器精度基准 $(J_R^\star, \lambda_{\mathrm{SOFA}}^\star, \lambda_{\mathrm{dose}}^\star)$，测算精确误差与对偶间隙 |
| **算法 1（反面基准）** | **Vanilla Primal-Dual PG (PD-PG)** | 策略参数 $\theta$ | Softmax 策略梯度 + 投影对偶上升 | 暴露稀疏奖励/访问概率不均导致的**梯度病态**与边界**剧烈震荡** |
| **算法 2（RL 几何加速）** | **Natural Policy Gradient PD (NPG-PD)** | 策略空间 $\pi$ | KL 镜面上升（乘法权重更新）+ 对偶上升（可选乐观外梯度版本） | 消除状态访问概率 $\nu^\pi(s)$ 缩放畸变，显著加速收敛；对比**平均迭代（Ergodic）与末次迭代（Last-Iterate）** |
| **算法 3（平滑抗震荡）** | **Augmented Lagrangian NPG (ALM-NPG)** | 策略空间 $\pi$ | Rockafellar-Wets 不等式增广拉格朗日 + NPG 内层求解 | 通过二次增广项平滑不可微的对偶折角，显著抑制双乘子 $(\lambda_{\mathrm{SOFA}}, \lambda_{\mathrm{dose}})$ 耦合震荡与约束超调 |
| **算法 4（纯优化跨界）** | **Occupancy-Space ADMM** | 占有测度 $\mu$ | 变量分裂 + 预缓存 $715 \times 715$ 稀疏 Cholesky 分解 | 极速收敛至高精度可行解，与策略空间算法形成鲜明的复杂度与精度对比 |

下面给出 4 个手写算法的精确迭代公式（全部利用模型精确线性方程评估，零黑盒调包）：

### 公共基础算子：精确策略评估（Exact Policy Evaluation）

对任意给定策略 $\pi$，组装转移矩阵 $P_\pi \in \mathbb{R}^{N \times N}$（其中 $(P_\pi)_{s, s'} = \sum_{a \in \mathcal{A}_{\text{safe}}(s)} \pi(a \mid s) P_{\mathcal E}[(s,a),s']$）及期望奖励/代价向量 $r_\pi, c_{\mathrm{SOFA},\pi}, c_{\mathrm{dose},\pi} \in \mathbb{R}^N$：

1. **求解状态价值函数**（稀疏/稠密 $713 \times 713$ 线性方程，单次耗时约 1~2 ms）：

$$(I - \gamma P_\pi) V_R^\pi = r_\pi, \qquad (I - \gamma P_\pi) V_i^\pi = c_{i,\pi} \;\; (i\in\mathcal I)$$


2. **求解边缘占有测度**（共轭线性系统，仅需对同一矩阵做一次 LU 分解即可复用）：

$$(I - \gamma P_\pi^\top) \nu^\pi = d_0$$


3. **计算动作价值函数** $Q_R^\pi(s,a), Q_i^\pi(s,a)$ 及全局指标 $J_R^{\pi} = d_0^\top V_R^\pi$，$J_i^{\pi} = d_0^\top V_i^\pi$。

---

### 算法 1：Vanilla Primal-Dual Policy Gradient (PD-PG)

对每个状态采用 Softmax 参数化 $\pi_\theta(a \mid s) = \frac{\exp(\theta_{s,a})}{\sum_{a' \in \mathcal{A}_{\text{safe}}(s)} \exp(\theta_{s,a'})}$。在固定乘子 $\lambda^{(k)}$ 下，复合优势函数为 $A_{\lambda^{(k)}}^{\pi^{(k)}}(s, a) = Q_{\lambda^{(k)}}^{\pi^{(k)}}(s, a) - V_{\lambda^{(k)}}^{\pi^{(k)}}(s)$（其中 $Q_\lambda^\pi = Q_R^\pi - \sum_{i\in\mathcal I}\lambda_i Q_i^\pi$）。

* **原始更新（精确策略梯度）**：

$$\theta_{s, a}^{(k+1)} = \theta_{s, a}^{(k)} + \eta_\theta \, \nu^{\pi^{(k)}}(s) \, \pi^{(k)}(a \mid s) \, A_{\lambda^{(k)}}^{\pi^{(k)}}(s, a)$$


* **对偶更新（投影次梯度上升）**：

$$\lambda_i^{(k+1)} = \max\!\Big(0,\; \lambda_i^{(k)} + \eta_\lambda \big(J_i^{\pi^{(k+1)}} - d_i\big)\Big), \quad i \in \mathcal I$$



*病态根源*：当某些危重状态的访问测度 $\nu^{\pi^{(k)}}(s) \sim 10^{-5}$ 或 $\pi^{(k)}(a\vert{}s)$ 接近边界时，梯度几乎消失，导致不同状态的收敛速率相差数个数量级。

---

### 算法 2：Natural Policy Gradient Primal-Dual (NPG-PD / 镜面下降)

用逐状态 KL 散度作为 Bregman 邻近正则（即 Fisher 信息矩阵预条件），完全消去 $\nu^{\pi^{(k)}}(s)$ 与 $\pi^{(k)}(a\vert{}s)$ 导致的梯度消失：


$$\pi^{(k+1)}(\cdot \mid s) = \arg\max_{p \in \Delta(\mathcal{A}_{\text{safe}}(s))} \left\{ \langle p, Q_{\lambda^{(k)}}^{\pi^{(k)}}(s, \cdot) \rangle - \frac{1}{\eta_\pi} D_{\text{KL}}\big(p \,\Vert{}\, \pi^{(k)}(\cdot \mid s)\big) \right\}$$


其闭式解极其简洁优雅（指数梯度 / 乘法权重更新）：

* **原始更新**：

$$\pi^{(k+1)}(a \mid s) = \frac{\pi^{(k)}(a \mid s) \exp\!\big(\eta_\pi Q_{\lambda^{(k)}}^{\pi^{(k)}}(s, a)\big)}{\sum_{a' \in \mathcal{A}_{\text{safe}}(s)} \pi^{(k)}(a' \mid s) \exp\!\big(\eta_\pi Q_{\lambda^{(k)}}^{\pi^{(k)}}(s, a')\big)}, \quad \forall (s, a) \in \mathcal{E}$$


* **对偶更新**：
* *标准版本*：$\lambda_i^{(k+1)} = \max\!\big(0,\, \lambda_i^{(k)} + \eta_\lambda (J_i^{\pi^{(k+1)}} - d_i)\big)$（理论保证平均迭代 $\bar{\pi}^{(K)}$ 以 $O(1/\sqrt{K})$ 收敛，但末次迭代可能围绕边界小幅震荡）。
* *可选加分扩展（Optimistic NPG-PD）*：对偶更新改为乐观预测步 $\tilde{\lambda}_i^{(k)} = \max(0, \lambda_i^{(k)} + \eta_\lambda (J_i^{\pi^{(k)}} - d_i))$ 或引入微弱熵正则 $\tau H(\pi)$，直接对比“无阻尼震荡”与“末次迭代线性/次线性收敛”。



---

对第 $K>0$ 个检查点，取 $h=\lfloor K/2\rfloor$。全程平均与尾平均使用策略更新后的占有测度：

$$\bar\mu^{(K)}=\frac{1}{K}\sum_{k=1}^{K}\mu^{\pi^{(k)}},\qquad
\bar\mu_{\mathrm{tail}}^{(K)}=\frac{1}{K-h}\sum_{k=h+1}^{K}\mu^{\pi^{(k)}}.$$

对任一平均测度 $\bar\mu$，令 $\bar\nu(s)=\sum_a\bar\mu(s,a)$。当 $\bar\nu(s)>0$ 时取 $\bar\pi(a\mid s)=\bar\mu(s,a)/\bar\nu(s)$，零访问状态回退到安全医生策略。第零步检查点的两个平均均取初始占有测度。

归一化 NPG 和 ALM 对正预算使用 $c_i/d_i$ 和单位预算更新内部乘子 $\hat\lambda_i$；复合动作价值及实验记录使用原预算单位下的 $\lambda_i=\hat\lambda_i/d_i$。ALM 的有效乘子在相同单位下换算。

### 算法 3：Augmented Lagrangian NPG (ALM-NPG)

针对不等式约束 $g_i(\pi) = J_i^{\pi} - d_i \le 0$，引入 Rockafellar-Wets 精确增广拉格朗日函数（惩罚参数 $\rho > 0$）：


$$\mathcal{L}_\rho(\pi, \lambda) = J_R^{\pi} - \frac{1}{2\rho} \sum_{i\in\mathcal I} \Big(\big[\lambda_i + \rho (J_i^{\pi} - d_i)\big]_+^2 - \lambda_i^2\Big)$$


对其求关于策略 $\pi$ 的梯度（应用链式法则），可得到一个极其漂亮的结论：


$$\nabla_\pi \mathcal{L}_\rho(\pi, \lambda) = \nabla_\pi J_R^{\pi} - \sum_{i\in\mathcal I} \underbrace{\max\!\Big(0,\; \lambda_i + \rho \big(J_i^{\pi} - d_i\big)\Big)}_{\lambda_{i,\mathrm{eff}}(\pi)} \nabla_\pi J_i^{\pi}$$


这意味着增广拉格朗日内层目标的一阶上升方向，等价于**动态调整有效乘子 $\lambda_{\mathrm{eff}}(\pi)$ 后的标准自然策略梯度**：

* **内层循环**（执行 $T_{\text{in}}$ 步 NPG，如 $T_{\text{in}} = 5 \sim 10$ 步）：
令 $\pi^{(k,0)}=\pi^{(k)}$，并在内层结束时取 $\pi^{(k+1)}=\pi^{(k,T_{\mathrm{in}})}$。

1. 计算当前有效乘子 $\lambda_{i,\mathrm{eff}}^{(k,t)} = \max\!\big(0,\; \lambda_i^{(k)} + \rho (J_i^{\pi^{(k,t)}} - d_i)\big)$；
2. 计算有效动作价值 $Q_{\lambda_{\mathrm{eff}}^{(k,t)}}^{\pi^{(k,t)}} = Q_R^{\pi^{(k,t)}} - \sum_{i\in\mathcal I}\lambda_{i,\mathrm{eff}}^{(k,t)} Q_i^{\pi^{(k,t)}}$；
3. 执行 NPG 更新：$\pi^{(k,t+1)}(a \mid s) \propto \pi^{(k,t)}(a \mid s) \exp\!\big(\eta_\pi Q_{\lambda_{\mathrm{eff}}^{(k,t)}}^{\pi^{(k,t)}}(s, a)\big)$。


* **外层乘子更新**：

$$\lambda_i^{(k+1)} = \max\!\Big(0,\; \lambda_i^{(k)} + \rho \big(J_i^{\pi^{(k+1)}} - d_i\big)\Big), \quad i \in \mathcal I$$



（可根据约束违背衰减情况自适应放大 $\rho_{k+1} = \min(\gamma_\rho \rho_k, \rho_{\max})$）。

---

### 算法 4：Occupancy-Space ADMM（纯优化分裂法）

为不等式约束引入 2 个非负松弛变量 $s \in \mathbb{R}_+^2$，将变量合并为 $x = [\mu^\top, s^\top]^\top \in \mathbb{R}^{M+2}$，构造增广系数矩阵与右端项：


$$A = \begin{bmatrix} B & 0 \\ C & I_2 \end{bmatrix} \in \mathbb{R}^{(N+2) \times (M+2)}, \qquad b = \begin{bmatrix} d_0 \\ d \end{bmatrix} \in \mathbb{R}^{N+2}, \qquad \tilde{c} = \begin{bmatrix} -r \\ 0 \\ 0 \end{bmatrix} \in \mathbb{R}^{M+2}$$


将原问题 (P) 等价改写为 ADMM 标准分裂形式：


$$\min_{x, z \in \mathbb{R}^{M+2}} \; \tilde{c}^\top x + \mathbb{I}_{\{A x = b\}}(x) + \mathbb{I}_{\{z \ge 0\}}(z) \quad \text{s.t.} \quad x = z$$

**核心计算亮点（单次 Cholesky 预分解）**：
由于 $A$ 行满秩（行数为 $N+2 = 715$），矩阵 $G = A A^\top \in \mathbb{R}^{715 \times 715}$ 严格对称正定。迭代前**仅需做一次 Cholesky 分解** $G = L L^\top$（耗时 $< 5\text{ ms}$），之后每一步 ADMM 迭代只需极轻量的三角回代与逐元素截断：

1. **$x$-更新（线性等式约束二次规划，精确闭式解）**：

$$w^{(k)} = z^{(k)} - u^{(k)} - \frac{1}{\rho_k}\tilde{c}$$


$$\text{解线性方程 } (L L^\top) y_{\mathrm{proj}}^{(k+1)} = A w^{(k)} - b, \qquad x^{(k+1)} = w^{(k)} - A^\top y_{\mathrm{proj}}^{(k+1)}$$


2. **$z$-更新（非负象限欧氏投影）**：

$$z^{(k+1)} = \max\big(0,\; x^{(k+1)} + u^{(k)}\big)$$


3. **缩放对偶变量更新**：

$$u^{(k+1)} = u^{(k)} + x^{(k+1)} - z^{(k+1)}$$



第 $k+1$ 步的等式约束乘子估计为 $\rho_k y_{\mathrm{proj}}^{(k+1)}$。前 $N$ 项为流量约束乘子 $V^{(k+1)}$，后两项为预算乘子估计 $\lambda_i^{(k+1)}$。基准实验将预算乘子估计投影到非负正交象限，再求固定乘子对偶上界。

---

## 四、实验设计维度与代码模块架构规划

### 1. 拟重点展示的 5 组核心数值图表（直接对齐答辩评委关注点）

1. **收敛精度对比图（Log-scale）**：展示 4 种手写算法的目标次优度 $\vert{}J_R^{\pi^{(k)}} - J_R^\star\vert{}$ 随迭代次数 / 挂钟时间（Wall-clock Time）的衰减曲线。
2. **约束违背与震荡抑制图**：分别绘制约束 1（SOFA）与约束 2（药物毒性）的实时偏差 $J_i^{\pi^{(k)}} - d_i$，直观对比 PD-PG/NPG-PD 的边界震荡与 ALM-NPG/ADMM 的平稳收敛。
3. **二维对偶乘子相图（$(\lambda_{\mathrm{SOFA}}^{(k)}, \lambda_{\mathrm{dose}}^{(k)})$ Phase Portrait）**：这是双约束实验最出彩的可视化——在 $(\lambda_{\mathrm{SOFA}}, \lambda_{\mathrm{dose}})$ 平面上画出精确最优乘子 $(\lambda_{\mathrm{SOFA}}^\star, \lambda_{\mathrm{dose}}^\star)$，叠加各算法的乘子迭代轨迹，直观呈现“螺旋震荡”与“直指最优点”的几何差异。
4. **临床收益-安全 Pareto 曲面 / 切片前沿**：扫描不同的 $(d_{\mathrm{SOFA}}, d_{\mathrm{dose}})$ 组合，画出存活率 $J_R^\star(d_{\mathrm{SOFA}}, d_{\mathrm{dose}})$ 的三维曲面及二维等高线，并在图上标出**真实医生策略 $\pi_{\text{expert}}$**、**随机策略**与**无约束最优策略 $\pi_R^\star$** 的坐标，用数据证明 CMDP 能在比医生更安全的区域内依然显著提升存活率。
5. **稀疏性与结构验证表**：验证 LP 最优解的随机化状态个数确实 $\le 2$，并与策略空间算法收敛到的近最优策略做 KL 距离与存活率对比。
