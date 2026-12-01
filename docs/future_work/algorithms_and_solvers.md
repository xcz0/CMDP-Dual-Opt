# 求解算法与收敛加速拓展

返回[未来方向总览](README.md) · 现有求解器见[求解算法设计](../theory/algorithms.md)。

---

## 1. LP 主线的末次迭代收敛改造

- **动机**：无正则 LP 下的标准 NPG-PD 因对偶折角在末次迭代存在约 $10^{-3}$ 量级的预算波动。
- **思路**：实现乐观对偶上升（Optimistic NPG-PD / Mirror-Prox）或同伦退火熵正则（Homotopy Entropy Regularization，令 $\tau_k \to 0^+$），在不改变原 LP 目标的前提下检验能否实现末次迭代平稳收敛。
- **验证指标**：与现行 LP NPG-PD 在末 10% 窗口的预算峰峰值与可行检查点对偶间隙对比。

## 2. EXP 线的自适应步长、ALM-EXP 与预处理 ADMM

- **动机**：当前 `npg_pd_exp` 与 `admm_exp` 均使用固定步长/固定 $\rho = 1$；且 `admm_exp` 达到 $10^{-9}$ 双残差后，恢复策略仍有 $5.78\times10^{-8}$ nat 的微小 KL 超额。
- **思路**：
  - 为 `npg_pd_exp` 增加预算无量纲化与自适应/乐观乘子更新；
  - 将 Rockafellar-Wets 增广拉格朗日法推广至三预算 EXP（ALM-EXP）；
  - 为 `admm_exp` 引入矩阵缩放预处理（如 Ruiz equilibration）、自适应罚参数与恢复后热启动抛光（Polishing），消除策略恢复带来的微超额。

## 3. 低维对偶空间二阶法（半光滑牛顿 / L-BFGS）

- **动机**：`exp_cone_solver.refine_prices` 已验证在三维乘子空间直接求解互补条件极其精准（$10^{-10}$ 级间隙），且 $\tau > 0$ 时对偶函数 $g(\lambda_1, \lambda_2, \tau)$ 光滑连续可微。
- **思路**：以三维外层 L-BFGS 或阻尼牛顿法直接最小化 $g(\lambda_1, \lambda_2, \tau)$，每次函数/梯度求值调用 `trajectory_kl_dual`，与内点法 Clarabel、一阶 NPG-PD 和 ADMM 系统对比时间–精度帕累托效率。
