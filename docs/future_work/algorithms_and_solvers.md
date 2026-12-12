# 求解算法与收敛加速拓展

返回[未来方向总览](README.md) · 现有求解器见[求解算法设计](../theory/algorithms.md)。

---

## 1. 双预算 LP 的策略空间鞍点算法与对偶相图（已完成）

乐观 NPG-PD 已实现原尺度与预算归一化的预测–校正更新。默认 ICU 实例给出九组各 5,001 次精确策略评估的对照，包含固定与退火弱熵 NPG。报告列出末次价格到同支撑精确 LP 参考点的距离、两项预算偏差的尾窗峰峰值、末次可行性及最高收益可行检查点的独立 Bellman 间隙。[等评估次数实测](../results.md#3-等评估次数的末次策略与对偶相图) · [二维对偶相图](../figures/dual_phase.png)

## 2. EXP 线的自适应步长、ALM-EXP 与预处理 ADMM

- **动机**：当前 `solvers/exp/npg_pd.py` 与 `solvers/exp/admm.py` 均使用固定步长/固定 $\rho = 1$；且 `solvers/exp/admm.py` 达到 $10^{-9}$ 双残差后，恢复策略仍有 $5.78\times10^{-8}$ nat 的微小 KL 超额。
- **思路**：
  - 为 `solvers/exp/npg_pd.py` 增加预算无量纲化与自适应/乐观乘子更新；
  - 将 Rockafellar-Wets 增广拉格朗日法推广至三预算 EXP（ALM-EXP）；
  - 为 `solvers/exp/admm.py` 引入矩阵缩放预处理（如 Ruiz equilibration）、自适应罚参数与恢复后热启动抛光（Polishing），消除策略恢复带来的微超额。

## 3. 低维对偶空间二阶法（半光滑牛顿 / L-BFGS）

- **动机**：`solvers/exp/certificates.py` 中的 `refine_prices` 已验证在三维乘子空间直接求解互补条件极其精准（$10^{-10}$ 级间隙），且 $\tau > 0$ 时对偶函数 $g(\lambda_1, \lambda_2, \tau)$ 光滑连续可微。
- **思路**：以带非负边界约束的 L-BFGS-B、投影/阻尼牛顿法等直接最小化 $g(\lambda_1,\lambda_2,\tau)$，每次函数/梯度求值调用 `trajectory_kl_dual`；正温度区间使用光滑性，零温度边界单独处理（可能需要次梯度或活跃集方法）。与 Clarabel、一阶 NPG-PD 和 ADMM 对比统一验收精度下的时间。

## 4. 锥投影全域核查与严格数值认证

- 核查指数锥投影固定搜索区间的全域误差，覆盖极端曲面比值与锥/极锥边界；考虑自适应括区及尺度相关 Moreau 残差验收。
- 分离 ADMM 停机、恢复策略预算可行性和最优性验收；研究统一吸收时间界修正 Bellman 上界及与 Slater 占有测度混合的可行性修复，若要求严格证书则验证数值误差界。
