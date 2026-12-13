# 测试说明

使用 pytest 和 Hypothesis，在合成 ICU 表与吸收型 CMDP 上验证核心库和实验命令。测试可以离线运行，合成表与实验产物均写入 pytest 临时目录。

| 类型 | 验证内容 | 主要用例 |
|---|---|---|
| 集成 | 从合成表加载模型，求解 LP 与 EXP，并独立重评策略。运行全部 9 个实验子命令，用当次产物验证 6 个 `--plot-only` 入口，比较 Pareto 串行和并行结果。 | [加载到策略重评](test_integration.py)、[实验 CLI](test_experiments_cli.py) |
| 功能 | 验证安全动作筛选、剂量权重、医生策略回退、局部动作限幅、零 KL、不可行预算、最小可行/饱和 KL 半径（含预算单位缩放、近并列收益、零先验不可达、强制零占有量、重复预算行及不确定的不可行状态）以及公共正先验支撑缩减与正则化单步/精确内层机制。检查当前轨迹 CSV 的列顺序、布尔值与缺失值，以及图表中的存活率百分比、前沿重复点与谱图重绘。 | [数据加载](test_env_loader.py)、[LP 求解器](test_lp_solvers.py)、[EXP 求解器](test_exp_solvers.py)、[三维对偶 Hessian、活跃集与零温度混合](test_exp_second_order.py)、[KL 边界半径](test_kl_radii.py)、[稳定性机制与局部谱](test_stability.py)、[轨迹与分析](test_analysis_and_trace.py)、[CSV 与绘图](test_csv_and_plotting.py) |
| 回归 | 固定实例覆盖不可达状态的访问量舍入、二元 KL 边界、极端锥射线、证书失败，以及平衡点解析线性化与精确/单步内层局部谱半径的有限差分复核。ADMM 覆盖首步收敛、日志间隔内收敛和迭代用尽，核对重评次数、双残差及返回策略，检查每次求解只分解一次矩阵、每步批量投影全部可达锥，并拒绝非有限松弛量残差。绘图覆盖无可行检查点时导出间隙图，CLI 覆盖原生参数解析对无效输入的拒绝。 | [MDP 算子](test_mdp_ops.py)、[指数锥投影](test_exp_projection.py)、[求解器回归](test_exp_solvers.py)、[稳定性机制与局部谱](test_stability.py)、[CSV 与绘图](test_csv_and_plotting.py)、[实验 CLI](test_experiments_cli.py) |
| 性质 | 对随机吸收型模型验证 Bellman 方程、占有测度与策略恢复、对偶界和梯度、预算单调性、正则镜面上升梯度与数值差分一致性，以及 $d_{\mathrm{KL}}^{\min}/d_{\mathrm{KL}}^{\mathrm{sat}}$ 排序与可行/饱和相变。指数锥投影覆盖 Moreau 分解、幂等性、正齐次性与非扩张性。 | [合成实例生成器](strategies.py)、[MDP 算子](test_mdp_ops.py)、[指数锥投影](test_exp_projection.py)、[KL 边界半径](test_kl_radii.py)、[稳定性机制与局部谱](test_stability.py) |

LP ADMM 在解析实例上必须收敛到已知最优解。随机实例按实际终止状态验收：收敛时比较精确 LP 收益与预算，达到步数上限时核对终止步数和残差。两种状态下都用返回策略重算收益和代价。

## 运行方式

```bash
OPENBLAS_NUM_THREADS=1 uv run python -m pytest -q
OPENBLAS_NUM_THREADS=1 HYPOTHESIS_PROFILE=ci uv run python -m pytest -q
```

[Hypothesis 配置](conftest.py)中，默认每条性质测试最多生成 40 个样本，确定性的 `ci` 配置为 50 个，`thorough` 配置为 120 个。部分求解器测试单独设置样本数。
