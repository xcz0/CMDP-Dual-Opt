# 测试说明

在仓库根目录执行 `uv sync` 后运行。pytest 使用临时目录中的合成 ICU 表和小型吸收 CMDP，无需下载官方数据。

```bash
uv run ruff check src experiments tests
uv run ruff format --check src experiments tests
# 可选的静态类型检查
uv run pyright

export OPENBLAS_NUM_THREADS=1
# 数学性质、解析解与核心回归
uv run python -m pytest -q --ignore=tests/test_experiments_cli.py
# 实验与重绘冒烟测试
uv run python -m pytest -q tests/test_experiments_cli.py
# 确定性运行全套测试
HYPOTHESIS_PROFILE=ci uv run python -m pytest -q
```

[Hypothesis 配置](conftest.py)为每条性质测试默认生成至多 40 个样本，`ci` 为 50 个，`thorough` 为 120 个。部分求解器测试用 `@settings` 指定样本上限。[随机实例生成器](strategies.py)通过保留吸收概率构造瞬态模型，以见证策略的代价加松弛量生成可行预算。

| 测试 | 核心判据 |
|---|---|
| [数据与端到端重评](test_env_loader.py) | 动作筛选、剂量、吸收性、医生回退，以及从合成表到 LP 和 EXP 策略重评的解析实例 |
| [MDP 算子](test_mdp_ops.py) | Bellman 方程、流平衡、策略恢复、有限支撑约化与扩展、访问加权 KL、固定价格对偶界与包络梯度 |
| [临床 LP](test_lp_solvers.py) | 独立对偶与 KKT、逐项放宽预算的单调性、条件动作限幅、PD-PG 梯度、NPG-PD 占有测度平均、ALM-NPG 乘子、ADMM-LP 解析最优解 |
| [轨迹 KL 与 ADMM](test_exp_solvers.py) | Slater、锥和 Bellman 证书、零先验与零半径、KL 放宽与 LP 极限、NPG-PD-EXP 和 ADMM-EXP 的二元解析边界、两类 ADMM 的残差和终止策略 |
| [KL 半径](test_kl_radii.py) | 最小可行与饱和半径的次序、最优面退化、预算缩放、近并列收益、不可达支撑和证书不确定性 |
| [指数锥投影](test_exp_projection.py) | Moreau 分解、极端射线、幂等性、正齐次性与非扩张性 |
| [二阶法](test_exp_second_order.py)、[机制分析](test_stability.py) | Hessian、活跃集、零温度混合、镜面更新与局部谱的有限差分复核 |
| [分析与轨迹](test_analysis_and_trace.py) | 原单位对偶界、各检查点单次认证、奇偶步尾平均、分组尾窗、首次与末点验收、并列最优可行点、实际评估次数、Pareto 单调性、局部限幅 |
| [绘图数据](test_plotting.py) | 检查重复检查点会报错，验证不同策略变体的曲线保留各自的原始值和更新顺序 |
| [实验冒烟](test_experiments_cli.py) | 运行 9 个子命令，检查逐次计时中位数、零半径和调整列顺序后的重绘。对 6 个出图命令及等评估模式，删除全部预期图片后用不存在的数据目录执行 `--plot-only`，核查当次产物能独立重绘 |

输入测试用合成表覆盖读表约定、模型结构和外部接口的数学定义域。内部算子用有效的模型、数组和热启动结果验证数学性质。求解器测试区分原始异常传播、数值证据不足和已证不可行，检查异常能否原样传出，避免依赖报错措辞。

随机 ADMM 实例达到步数上限时核查终止步和残差，收敛时再与精确解比较。两种情况都重评返回策略。使用官方表比较不同实现时，见[跨版本复核](../docs/reproduction.md#跨版本复核)。
