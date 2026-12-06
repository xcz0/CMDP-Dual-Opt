# 核心库测试

使用 pytest 和 Hypothesis，在合成 ICU 表与吸收型 CMDP 上验证核心库。测试可以离线运行，合成表写入 pytest 临时目录。

| 类型 | 验证内容 | 主要用例 |
|---|---|---|
| 集成 | 从合成 ICU 表加载模型，分别求解双预算 LP 与三预算 EXP，并覆盖统一 `python -m experiments` 全部 7 个子命令与 `--plot-only` 管线验收。 | [加载到策略重评](test_integration.py)、[实验 CLI 冒烟](test_experiments_cli.py) |
| 功能 | 校验表缓存复用、安全动作、剂量权重、医生策略回退、非法输入、轨迹对偶认证、临床基线、弦距肘点、局部动作限幅、零 KL 半径和不可行预算。 | [数据加载](test_env_loader.py)、[LP 求解器](test_lp_solvers.py)、[EXP 求解器](test_exp_solvers.py)、[轨迹认证与分析](test_analysis_and_trace.py) |
| 回归 | 固定小模型覆盖不可达状态的访问量舍入、二元 KL 边界和极端锥射线。另验证锥证书失败时返回的状态，以及 ADMM 达到迭代上限时返回策略与末次诊断的一致性。 | [MDP 算子](test_mdp_ops.py)、[指数锥投影](test_exp_projection.py)、[求解器回归](test_exp_solvers.py) |
| 性质 | 对随机吸收型模型验证 Bellman 方程、占有测度与策略恢复、对偶界和梯度、预算单调性。指数锥投影覆盖 Moreau 分解、幂等性、正齐次性与非扩张性。 | [合成实例生成器](strategies.py)、[MDP 算子](test_mdp_ops.py)、[指数锥投影](test_exp_projection.py) |

LP ADMM 在解析实例上必须收敛到已知最优解。随机实例按实际终止状态验收：收敛时比较精确 LP 收益与预算，达到步数上限时核对终止步数和残差。两种状态下都用返回策略重算收益和代价。

## 运行方式

```bash
OPENBLAS_NUM_THREADS=1 uv run python -m pytest -q
OPENBLAS_NUM_THREADS=1 HYPOTHESIS_PROFILE=ci uv run python -m pytest -q
```

[Hypothesis 配置](conftest.py)中，默认每条性质测试最多生成 40 个样本，确定性的 `ci` 配置为 50 个，`thorough` 配置为 120 个。部分求解器测试单独设置样本数。
