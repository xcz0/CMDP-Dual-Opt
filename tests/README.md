# 测试体系说明

本目录包含面向核心库 [`src/icu_sepsis_cmdp/`](../src/icu_sepsis_cmdp/) 的纯 `pytest` + `hypothesis` 自动化测试套件。所有测试均基于解析小型模型或随机生成的合成吸收型 CMDP 运行，**不依赖本地 `ICU-Sepsis` CSV 数据表，也不耦合 [`experiments/`](../experiments/) 的命令行归档或绘图流程**。

---

## 一、目录结构与模块覆盖

| 文件 | 角色 / 覆盖范围 |
|---|---|
| [`conftest.py`](conftest.py) | 注册 Hypothesis Profile（`default` / `thorough` / `ci`），提供共享解析模型夹具（`one_step_model`、`sequential_model`、`binary_model`、`two_state_model`）及合成表目录工厂 `make_loader_dir` |
| [`strategies.py`](strategies.py) | Hypothesis 属性生成器与通用辅助函数（`make_model`、`policy_from_logits`、`exp_cone_violation`） |
| [`test_env_loader.py`](test_env_loader.py) | `env_loader.py`：动作剂量编码双射（Hypothesis）、禁用动作掩码与剂量权重、零医生质量安全回退、非吸收性校验与非法超参拦截 |
| [`test_mdp_ops.py`](test_mdp_ops.py) | `core/`（`evaluation`、`kl`、`duals`）：`evaluate` 流守恒/Bellman 方程/`recover_policy` 往返一致性、`state_softmax` 平移不变性与 `-inf` 掩码、`trajectory_kl` 与 `with_kl=True` 一致性、`fixed_price_dual` 弱对偶与确定性枚举对齐、`trajectory_kl_dual` 弱对偶/Boltzmann 闭式解与包络梯度 |
| [`test_exp_projection.py`](test_exp_projection.py) | `solvers/exp/projection.py`：三维指数锥欧氏投影 Moreau 正交分解（含跨数量级缩放与极端射线）、原始锥与极锥 KKT 几何成员关系、幂等性、正齐次性、非扩张性与非法输入拦截 |
| [`test_lp_solvers.py`](test_lp_solvers.py) | LP 求解器（`solvers/lp/`）：`exact` 强对偶/KKT/Altman 有限随机化/`action_caps` 条件限幅、`pd_pg` 有限差分单步梯度、`npg_pd` 均匀/尾平均占有测度守恒、`alm_npg` 单步有效乘子更新、`normalize=True` 缩放等价性，以及 `admm` 固定/自适应超松弛收敛至 `exact` |
| [`test_exp_solvers.py`](test_exp_solvers.py) | EXP 求解器（`solvers/exp/`）：`cone_exact` 强对偶/KKT/Bellman 间隙/KL 半径单调性/大半径 LP 极限/零先验与不可达状态保护、`slater_witness` 严格可行见证、`certificates.refine_prices` 活性 KL 价格精修、`npg_pd` 大半径匹配 LP `npg_pd` 与未来 KL 镜面更新、`admm._AffineProjection` 约化稀疏投影对齐显式稠密解，以及活性 KL 边界收敛与领域守卫 |

---

## 二、Hypothesis 生成器设计不变量

[`strategies.py`](strategies.py) 通过构造性策略直接生成合法良态实例，避免高拒绝率过滤：

1. **严格吸收性保障（`absorbing_models`）**：每条边到瞬态状态的转移概率行和严格限制在 $\le 0.85$（退出至吸收态概率 $\ge 0.15$），确保对任意策略 $\pi$ 均满足 $\|P_\pi\|_\infty \le 0.85 < 1$、线性系统 $(I - \gamma P_\pi)$ 必然良态可逆，同时覆盖多步环路、不可达状态（`d0[s] == 0`）、零先验动作（`expert[e] == 0`）与 $\gamma \in (0, 1]$。
2. **构造性可行 LP 实例（`feasible_lp_instances`）**：先采样合成模型与见证策略 $\pi_w$，再在真实代价 $c(\pi_w)$ 上叠加严格非负裕量生成临床预算 `budgets`，确保测试集 100% 可行。
3. **构造性 Slater 严格可行 EXP 实例（`feasible_exp_instances`）**：从正先验支撑策略出发（与安全先验凸组合），同时叠加严格正的临床与轨迹 KL 裕量，确保 Clarabel 稳定收敛并通过全部 KKT 与 Bellman 证书验收。
4. **Moreau 正交锥对（`moreau_cone_pairs`）与随机点（`cone_points`）**：按指数锥光滑边界参数方程（$k \in [-35, 35]$）、平坦面、内点、极锥内点与原点构造正交对并施加跨数量级缩放（$10^{[-10, 10]}$），系统验证三维指数锥投影的几何公理。

---

## 三、运行方式与 Profile 配置

[`conftest.py`](conftest.py) 注册了以下 3 组 Hypothesis Profile（默认激活 `default`，均关闭 200ms `deadline` 限制；也可通过环境变量 `HYPOTHESIS_PROFILE` 指定）：

| Profile | `max_examples` | 特性 | 适用场景 |
|---|---|---|---|
| `default` | 40 | 平衡覆盖度与执行速度（重型收敛测试局部设为 12–20） | 日常开发快速回归 |
| `thorough` | 120 | 3 倍随机采样强度 | 深度属性探索与发布前压力验证 |
| `ci` | 50 | `derandomize=True`（确定性随机种子） | 稳定可复现回归检查 |

常用命令：

```bash
# 运行默认测试套件
OPENBLAS_NUM_THREADS=1 uv run python -m pytest -v

# 切换高强度或确定性 Profile，并查看 Hypothesis 统计信息
OPENBLAS_NUM_THREADS=1 uv run python -m pytest --hypothesis-profile=thorough -q
OPENBLAS_NUM_THREADS=1 uv run python -m pytest --hypothesis-profile=ci --hypothesis-show-statistics

# 静态检查与格式校验
uv run ruff check src experiments tests
uv run ruff format --check src experiments tests
```
