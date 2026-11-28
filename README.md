# CMDP-Dual-Opt

约束马尔可夫决策过程的对偶优化与收敛性分析——以临床重症序贯决策为例

数学模型、算法和实验设计见 [项目计划](docs/plan.md)。

## 目录结构

```text
data/                             # 数据表及 extras/
src/icu_sepsis_cmdp/
├── env_loader.py                 # 数据加载、动作网格核验、安全动作集及模型矩阵
├── mdp_ops.py                    # Bellman 方程、精确策略评估及占有测度
├── plotting.py                   # 收敛、约束违背、乘子轨迹和 Pareto 前沿绘图
└── solvers/
    ├── lp_exact.py               # SciPy HiGHS 基准及对偶验证
    ├── pd_pg.py                  # 原始–对偶策略梯度
    ├── npg_pd.py                 # 自然策略梯度原始–对偶法
    ├── alm_npg.py                # 增广拉格朗日自然策略梯度
    ├── admm_lp.py                # 占有测度空间 ADMM
    └── exp_cone_solver.py        # 预留的指数锥求解模块
experiments/
├── data_audit.py                 # 数据核验与预算可行域分析
├── benchmark.py                  # 求解器基准与收敛日志
└── pareto_scan.py                # 双预算 Pareto 网格扫描
```

目前各模块和实验脚本只定义职责。后续实现将按该结构组织。
