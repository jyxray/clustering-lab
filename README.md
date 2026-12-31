# Clustering Lab：从直觉到 V5（零调参 2D/3D 无监督聚类实验）

从“画个小圆慢慢扩、两两距离平方 ÷ 点数”这一条最朴素的直觉出发，通过**发现短板 → 提炼哲学公理 → 翻译成数学 → 真图验证与单元测试**，一步步迭代出零逐题调参、尺度不变、同时支持二维与三维的 **V5 统一聚类引擎**（`algo_v5_final.py`）。

![V5 最终版 8 大 2D 基准实测图](outputs/fig20_v5_5step_pipeline_visual.png)

## 演进路线（V0 → V5）

| 版本 | 核心文件 | 解决的痛点与新增公理 |
| :--- | :--- | :--- |
| **V0** | `algo_radius_variance.py` | 忠实实现“扩圆 + 最小合并离散度打分”，利用恒等式 $Q - \|S\|^2/m$ 瞬间算 SSE |
| **V1** | `algo_radius_variance.py` | **尺度不变性**：引入第 $k$ 近邻本地尺子 $s_i$，$\tilde d(i,j)=d(i,j)/\sqrt{s_i s_j}$，打通不同密度团块与 100 点同心圆 |
| **V2** | `algo_v2_philosophy.py` | **诚实门控 + 双向互认**：加入 Hopkins 拒识检验、Mutual k-NN + 共享近邻 SNN + 核心尺子竞争归属，拦截桥接与背景噪点 |
| **V3** | `algo_v3_suite.py` | **方向感 + 多视角**：加入局部最小二乘切线距离（2D/3D 通用）与核密度峰顶视角，3D 双环/双螺旋（`N=1000`）直达 `ARI = 1.000` |
| **V4** | `algo_v4_unified.py` | **统一自动选视角**：自适应 $k(N)\approx0.9\sqrt{N}$、批量矩阵特征值切线、可变带宽连续 Mean-Shift、透明 3 行无监督裁判 |
| **V5** | `algo_v5_final.py` | **精度与速度终极打磨**：OpenBLAS `float32` SNN 加速 + 按需执行（提速 14~20×）、共线断带缝合 + 稳健截尾直线归位（`anisotropic` `0.985`）、峰顶引导公平边界（`overlap` `0.837`） |

![V4 到 V5 优化三连跳](outputs/fig19_v5_breakthroughs_before_after.png)

## 五道核心关卡（`cluster_v5(points)`）

1. **诚实拒识（Hopkins 检验）**：$H < 0.58$ 直接返回“无法聚类”，不强行切分随机点。
2. **局部体检（批量切线 PCA）**：为每个点拟合局部主轴方向，得出整张图的中位长宽比。
3. **自适应互认骨架（BLAS SNN）**：按 $k=\max(9,\operatorname{round}(0.9\sqrt{N}))$ 找互认且共享邻居的铁杆核心，孤立点仅使用核心点自己的尺子度量。
4. **按需专项救急**：
   - 若细长/弯曲（中位长宽比 $\ge 2.6$）：启用「局部切线 + 共线无缝缝合 + 去 15% 歪点稳健直线归位」；
   - 若连通视角合为 1 团：启用「可变带宽 Mean-Shift 找山顶 + 公平竞争边界」。
5. **透明输出**：返回推荐视角、选择原因、Hopkins 得分、耗时与已计算的候选视角。

## V5 最终基准战绩（零调参 · `seed = 42`）

| 数据集 | 自动视角 | 簇数 `K` | **V5 `ARI`** | 耗时 (`ms`) |
| :--- | :--- | ---: | ---: | ---: |
| `2D uniform (100)` | 诚实拒识 | 0 | 拒识 | 2.1 |
| `2D blobs (100)` | 互认连通 | 4 | **0.973** | 3.5 |
| `2D moons (100)` | 互认连通 | 2 | **0.980** | 3.3 |
| `2D circles (100)` | 切线+归位 | 2 | **1.000** | 6.0 |
| `2D vary_density (100)` | 互认连通 | 3 | **0.985** | 3.3 |
| `2D bridge (100)` | 互认连通 | 2 | **0.866** | 3.2 |
| `2D bg_noise (100)` | 互认连通 | 3 | **0.856** | 4.8 |
| `2D overlap (100)` | 峰顶+公平边界 | 3 | **0.837** | 12.7 |
| `2D anisotropic (100)` | 切线+归位 | 3 | **0.985** | 7.0 |
| `2D spirals (100)` | 诚实拒识 | 0 | 拒识 | 2.2 |
| `2D/3D uniform (1000)` | 诚实拒识 | 0 | 拒识 | ~50 |
| `2D blobs / moons / circles (1000)` | 互认连通 | 4 / 2 / 2 | **1.000** | ~205 |
| `3D blobs / rings / helix (1000)` | 互认连通 | 4 / 2 / 2 | **1.000** | ~200–233 |

![V3 局部切线版三维点云效果](outputs/fig15_v3_3d_showcase.png)

![V0 到 V3 全景成绩单](outputs/fig16_v0_to_v3_scoreboard.png)

## 快速运行与复现

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 运行全部 32 个单元测试
python -m unittest discover -p "test_*.py" -v

# 重新生成 V5 对比图与实测数据
python visualize_v5_final.py
```

## 为什么做这个设计？

- **不默认调用 `scikit-learn`**：全部聚类核心、ARI、Hopkins 检验、PCA 切线、Mean-Shift 与缝合逻辑均由纯 NumPy 手写，每一步内部状态都可直接可视化。
- **独立本地随机源**：所有数据集生成器均使用 `np.random.default_rng(seed)`（Hopkins 默认种子 `104729`，避免与常见测试种子 `42` 碰撞）。
- **严谨的测试边界**：测试不仅验证精度，也验证尺度不变性、不修改调用方矩阵、随机分布拒识以及 `N=1000` 性能上限（`< 1000 ms`）。
