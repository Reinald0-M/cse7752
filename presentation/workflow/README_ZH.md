# Original B0 与 P1 的光谱分解流程

该图仅比较 B0 与已重建的 P1，不包含 P2。它是代码逻辑示意图，没有加入新实验或虚构结果。

## 如何读图

两者都从一个混合光谱和单元素参考光谱字典出发，反推出各元素的非负贡献，再通过前向模型重建光谱。

- **B0**：先将混合光谱插值到参考能量网格；用 AsLS 扣除混合光谱背景并截断负值；对校正后的混合谱及各参考谱分别按通道总和归一化；用非负 Ridge 得到贡献系数。重建的是经过预处理的归一化光谱。
- **P1**：保留混合光谱的原始观测计数；准备同一套参考字典并保守重采样到观测网格；在前向模型中同时加入仪器响应和非负样条背景；通过 Poisson 似然联合估计元素幅度、背景和有界响应参数，再进行固定响应下的系数细化以及高相干候选的 BIC 剪枝。重建的是包含背景的观测计数均值。

P1 模型：

\[
y_i\sim\mathrm{Poisson}(\mu_i),\qquad \mu=R_\theta(Da)+B\beta,\qquad a,\beta\ge 0.
\]

R 包含能量偏移、增益、额外展宽、硅逃逸及低能拖尾；这些响应参数带边界。低能拖尾的尺度固定，不是额外拟合自由度。参考标准自身已有仪器展宽，P1 加的是额外响应，不是先将标准反卷积为理想谱。

## 图中需要准确理解的地方

1. **B0 的 Ridge 是 L2 正则化，不是显式 L1 稀疏回归。** B0 拟合不要求系数和为 1；显示的相对贡献是在拟合后归一化的。
2. **B0 在最大系数大于零时，以最大系数的 10% 作为元素判定阈值。** 它不等于混合物浓度为 10%，也不是总贡献的 10%。未达到显示阈值的拟合系数仍参加总谱重建。
3. B0 仅对混合光谱做 AsLS 背景扣除；参考光谱是负值截断后按面积归一化，并未同样做 AsLS。
4. **P1 是数值逆问题求解器，不是训练好的神经网络。** 非负 NNLS 用于初始化，JAX 自动微分支持有界 L-BFGS-B 联合优化。P1 的 Poisson 目标没有附加 L1 或 L2 惩罚；BIC 用于另一步模型选择。
5. P1 先得到保留候选的拟合结果，再分支输出重建谱和元素推断。Fisher 不确定度及固定的逐元素经验阈值用于报告检测结果，不是另一个生成重建光谱的步骤。BIC 只检查有限的高相干候选剪枝，不是全局最优支持搜索。
6. P1 的系数表示观测能量窗内的元素信号贡献计数；B0 的系数表示预处理空间内的光谱权重。二者都不能直接称为 ppm，质量分数或化学浓度。
7. 图中的 RMSE 分别在各自拟合的空间计算，**不能直接用未统一尺度的 B0 和 P1 RMSE 作公平性能比较**。展示时若做归一化，观测、总拟合、各元素和背景须使用同一个观测尺度，不能每条曲线独立缩放。
8. Poisson 是 P1 的工作观测模型；若观测经过重采样形成非整数或相关计数，不能宣称严格的独立 Poisson 数据生成。Fisher 误差和经验检测结论具有近似、条件性，不能写成已证明的总体置信保证。

## 讲解时可以直接使用

“Both methods estimate non-negative elemental contributions from a measured mixture and a reference dictionary. B0 removes the background, normalizes the spectra, and fits a non-negative Ridge model. P1 keeps the observed counts and jointly estimates the elemental signal, background, and detector response using a Poisson likelihood. The fitted contributions support both spectrum reconstruction and element reporting.”

## 依据与范围

- B0：`src/signal-decomp.py`，基线提交 `eb407052d00bbc8ca026a202933d7d8e7fbbb5d6`。
- P1：已重建的 `poisson_decomp_core.py`、`forward_model.py`、`phase1_frozen_empirical.json`；接受基线 `d875cea4b014c682c62f13de56373ce7e557aa6a`。
- 本图按本次项目中已核验过的实现逻辑整理，没有运行模型、修改数据或改动 acceptance harness。

## 文件

- PNG：直接用于展示。
- SVG：矢量版本，便于调整图中文字、颜色和布局。
- PDF：单页矢量版本。
- `draw_workflow.py`：可复现上述三种图像的源文件，依赖 Matplotlib。
