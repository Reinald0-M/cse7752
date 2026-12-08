# 归一化光谱分解展示（新版）

本版按反馈突出elemental decomposition/unmixing，并统一归一化尺度、加入RMSE。它沿用此前阶段一P1的固定样例与已保存拟合，只改展示和派生指标；没有重新拟合、训练、调整阈值或改动原始计数。旧图、原缓存与科学结果保留。

## 这次改了什么

1. 主图突出主要元素分量及Other、背景，实测谱和总重建谱作为分解一致性对照。
2. 实测、总重建、所有元素曲线和背景共同除以同一条实测谱的最大值；没有分别把每条曲线峰值强制设为1。
3. 下排显示归一化残差，在旁边标出整条谱的RMSE。它是一条谱的一个标量，未把逐点差值误叫成RMSE曲线。
4. 侧栏显示各分量占全部重建计数的份额，含Other与Background，不将其解释为质量分数或ppm。

## 归一化与RMSE定义

对某条谱的全部N个观测能道，令 `s = max(observed)`。所有谱曲线共用这个s：

- `observed_normalized = observed / s`
- `fitted_normalized = fitted / s`
- `component_normalized[e] = component[e] / s`
- `background_normalized = background_derived / s`
- `residual_normalized = (observed - fitted) / s`
- `RMSE_normalized = sqrt(mean(residual_normalized**2))`

重建峰高若超过实测最大值，允许归一化值超过1，不进行裁剪。RMSE对该条谱的完整观测能窗求平均，并非局部窗口或全队列平均；真实原计数RMSE与s也保存在数据/检查中。

因此，上排的分解关系仍成立：所有归一化元素分量加归一化背景，等于归一化总重建。残差为正表示实测高于重建，负值表示重建高于实测。

## 三个固定个例的RMSE

| 数据集（row0） | 实测峰值尺度s | 归一化RMSE | 原计数RMSE |
|---|---:|---:|---:|
| NIST1640a | 356708 | 0.00721079 | 2572.14536 |
| NIST1643f | 180402 | 0.00862221 | 1555.46364 |
| TXRF train | 275939 | 0.00757767 | 2090.97449 |

这些是按观测峰值归一化的谱差异，不是成分或浓度百分比误差，也不能将1−RMSE称为准确率。

## 侧栏贡献份额的定义

每个元素的份额为 `100 * sum(component[e]) / sum(fitted)`，背景也使用同一个总重建计数分母。图上列出原固定规则的top5暂定检出元素，其他所有拟合元素（包括未达到检出阈值者）汇入Other。Top5 + Other + Background的原始份额合计100%，只差浮点余量；图中显示值经过四舍五入，相加可能有末位舍入差。

这叫share of reconstructed counts。它衡量模型解释的光谱计数贡献，不是化学组成或浓度分数。背景仍为保存均值减去全部元素分量的derived background，未声称重获原B样条参数。

## 样例和统计范围

三个真实案例仍为NIST1640a、NIST1643f和TXRF train各自原始顺序第0行，未重新按拟合优劣挑选。它们是固定个例，不代表全队列平均表现。原个例/队列中位D/dof分别为113.4579/306.9010、65.3295/114.2590、75.8539/303.3180；更换展示指标不抹去原始失配诊断。

合成辅助页仍来自既有独立clean-validation第0行，只比较Ti/Cr/Tm的贡献系数；其缓存未保存总重建均值与背景，因此不画合成总谱或对应RMSE。真值与全部估计系数共同除以同一个真实元素净计数总量，不分别归一化预测来掩盖误差。其他未显著检出但幅度非零的估计保留。原合成拟合达到400次迭代上限，未报告收敛，图中仍予标明。

## 如何解释这些图

本版展示模型如何将观测谱解释为多个元素信号和背景，重建误差作为一致性检查。较小的归一化RMSE不单独证明元素识别准确，也不能代替组成真值、浓度标定或真实误报率验证。主谱/残差采用线性归一化坐标，因此不能把本版视觉差异直接与旧版symlog图比较成模型提升。

真实完整成分尚未获得认证；P1的检出采用经验工作阈值，额外95%置信界标准仍未通过。本次没有生成声称95%覆盖的误差带，也没有产生新的正式验收结果。

## 可直接发给队友的英文说明

“We now emphasize elemental decomposition. All spectral curves use the observed-spectrum maximum as a common scale. The lower panels show normalized residuals, with one RMSE value computed over the full observed spectrum. The side bars show shares of reconstructed counts, including other fitted signal and background; these are spectral contributions, not concentration fractions.”

## 文件与复现

`data/`保留原值并增加归一化数组、贡献份额与元数据；`checks/`记录尺度/RMSE/加性闭合和源文件未变检查；`src/`为派生数据和绘图代码；`plots_final/`含新版PNG、SVG、单页PDF与图册。绘图命令见绘图README，输出应指向新的目录。

数据来自此前已保存的CSE7752_Preliminary_Reconstruction_Assets.zip（SHA256：098841a9e63a6afe85ecc79e9be305b2424e3357b1bef3743a2687e1f20a9c85），原图和源数据未被覆盖。原模型代码、B0、原实验数据与验收harness均未改动。
