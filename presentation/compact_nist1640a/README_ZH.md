# NIST 1640a：用于结果 slide 的紧凑分解图

## 使用

- `plots/NIST1640a_P1_Compact.png`：4032 × 1056 高清图片，适合直接插入 PowerPoint/Slides。
- `plots/NIST1640a_P1_Compact.svg`：可缩放矢量图，保留文字对象，适合继续编辑。
- `plots/NIST1640a_P1_Compact.pdf`：单页矢量版本。
- `plots/Preliminary_Results_Slide_Preview.png`：按上传 slide 的空白位置摆放后的预览。
- `plots/Preliminary_Results_Slide_Preview.pdf`：原 slide 截图作为背景、新绘图作为矢量内容的摆放预览；原上半页表格不是重新生成的可编辑表格。

建议横向占 slide 宽度约 94%，保持 3.818∶1 的宽高比，不单独压缩高度。上传 slide 为 1244 × 709；预览中放置区域为 x=36、y=314、宽=1170、高≈306.43，底部未遮住校徽。

## 版式改动

1. 原 16∶9 图改为约 3.8∶1 的横向图，缩小外边距和标题区。
2. 左侧保留完整观测能窗的元素分解、观测和总拟合；下方紧贴归一化残差。
3. 图例移入主图右上角的空白区。
4. 标题 22 pt、坐标轴标签约 18–19 pt、主要刻度 17 pt、图例 15.5 pt、贡献数字 17.2 pt、RMSE 17.5 pt。
5. 右侧贡献条形图改为紧凑布局；`Other elements` 缩写为 `Other`。
6. RMSE 直接放进残差图；删除原图的重复长标题，详细说明保存在本文件。

## 科学内容保持不变

- 固定案例：P1、NIST 1640a、原始 row 0，不按拟合优劣重新挑样本。
- 使用已保存的归一化数据，不导入求解器，不重新拟合，不调整阈值。
- 完整观测能窗：1.5016–14.4916 keV，共 1300 个能道；不裁掉低能或高能残差。
- 同一尺度 s = max(observed) = 356708 用于观测、拟合、全部元素和背景。
- 下方曲线为 `(observed - fitted)/s`；它是逐通道残差，不是逐点 RMSE。
- RMSE = 0.007210786858920084，显示为 0.007211，仍在完整观测窗计算。
- 条形图为各分量占总重建计数的比例；包含所有拟合元素（非 top5 者归入 Other）和背景，合计 100%。不是 ppm 或化学质量分数。
- 元素名仍为 provisional model assignments；真实完整组成没有得到认证。较小的峰值归一化 RMSE 不等于元素组成准确，也不抹去该案例原有的 deviance/dof≈113.458。
- 背景沿用已保存总拟合减去所有元素分量的 derived background，没有重新拟合背景参数。

数据来源为此前交付的 `CSE7752_Normalized_Decomposition_Assets.zip`，SHA256：

`b4235047a58b3f152e117cc0dec827e6f83f46eadc7fc8d0894b46777c7c841c`。

`checks/display_validation.json` 保存源文件 SHA、数值闭合、原文件未变、图例位于图内、文字未超出画布等核查结果。没有修改 B0、模型代码、原始实验数据或 acceptance harness。

## 复现绘图

依赖 Python、NumPy、Matplotlib、PyMuPDF（`fitz`）。在解压目录运行：

```bash
python src/draw_compact_decomposition.py --data data/real_nist1640a_row0000.npz --slide source/slide_reference.png
```

源图 PDF 和上传 slide 的副本保存在 `source/`，用于对照原版和复现摆放预览。绘图源数据的副本位于 `data/`；所有原上传文件均未修改。
