# 光谱逆问题重建与评价报告

本报告记录新重建代码，不声称找回历史阶段一 `330da19`、阶段二 `fcd8f61`。旧报告和数值保存在 `history/`，旧源码及原始运行数组仍不可获取；新实验独立存放，失败版本也保留。最终闭环核查确认106个保护对象（104个原数据文件、B0及原样验收脚本）均未改。

**结论：重建P1通过原样正式验收并保留为稳定版本；重建P2同时未通过空元素经验校准（Zn 2/1899>0.001）和正式S1 F1门槛（0.8743<0.90），不接受为改良版本。** P2真实均值仅小幅改善，检出减少不代表成分更准。P1标签为`rebuild-phase1-accepted`（`d875cea`）；P2失败结果完整保留于`rebuild-phase2-evaluated-not-accepted`（最终源码`826b22e`）。最终测试实际为159 passed、2 skipped，共161项。

## 1. 模型与决策

B0先扣AsLS背景、截负、总量归一，再做非负Ridge并以最大权重的10%判定。已知字典后，改良问题是从原始计数反演成分和探测器参数，不需要重新搜索符号表达式。新模型采用 Poisson 似然、非负元素幅度和联合非负三次 B 样条背景；守恒响应包括偏移、增益、Fano 展宽、Si 逃逸及低能尾。加权 NNLS 初始化后，用 JAX 梯度及有界 L-BFGS-B 联合优化，再精化固定响应的系数。该流程是科学结构化优化器，没有训练端到端网络。若真实输入经重分箱产生分数计数或通道相关性，Poisson仅作工作似然；拟合优度不等于组成真值。

检测结合相干簇 BIC 反向选择、联合背景/nuisance 的活跃 Fisher 信息及 `phi=max(1,D/dof)`。数值 guard 令 `SE≥sqrt(phi×窗口内元素计数)`，防止极小幅度被截断后产生伪小标准误；它不是边界估计、偏差或支持集选择下的覆盖率定理。公开 `coef/stderr` 均为观测窗口内净计数，非 ppm；窗口损失单独记录。Fisher标准误仍条件于已选择支持集，元素替代的不确定性未完整量化。

## 2. 原样正式评价：B0、重建P1与重建P2

证据分别为P1的`outputs/rebuild_phase1_official_01/results/acceptance_report.json`及evaluation树P2的`outputs/rebuild_phase2_official_01/results/acceptance_report.json`。两次均每场景200谱、种子2026，B0各项逐值相同。P1退出0；P2退出1，stdout唯一FAIL为S1 F1低于0.90。S0是原字典生成的干净参考，P1仍有inverse-crime局限；S1固定+15 eV偏移、6.4 keV处25 eV额外sigma和1% Si逃逸；S2随机扰动，harness响应独立实现。Si不计入检出评分。

| 场景 | 模型 | Precision | Recall | F1 | FP/谱 |
|---|---|---:|---:|---:|---:|
| S0 | B0 | 0.5504 | 0.7763 | 0.6441 | 2.410 |
| S0 | P1 | 0.9986 | 0.9382 | 0.9674 | 0.005 |
| S0 | P2实验 | 0.9985 | 0.8553 | 0.9213 | 0.005 |
| S1 | B0 | 0.4931 | 0.7712 | 0.6016 | 3.325 |
| S1 | P1 | 0.9948 | 0.9154 | 0.9534 | 0.020 |
| S1 | P2实验 | 0.9895 | 0.7831 | 0.8743 | 0.035 |
| S2 | B0 | 0.5040 | 0.7476 | 0.6021 | 3.075 |
| S2 | P1 | 0.9974 | 0.9151 | 0.9545 | 0.010 |
| S2 | P2实验 | 0.9896 | 0.8002 | 0.8849 | 0.035 |

| 场景/模型 | 微量 <2%召回 | 次要 2–10%召回 | 主要 >10%召回 | 系数中位绝对log误差 | 拟合秒 | 中位D/dof |
|---|---:|---:|---:|---:|---:|---:|
| S0/B0 | 0.0704 | 0.5734 | 0.9766 | — | — | — |
| S0/P1 | 0.5915 | 0.9266 | 0.9958 | 0.003197 | 125.6 | 1.0112 |
| S0/P2实验 | 0.3662 | 0.8028 | 0.9533 | 0.005085 | 201.2 | 1.0197 |
| S1/B0 | 0.0814 | 0.5787 | 0.9880 | — | — | — |
| S1/P1 | 0.5698 | 0.8780 | 0.9940 | 0.006240 | 139.8 | 1.0152 |
| S1/P2实验 | 0.3372 | 0.6732 | 0.9158 | 0.008975 | 217.6 | 1.0264 |
| S2/B0 | 0.0652 | 0.5347 | 0.9780 | — | — | — |
| S2/P1 | 0.5435 | 0.8939 | 0.9940 | 0.006342 | 138.4 | 1.0161 |
| S2/P2实验 | 0.3804 | 0.6980 | 0.9279 | 0.010402 | 215.5 | 1.0374 |

“—”表示脚本未提供，不能补造。正式系数误差仅统计真值占比≥2%、有限且正的估计，会排除漏报/零估计；真值是响应前计数，输出为窗口内计数，存在边缘损失差异。因此该数不是完整浓度准确率。开发工具另提供保留全部正真值、漏检视为零的窗口内miss-aware误差。

P1的S0/S1/Ga必需门槛及S2数值目标均达到。P2的S0、FP/谱及Ga检查达到对应数值门槛，但S1失败；S2 F1=0.8849达到0.88数值目标，两次实际均未加`--strict`。P2三个场景的召回与F1均低于P1，不能以仍优于B0或低FP称为成功改良。P1与P2各场景耗时均超过60秒软目标；相同种子的比较并不消除编译/机器负载等计时条件差异。

历史比较只来自已保存记录，不是旧代码复现：

| 场景 | 历史 P1 F1 | 历史 P2 F1 | 历史 P2 FP/谱 |
|---|---:|---:|---:|
| S0 | 0.9568 | 0.9516 | 0.045 |
| S1 | 0.9203 | 0.8585 | 0.585 |
| S2 | 0.9324 | 0.8849 | 0.350 |

## 3. 校准资格与缓存使用边界

校准 1,000 条（901002）、独立验证 5,000 条（901003）；在读取验证分数前冻结逐元素阈值 `nextafter(max(10,2×校准空分数最大值),+∞)`。初次候选存在极小系数标准误数值异常，未修正的早期阈值不用于当前检出。新 guard 只改变输出不确定度；冻结 AST 等价证明及逐数组检查支持复用连续拟合缓存，不能写成对修正版重新做了 6,000 次完整拟合。

70 个逐元素经验 FPR 均≤0.001；最差 Mn 为 4/4743=0.000843348。额外预声明的单侧 95% Clopper–Pearson 上界门槛未过：19/70 失败，最大上界 0.001928852。原 `failed_candidate.json` 原样保留，`confidence95_passed:false`。任务给出了 FPR 目标但未规定此置信界；采用同一阈值作为 empirical-only 工作配置，是更强条件失败后明确披露的发布政策选择，不是通过了原先的严格校准门槛，也不保证总体 FPR。

最终失败记录中的 `validation_scores_or_truth_read:false` 是冻结字段的错误继承；最终误报计算和独立核查实际已读取验证分数/absence。原文件不重写，由独立核查、工作配置和本报告纠正解释。置信界逐元素、非同时保证；干净模拟结论不外推到扰动/真实谱。

## 4. 真实谱与残差诊断

缓存纠正输出：`outputs/rebuild_phase1_guard_real_empirical_only_01/results/`。SE/z/present 经 guard 与原冻结阈值处理；系数、拟合均值、deviance、dof 和 nuisance 字节不变。正式全新运行的真实统计也与之相符。

| 数据集 | n | 中位 D/dof | 中位检出数 | Ga检出 | 收敛数 |
|---|---:|---:|---:|---|---:|
| nist-1640a-restr.csv | 9 | 306.901 | 11 | 9/9 | 9/9 |
| nist-1643f-restr.csv | 9 | 114.259 | 11 | 9/9 | 8/9 |
| train_raw.csv | 138 | 303.318 | 8 | 非内部标准验收 | 124/138 |

D/dof 仍为百量级，且部分拟合未收敛；检出均属 provisional。Ga 检出不证明其他元素、混合比例或浓度正确。两份 NIST 各选不同 sample 的首条（原顺序 0/3/6），共六张原始计数/拟合及 signed-deviance 残差图，避免按残差挑好案例。

完整 156 谱诊断位于阶段二工作树 `outputs/rebuild_phase2_diagnostics_phase1_01/results/`：1,590 个逐谱/队列峰、12,958 个能量匹配、903 个正负 lobe 对。队列中位残差在 1640a 的约 6.272/6.402/6.532 keV、1643f 的 3.582/3.692/3.792 keV、train 的 3.212/3.312/3.412 keV 呈相邻正负结构，提示位置/宽度/背景失配方向，不能唯一归因。匹配使用原提供的 xraylib 能量表、Si 逃逸及最多八个强谱极大的 36 对和峰；候选常重叠，不证明元素。正 bump 的 sigma=0.04 keV 是显式任意诊断宽度；条件 deviance 降幅不相加、不构成显著性或模型接受证据，不自动加入成分。

## 5. 阶段二：实现完成，校准与S1正式门槛均失败

v2 将 91 份原标准构建为 89 系列原子/68 元素，保留完整 4096-bin 原生源网格，再做响应和观测裁切；元素汇总含系列协方差。Rh_L/Ru_L 因污染参考证据排除，不代表样本无 Rh/Ru。Ag_L 的 2.5 eV 网格相位守恒对齐；只在新参考形状准备时记录并去除负参考值，观测计数不裁负。未造线强度、未加系列比例先验。实际网格可见面积<5%的原子按 provenance 排除。

full-native 参考版单独保留。下面仅是其自生成开发集结果（种子902001派生，每场景n=20，显式临时阈值；开发流与正式种子不同，仍共享部分前向组件），不是正式验收、校准或与P1的配对比较：

| 场景 | F1 | FP/谱 | 窗口内 miss-aware 中位相对误差 | 收敛数 | 拟合秒 |
|---|---:|---:|---:|---:|---:|
| S0 | 0.9204 | 0.35 | 0.00507 | 4/20 | 60.56 |
| S1 | 0.9480 | 0.00 | 0.01316 | 2/20 | 58.80 |
| S2 | 0.9399 | 0.45 | 0.00918 | 1/20 | 61.79 |

full-native检查点曾通过131项测试。经独立数学审查，生产默认采用`source_probability_tolerance=1e-12`的有界源窗，冻结模型140项测试通过。误差界只针对固定幅度/响应参数、精确算术中的期望观测向量L1运输量；不覆盖浮点误差、独立优化所得参数、FPR或浓度。

有界版本仍是开发数据：与full-native的S0/S1/S2输入和真值数组逐字节相同（`matched_development_inputs.json`），n=20/场景：

| 场景 | 有界F1 | FP/谱 | miss-aware中位相对误差 | 收敛数 | 拟合秒 |
|---|---:|---:|---:|---:|---:|
| S0 | 0.9455 | 0.20 | 0.00537 | 1/20 | 25.67 |
| S1 | 0.9419 | 0.00 | 0.01309 | 4/20 | 20.32 |
| S2 | 0.9508 | 0.40 | 0.00800 | 1/20 | 22.92 |

完整开发运行墙钟为70.40秒，对应full-native为182.69秒，仅是该固定输入/配置的实测记录，不构成正式速度目标或总体加速保证。两组非线性优化结果并不完全相同；小的运输算子误差界不保证优化轨迹、支持集与阈值判定相同。开发收敛率仍低，不能据F1判定已充分优化。

### 5.1 完整真实队列：原冻结阈值的失败资格实验结果

P2连续拟合来源为`outputs/rebuild_phase2_real_01/results/summary.json`（156谱，科学配置指纹`85e0401d…`）。独立evaluation分支的`outputs/rebuild_phase2_real_experimental_01/results/summary.json`已用原冻结阈值重判定，退出0。后处理只改`present`，原NPZ及`present_uncalibrated`保留；SE、coef、raw_z、均值、D/dof、nuisance与其他原数组逐字节相同，未重拟合。

| 数据集 | P1中位D/dof | P2中位D/dof | 下降 | P1中位检出 | P2实验中位检出 | P2优化success |
|---|---:|---:|---:|---:|---:|---:|
| nist-1640a-restr.csv | 306.901 | 284.301 | 7.36% | 11 | 9 | 9/9 |
| nist-1643f-restr.csv | 114.259 | 107.190 | 6.19% | 11 | 8 | 9/9 |
| train_raw.csv | 303.318 | 302.099 | 0.40% | 8 | 7 | 126/138 |

P1检出使用阶段一经验工作阈值；P2使用验证前冻结、经验资格已失败的阶段二阈值，均为真实谱provisional判定。P2在临时z=10时的11/12/8变为9/8/7，仅是同一缓存的固定阈值重判定。两份NIST的Ga均9/9；未知组成下，检出数减少不等于误报减少或成分更准确。D/dof只下降约7.36%/6.19%/0.40%，至今不支持“真实数据实质改善”目标已满足。

全部产物保留`failed_empirical`、`empirical_target_passed:false`、`evaluation_only:true`、`accepted_model:false`，不发布通过profile，不提供总体/真实FPR或浓度保证。6张图仍取不同sample首条0/3/6，题注明失败空元素验证、threshold-only及no refit。

数值诊断另存`fitted_parameter_diagnostics.json`：额外sigma64在9/9、9/9、137/138谱停在零附近；这不是仪器零分辨率。1640a投影梯度∞范数中位约7.35e-3，另两组约1.95e-5。SciPy success不保证精确最优；CDF插值结点及nuisance边界非光滑，一侧投影梯度大也不能直接判定Clarke-KKT失败。需专门的方向/邻域数值检查。

已检查的NIST row3图及队列残差仍有强峰正中心/负翼结构，提示优先审查响应宽度、能量坐标及离散响应，不证明遗漏了具体元素。P2同样完整诊断156谱，得到1590峰、12988能量匹配和896正负对；这些是描述性候选数，不是组成或改良验收。六张图仍按不同sample首条0/3/6选择。

inks 新增 `--emax 25`，写全新文件；原默认六个产品在同环境测试中字节一致。新窗口为 1.5016–24.9916 keV，并非完整原生 0–41 keV，损失仍记录：

| 新产品 | 谱数 | 相对原生总计数保留率 |
|---|---:|---:|
| xrf_inks_exp1_full_raw.csv | 130 | 50.03% |
| xrf_inks_exp2_full_raw.csv | 119 | 76.06% |
| xrf_inks_exp3_full_raw.csv | 109 | 99.95% |

### 5.2 预定经验频率资格未通过

校准1000条（种子902002）、独立验证2000条（902003）已完成，运行退出1并保存`failed_empirical_candidate.json`。阈值在验证前按同一配方冻结；未更改样本数、种子、阈值或源码，也不以四舍五入判通过。独立只读审核的77项完整性检查全通过，没有协议或来源漂移。

| 项目 | 实际结果 |
|---|---|
| 预定逐元素经验FPR目标 | 每元素≤0.001 |
| 通过元素 | 67/68 |
| 失败元素Zn | 2/1899=0.001053185887>0.001 |
| 跨元素机会总FP；零FP元素 | 7；62/68 |
| 描述性单侧CP95上界 | 最大0.003311572638；0/68低于目标，不是通过证书 |
| 连续拟合优化success | 校准287/1000；验证568/2000 |

P2失败直接来自预定经验频率标准，与P1“经验频率通过、额外CP界未过”不同；`empirical_target_passed:false`及失败记录原样保留，不发布通过profile。干净模拟本身也不给真实谱、总体FPR、同时覆盖或浓度保证。失败后继续评估同一固定预测器是显式研究决策：仅在独立`rebuild/phase2-evaluation`分支记录原样harness及真实重阈值的负面证据，不改变main/P1严格资格检查，不调参补过线。

### 5.3 最终决策与测试

原样正式评价已完成，S0/S1/S2 F1为0.921332388/0.874251497/0.884920635，S1失败独立于上述Zn经验校准失败。失败后的同一冻结预测器评价仅提供负面证据，不把失败资格重命名为通过。保留P1稳定入口及全部P2代码、数组、失败记录和复现资源，下一轮从可核查版本继续改进。

最终测试记录`outputs/rebuild_phase2_final_tests_01/record/stdout.txt`实际为159 passed、2 skipped（161 collected），pytest内部36.41秒、记录器墙钟37.66秒，退出0。两项skip来自`tests/test_empirical_entry.py`：E源树未包含原P1的冻结源文件及严格失败证书运行证据，因此条件核查跳过；不是JAX缺失。P1原运行证据另保留，skip不等同这两项重新验证通过。接口测试通过也不抵消科学评价失败。

## 6. 资源、保全与复现

| 实际运行 | 墙钟 | wait4峰值 KiB |
|---|---:|---:|
| 原6,000条连续拟合（1000+5000） | 3240.4 s | 1,251,608 |
| P1完整正式验收（600合成+156真实） | 482.24 s | 866,868 |
| full-native开发（60合成） | 182.69 s | 1,304,376 |
| P2完整真实拟合（156，单worker/CPU8） | 378.02 s | 700,324 |
| P2空元素校准/验证（1000+2000，8workers，退出1） | 2550.48 s | 1,114,464 |
| P2真实残差诊断 | 2.23 s | 138,408 |
| P2实验性真实缓存重阈值 | 2.81 s | 116,004 |
| P2原样正式评价（退出1） | 738.18 s | 998,468 |
| 最终测试（159通过、2跳过） | 37.66 s | 674,500 |

均为CPU、每worker单BLAS线程；P2真实记录是单worker且亲和CPU8，不能直接拿其墙钟与P1正式多worker片段作速度结论。wait4 是最大单进程 RSS，不是并发进程树内存合计。原连续拟合用八 worker，正式入口默认四 worker。无需 GPU。4–8 核/16 GB 可作预算起点而非实测最低需求；换机器需重新测时。

实际缓存后处理源码以运行时快照`f7d1dacd…`及输入哈希留存，后纳入`3ba7b76`；不能仅靠运行记录中的旧HEAD推断当时新增工具。后续`b057870`仅修正实验profile的记录元数据及精确旧recorder回退，原core/forward与harness不变。正式运行使用`754b61a`，最终测试使用`b057870`；最终源码`826b22e`相对后者仅改3份说明文档，数值核心与响应哈希一致。

源码归档为固定基线 `eb407052…` 上的增量 bundle，附全部新改文件、运行数组、失败记录、任务包和逐文件哈希。恢复时先只取得基线，确认新 commit 不存在，再导入归档并核查保护文件；存储恢复/启动检查不同于科学验收。

| 已保存归档 | SHA256 | 恢复范围 |
|---|---|---|
| `CSE7752_phase1_accepted_source_results.zip` | `28675090915dd1c69ddf75fe381408108d72499c798063bd54251adaa63748c0` | commit `01439c5`，467成员、46个新增改动文件，保护项核查通过 |
| `CSE7752_phase2_fullnative_source_resources.zip` | `0fb1aefe4d22294e3cdf1585be8df4b06bc983b7da0128ff287ec02242e5b93d` | commit `254b2f2`，138成员、72个新增改动文件；仅参考实现，非P2验收 |
| CPU wheelhouse | `2d806998987c5b08bb97e6fb81caf4ae404528857c8fe37e0e0a592347866dfa` | 34锁定包，干净venv离线安装、pip check、CPU JAX float64/JIT/梯度及B0启动通过 |

依赖为 CPython 3.12/Linux x86_64（部分 wheel 需 glibc≥2.28）；不含解释器/OS，不是 Mac wheel 集。Mac 可保存源码，运行需匹配平台依赖并单独验证。旧partial/failed归档保留；当前README、资源索引及`docs/rebuilt_phase2_evaluation.md`已按最终失败状态更新。最终P2交付包命名为`CSE7752_phase2_evaluated_source_results.zip`，其外部SHA及恢复核查记录随交付清单提供。未推送或开 PR。

复现实验使用新输出目录；先按归档 `RESTORE.md` 核验 bundle/成员 SHA，再按 `environment/README.md` 建环境。P1 稳定树执行：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python -m pytest -q tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python eval/acceptance_eval.py --repo . --n 200 --out outputs/my_new_reproduction
```

保存 exact argv/种子/配置/源码与数据哈希、stdout/stderr、时间和退出码；`tools/run_recorded.py` 可作外层记录。任务之外的浓度/ppm 回归及未授权推送不在本轮范围。

## 7. 团队仍需确认

TXRF 标签0/1/2及NIST sample1/3/5含义；官方NIST认证值与来源；Rh/Ru标准能否重测；是否有同仪器、同条件、可靠成分/浓度真值；inks时间/点位配对与不同beam是否可比较。缺失认证值、线强度和响应标定不凭记忆补造。下一轮优先处理真实均值失配、优化收敛和相干元素替代，再评估更复杂模型。

## 附录：相对原基线的全部新增/改动文件

以下逐项对应最终源码`826b22e`相对`eb407052…`的git diff；A为新增，M为原文件的兼容性扩展。共92个路径；B0及原数据不在改动项中。运行目录内的大量NPZ、JSON、图、日志和失败证据另由归档逐成员SHA清单覆盖，不能只保留本报告。

| 文件 | 变更 | 说明 |
|---|---|---|
| `PLAN.md` | A | 批准的重建步骤与保护要求。 |
| `REBUILD_README.md` | A | 最终入口、P1稳定/P2不接受资格及复现说明。 |
| `REBUILD_RESOURCE_INDEX.md` | A | 最终源码、数据、运行及依赖资源索引。 |
| `configs/datasets/inks_exp1_full.yaml` | A | exp1仪器条件配置。 |
| `configs/datasets/inks_exp2_full.yaml` | A | exp2仪器条件配置。 |
| `configs/datasets/inks_exp3_full.yaml` | A | exp3仪器条件配置。 |
| `configs/datasets/txrf_real.yaml` | A | TXRF候选/可见性物理约定。 |
| `configs/development_background12.json` | A | 12节点开发对照。 |
| `configs/development_background36.json` | A | 36节点开发对照。 |
| `configs/evidence/phase2_failed_null_validation/failed_empirical_candidate.json` | A | 原样经验验证失败记录，含Zn超标和全部逐元素摘要。 |
| `configs/evidence/phase2_failed_null_validation/frozen_thresholds_unvalidated.json` | A | 读取验证前冻结的逐元素阈值及协议原样副本。 |
| `configs/evidence/phase2_failed_null_validation/run_manifest.json` | A | 完整1000/2000校准验证运行状态、来源及耗时副本。 |
| `configs/evidence/phase2_failed_null_validation/validation_start_spec.json` | A | 验证开始前的冻结SHA、种子、样本量和配置原样副本。 |
| `configs/phase1_frozen_empirical.json` | A | 失败置信界下披露的固定经验工作阈值。 |
| `configs/phase1_production_uncalibrated.json` | A | P1初始显式阈值配置。 |
| `configs/phase1_real_recording.json` | A | P1逐谱缓存记录配置。 |
| `configs/phase2_failed_evaluation_preparation.json` | A | 失败后研究决策及原入口/物理源/字典/配置哈希证明；非发表等价证明。 |
| `configs/phase2_frozen_experimental.json` | A | 校准失败后仅供评价的原冻结阈值；不更改连续预测器，accepted_model=false。 |
| `configs/phase2_production_uncalibrated.json` | A | P2原校准拟合配置，显式临时阈值；不是通过的检测profile。 |
| `configs/phase2_real_recording.json` | A | P2完整156谱真实拟合配置，显式临时z=10；已记录连续结果。 |
| `data/txrf-bruker-standards/dict_v2_provenance.json` | A | 原文件哈希、污染/可见性排除及坐标约定。 |
| `data/txrf-bruker-standards/txrf_std_dict_v2.csv` | A | 新系列字典，不覆盖原CSV。 |
| `data/xrf-inks/xrf_inks_exp1_full_raw.csv` | A | 新exp1扩展能区原始计数。 |
| `data/xrf-inks/xrf_inks_exp2_full_raw.csv` | A | 新exp2扩展能区原始计数。 |
| `data/xrf-inks/xrf_inks_exp3_full_raw.csv` | A | 新exp3扩展能区原始计数。 |
| `data/xrf-inks/xrf_inks_full_provenance.json` | A | beam筛选、源文件、窗口损失及产品哈希。 |
| `docs/PHASE2_SOURCE_SUPPORT_BOUND.md` | A | 完整源参考与默认epsilon=1e-12有界源窗的运输界及不适用范围。 |
| `docs/rebuilt_phase1_evaluation.md` | A | P1正式数值与限制。 |
| `docs/rebuilt_phase2_evaluation.md` | A | 最终P2正式、校准、真实数据结果及不接受结论。 |
| `docs/rebuilt_phase2_fullnative_checkpoint.md` | A | P2参考实现检查点及成本风险。 |
| `environment/README.md` | A | 平台及离线恢复方法。 |
| `environment/environment_manifest.json` | A | 环境版本及来源。 |
| `environment/offline_restore_verification.json` | A | 干净离线环境验证。 |
| `environment/preserved_resources.json` | A | 依赖和早期源码保存标识。 |
| `environment/requirements-rebuild-lock.txt` | A | 34项实际锁定依赖。 |
| `environment/wheelhouse_manifest.json` | A | 离线wheel逐文件SHA。 |
| `eval/acceptance_eval.py` | A | 原样referee副本，SHA固定。 |
| `history/README.md` | A | 旧结果不等于旧源码恢复的声明。 |
| `history/historical_metrics.json` | A | 历史比较数值。 |
| `history/historical_results_20261129.docx` | A | 保留历史可编辑报告。 |
| `history/historical_results_20261129.pdf` | A | 保留历史报告。 |
| `outputs/rebuild_phase0_20261129_r1/acceptance/acceptance_report.json` | A | Phase0原基线验收数值留档。 |
| `outputs/rebuild_phase0_20261129_r1/baseline_dependencies.txt` | A | Phase0基线依赖清单留档。 |
| `outputs/rebuild_phase0_20261129_r1/environment.json` | A | Phase0运行环境留档。 |
| `outputs/rebuild_phase0_20261129_r1/phase0_baseline.txt` | A | Phase0基线核查日志留档。 |
| `outputs/rebuild_phase0_20261129_r1/protected_files_after.json` | A | Phase0结束保护文件SHA清单。 |
| `outputs/rebuild_phase0_20261129_r1/protected_files_before.json` | A | Phase0开始保护文件SHA清单。 |
| `outputs/rebuild_phase0_20261129_r1/run_manifest.json` | A | Phase0命令、状态及来源留档。 |
| `reference/line_energies_xraylib.csv` | A | 原任务能量表逐字节副本，缺失不补。 |
| `reference/line_energies_xraylib.provenance.json` | A | 副本SHA和来源声明。 |
| `src/build_dictionary.py` | A | 构建v2与物理来源记录。 |
| `src/forward_model.py` | A | P1守恒响应及JAX实现。 |
| `src/forward_model_phase2.py` | A | 原生源网格响应及可选有界support。 |
| `src/poisson_decomp.py` | A | E显式失败实验入口；固定阈值委派相同核心，输出不接受资格。 |
| `src/poisson_decomp_calibration_entry.py` | A | 生成校准结果的原入口精确字节副本，SHA1795a088…。 |
| `src/poisson_decomp_core.py` | A | 冻结guard数值核心。 |
| `src/poisson_decomp_phase1.py` | A | 在P2树中保留P1独立入口。 |
| `src/poisson_decomp_phase2_core.py` | A | 系列原子拟合、窗口计数和协方差汇总。 |
| `src/residual_diagnostics.py` | A | 缓存残差、候选能量及条件bump诊断。 |
| `src/synthetic-gen.py` | M | 增加扰动、null控制和计数真值；默认分支保留。 |
| `src/xrf-inks-reformat.py` | M | 增加扩展窗口；默认输出保留。 |
| `tests/test_calibration_binding.py` | A | 资格和来源哈希绑定。 |
| `tests/test_dictionary.py` | A | 字典来源、排除、可见性和非覆盖。 |
| `tests/test_empirical_entry.py` | A | 显式经验入口与失败置信状态。 |
| `tests/test_experimental_recording_metadata.py` | A | 实验profile记录及原记录器精确源码回退检查。 |
| `tests/test_experimental_thresholds_to_real.py` | A | 7项短接口检查：失败资格、冻结哈希链、篡改拒绝、连续数组不变和样本顺序；非科学验收。 |
| `tests/test_forward_model.py` | A | 守恒/矩与NumPy-JAX数值性质。 |
| `tests/test_generator.py` | A | 默认字节兼容、扰动真值与控制。 |
| `tests/test_inks_reformat.py` | A | 旧输出字节兼容与新窗口守恒。 |
| `tests/test_phase2_calibration_interface.py` | A | P2接口与配置来源。 |
| `tests/test_phase2_core.py` | A | P2系列聚合与窗口含义。 |
| `tests/test_phase2_failed_evaluation_entry.py` | A | 实验入口绑定、失败资格、连续输出及CLI恢复的接口检查。 |
| `tests/test_phase2_forward.py` | A | P2原生响应与数值一致性。 |
| `tests/test_phase2_publication_interface.py` | A | 严格发表绑定接口检查；本次失败实验未使用该发表流程。 |
| `tests/test_poisson_information_guard.py` | A | 不确定度数值保护。 |
| `tests/test_preservation_tools.py` | A | 两个版本同时恢复及损坏/遗漏防护。 |
| `tests/test_residual_diagnostics.py` | A | 残差极限、人工bump恢复和诊断边界。 |
| `tests/test_rethreshold_cached_real.py` | A | 4项阈值后处理接口与不变量短检查。 |
| `tests/test_solver_contract.py` | A | API、形状、单位和跨目录加载。 |
| `tests/test_solver_recovery.py` | A | 构造可识别问题的恢复。 |
| `tools/apply_cached_real_certificate.py` | A | 带资格门控的真实缓存重阈值。 |
| `tools/apply_experimental_thresholds_to_real.py` | A | 原冻结阈值的失败后研究判定；不改SE/连续拟合，严格保留failed_empirical及原NPZ。 |
| `tools/calibrate_detection.py` | A | 分离校准/独立验证及全缓存记录。 |
| `tools/evaluate_development.py` | A | 独立开发、丰度召回与miss-aware误差。 |
| `tools/evaluate_real.py` | A | 完整真实记录器；E仅增加实验profile元数据兼容，原版本另存。 |
| `tools/evaluate_real_calibration.py` | A | 生成原真实缓存的精确记录器源码副本，支持源码身份核查。 |
| `tools/prepare_phase2_failed_evaluation.py` | A | 在独立树准备失败实验入口、固定配置与证据副本，不重选阈值。 |
| `tools/preserve_checkpoint.py` | A | 增量归档、哈希和新目录恢复验证。 |
| `tools/publish_phase2_profile.py` | A | 仅在完整经验验证通过后发表profile；本次失败未执行。 |
| `tools/rescore_poisson_uncertainty.py` | A | 冻结guard规则、AST证明及精确缓存重评分。 |
| `tools/rethreshold_cached_real.py` | A | 严格要求通过经验profile的缓存重阈值工具；本次失败候选不可使用。 |
| `tools/run_recorded.py` | A | 命令、日志、退出及wait4资源记录。 |

原始JSON、源/配置哈希和运行manifest是本轮数字的权威依据；归档恢复成功、程序启动成功、测试通过及科学资格通过是四个独立结论。P2代码与结果完整保留，科学资格不通过。
