# CSE7752 重建资源索引（最终状态）

阶段一作为稳定起点保留；阶段二实现、完整失败结果及恢复资料另存。旧报告和新结果严格区分。历史源码 `330da19` / `fcd8f61` 未找回，以下新源码均为重新实现。

## 主要资源

| 资源 | 内容和资格 |
|---|---|
| [CSE7752_phase1_accepted_source_results.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-5e7dca7075a48191bbdbbc0e3d374ff3_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 已通过原样正式 harness 的阶段一源码、结果、完整校准/验证、历史材料与清单；HEAD `01439c50c1dedec22b53739c5484a6e2e5a5fa98`。95%置信标准仍失败，默认仅为经验验证资格。 |
| `CSE7752_phase2_evaluated_source_results.zip`（与本索引一同提供） | 阶段二最终实验版本、完整 3,000 条校准/验证、156 条真实拟合、正式失败结果、测试与审查、任务包和报告。最终 commit 见归档 `MANIFEST.json`；恢复标签 `rebuild-phase2-evaluated-not-accepted`。 |
| [CSE7752_phase2_failed_validation_source_results.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-0f97d57d1094819183c5966e514219d7_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 正式比较前的阶段二失败候选；默认推断保持关闭，完整保留空元素验证失败记录。HEAD `5b199a75fdb9281e138c9cacdd8796dbb360e5f8`。 |
| [CSE7752_CPU_wheelhouse_cp312_linux_x86_64.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-927fb9a1a87481918224a9c42654ad1f_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 34 个锁定依赖及干净 venv 离线安装验证；Linux x86_64 / CPython 3.12，约 202 MiB。不是 Mac 依赖包，不含 Python 或操作系统。 |
| [CSE7752_光谱分解报告.pdf（历史）](https://chatgpt.com/library?file_id=libfile_fde3_f-58fe14f06fc48191984714c03e4e85d1_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 原历史结果，不作为重建源码的实验结果；归档 `history/` 中另有原 DOCX 和指标记录。 |

已完成的恢复核查：

- [阶段一恢复记录](https://chatgpt.com/library?file_id=libfile_fde3_f-6e922d339af481919bd3d16bbfc79861_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal)。
- [阶段二失败候选恢复记录](https://chatgpt.com/library?file_id=libfile_fde3_f-de803ccbbc148191bf29853521206100_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal)。
- 最终实验版本的恢复记录随最终归档单独提供；核查归档完整性和启动，不等于科学验收通过。

## 校验值

| 文件 | SHA256 |
|---|---|
| 阶段一最终归档 | `28675090915dd1c69ddf75fe381408108d72499c798063bd54251adaa63748c0` |
| 阶段二空元素验证失败归档 | `034303857c11c7885c269aa651be5f8122e7dcce0fda851cb4767e2b74c27660` |
| CPU 依赖包 | `2d806998987c5b08bb97e6fb81caf4ae404528857c8fe37e0e0a592347866dfa` |
| 原样验收脚本 | `0c799eef99eb297c804b0d94dd56a1468a4637eb93a7b9a2c74f15119b5e62b3` |

最终实验版本自身的归档哈希与下载地址放在归档外的交付索引，避免自引用。所有源码版本均可从增量 bundle 和清单定位，早期未通过候选与中间结果也已经另行保留。

## 恢复边界与后续起点

原始基线：[Reinald0-M/cse7752 @ eb407052d00bbc8ca026a202933d7d8e7fbbb5d6](https://github.com/Reinald0-M/cse7752/tree/eb407052d00bbc8ca026a202933d7d8e7fbbb5d6)。增量归档不重复打包未改动的上游数据和源码；恢复时必须取得该基线。归档内有 `RESTORE.md`、`MANIFEST.json` 和受保护文件清单。每个阶段都应恢复到新目录，运行结果写入新路径。

后续改进从 `rebuild-phase1-accepted` 开始。阶段二的 Zn 经验 FPR 超标和 S1 F1 未达标均保留，不能改写为通过；可用于分析字典、噪声模型、弱元素召回及真实数据失配。真实数据尚无被认证的组成/浓度标签，不据其拟合偏差推断 ppm 准确性。B0、104 个原数据文件和 referee 保持不变，未进行远程推送。
