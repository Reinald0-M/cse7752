# CSE7752 重建资源索引

本索引记录已经保存的资源和各自的验证范围。以下链接对应已成功保存的文件，不依赖当前临时工作目录。状态以本索引建立时为准，后续通过验收的版本将在此补充。

## 当前状态

历史实验结果已保留，但历史阶段一 `330da19`、阶段二 `fcd8f61` 的原始源码尚未恢复。现在的代码是依据任务书、参考材料和原始数据重新实现的版本，不能称为找回了旧代码，也不能把旧表格当作新代码的实验结果。

目前保存了两个阶段一候选：未加统计保护的初次重建版，以及修正极小系数标准误数值问题的 guard 候选。这里的“初次重建版”仍然是新实现，不是历史源码。两者都尚未完成正式模型验收；阶段二尚未实施，也没有阶段二完成版链接。

原始基线和数据固定在 [Reinald0-M/cse7752 的基线提交](https://github.com/Reinald0-M/cse7752/tree/eb407052d00bbc8ca026a202933d7d8e7fbbb5d6)：

```text
eb407052d00bbc8ca026a202933d7d8e7fbbb5d6
```

新源码归档使用相对于该基线的增量 bundle，另附全部新增/改动文件、运行输出和校验清单。未改的上游源码和数据不重复打入增量归档，恢复时仍需取得上述固定基线。

## 优先保存和使用的资源

| 资源 | 已保存内容 | 验证范围 |
|---|---|---|
| [CSE7752_phase1_validation_partial_1984.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-f09940139604819191a11dbfd0702ba2_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 当前最新部分检查点，约 36 MiB；guard 源码 `2255ab8`、完整校准 1000 条、验证 5000 条输入及前 1984 条已完成拟合、真实数据 156 条、78 项测试记录和历史材料 | 已验证归档恢复；验证队列尚不完整，未据此评分或判断验收通过 |
| [最新部分检查点的恢复核查记录](https://chatgpt.com/library?file_id=libfile_fde3_f-ae0ef6beb938819185716c698651e3ed_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 对应上一个归档的完整 commit、成员校验和恢复范围 | 源码与文件恢复检查，不是科学验收报告 |
| [CSE7752_phase1_guard_frozen.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-7c47f7ca92a081918af44f032682f891_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 冻结 guard 候选源码、数学/数值诊断、已完成的校准与真实数据记录，以及在读取验证分数前冻结的新阈值和等价性证明 | 候选源码已保存并恢复验证；阈值仍需独立验证，不是已安装的合格证书 |
| [guard 归档的恢复核查记录](https://chatgpt.com/library?file_id=libfile_fde3_f-6a55d0e196b48191b77e51325853ec25_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | guard 归档的 SHA256、225 个成员、40 个新增/改动文件和受保护文件核查 | 从本地已核验基线恢复；不代表重新联网克隆或模型验收 |
| [CSE7752_CPU_wheelhouse_cp312_linux_x86_64.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-927fb9a1a87481918224a9c42654ad1f_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 重建所需 34 个锁定依赖的 wheels、版本清单、安装说明和离线验证记录；约 202 MiB | 干净 venv 的离线安装、版本核对、CPU JAX float64 JIT/梯度、pip check 和 B0 CLI 启动通过 |

最新部分检查点 SHA256：

```text
43082fde432cdf43dfcaf58ac72154ba59567abfe524944003b19f8d80adae2f
```

CPU 依赖归档 SHA256：

```text
2d806998987c5b08bb97e6fb81caf4ae404528857c8fe37e0e0a592347866dfa
```

CPU 包针对 **Linux x86_64 / CPython 3.12**，部分二进制依赖要求 glibc 2.28 或更新版本。它不是 macOS wheel 集，也不包含 Python 解释器和操作系统。Mac 可以保存和阅读源码；实际运行需匹配平台的依赖并另行验证。原 `requirements.yaml` 中可选的 notebook、seaborn、Plotly、ffmpeg 不在该最小运行锁内，原环境声明仍完整保留。

## 保留的旧候选和历史结果

| 资源 | 用途与限制 |
|---|---|
| [CSE7752_phase1_frozen_source.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-14ecc390ee3c8191b6197b8093e71a29_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | `4da1ec9` 初次冻结重建源码，可恢复；其极小系数标准误问题尚未加 guard，不能使用由异常分数产生的巨大阈值证书 |
| [初次冻结源码的恢复记录](https://chatgpt.com/library?file_id=libfile_fde3_f-e523ed9102ac819185a05f191ee7daf3_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 对应 133 个成员、34 个新增/改动文件的恢复核查 |
| [CSE7752_phase1_partial_uncorrected.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-bc4486841560819184236586d79779ce_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 保留校准 1000 条与真实数据的未修正输出，供追溯；明确不是合格统计推断版本 |
| [未修正候选的状态说明](https://chatgpt.com/library?file_id=libfile_fde3_f-214b3d6e74a48191af6a7c126dde7a8c_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 标记数值问题、尚未验证的状态及该归档的适用范围 |
| [初始源码检查点 WIP01](https://chatgpt.com/library?file_id=libfile_fde3_f-cf0779598fac81918b5ea7c6bb5f810c_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 更早的 `be63edd` 重建起点，保留实现过程，不作为默认运行版本 |
| [CSE7752_rebuild_checkpoint0.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-7c47e092705c81919cd9460d6b0ef6d6_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 计划、任务包、保护文件哈希、环境记录和新 B0 结果；此检查点尚无求解器 |
| [CSE7752_光谱分解报告.pdf](https://chatgpt.com/library?file_id=libfile_fde3_f-58fe14f06fc48191984714c03e4e85d1_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 历史实验数值汇总，已说明原始源码/日志当时未恢复；不是本轮新实验报告 |
| [CSE7752_光谱分解报告.docx](https://chatgpt.com/library?file_id=libfile_fde3_f-99b8f28c5ba081919a2218c9e122cce0_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal) | 上述历史报告的可编辑版本 |

重建仓库中的 `history/` 另保留历史报告与明确标记的指标记录。新的实验使用各自独立的 `outputs/rebuild_*` 目录，失败版本和中间结果也保留，不覆盖历史材料。

## 恢复两个候选版本

对每个候选使用独立的新目录。先下载并解压所需归档，依据根目录的 `MANIFEST.json` 核验每个成员，再按归档自带的 `RESTORE.md` 操作。增量 bundle 文件名为 `reconstruction.bundle`。

先建立原始基线：

```bash
git clone https://github.com/Reinald0-M/cse7752.git cse7752-candidate
cd cse7752-candidate
git cat-file -e eb407052d00bbc8ca026a202933d7d8e7fbbb5d6^{commit}
git bundle verify /absolute/path/to/extracted/reconstruction.bundle
git fetch /absolute/path/to/extracted/reconstruction.bundle HEAD:refs/remotes/checkpoint/HEAD '+refs/heads/*:refs/remotes/checkpoint/*' '+refs/tags/*:refs/tags/*'
```

然后在该新目录切换到对应归档记录的准确版本：

| 候选 | 准确 commit | 说明 |
|---|---|---|
| 初次冻结重建版 | `4da1ec9376c5be61f9fc949d2756f0fac03aa063` | 未加标准误 guard，保留用于对照 |
| guard 冻结候选 | `2255ab8b6b621b7b974cbe426ab7cebe0e2e89a6` | 添加统计数值保护及其测试/重评分工具，独立验证仍待完成 |

```bash
git switch --detach <对应的完整commit>
git rev-parse HEAD
```

不要在已有研究工作目录直接 reset。将归档的 `runs/` 按其原相对目录恢复到新仓库，只写不存在的新 run；`attachments/` 保存任务包、校准冻结规范和其他附件。受保护的 B0/原数据核验以 `protected_checks.json` 为准；验收脚本 SHA256 必须为：

```text
0c799eef99eb297c804b0d94dd56a1468a4637eb93a7b9a2c74f15119b5e62b3
```

依据 `environment/README.md` 和锁文件恢复 CPU 环境，再进行导入和 `python src/poisson_decomp.py --help` 检查。若原始基线暂不可获取，归档仍能保留新增源码和结果，但不能因此宣称完整项目已恢复。

guard 候选对旧缓存的利用有明确边界：物理均值、系数、连续拟合与 BIC 不变的等价性已通过源码和样本检查；标准误、检测分数及检出判定需要按冻结规则重新处理。缓存重评分不能写成“对新源码重新运行了所有连续拟合”，也不能跳过独立验证。

## 四种状态分别记录

| 状态 | 含义 | 当前可作出的结论 |
|---|---|---|
| `code_saved` | 源码和必要配置已持久保存，且能按指定 commit 和哈希从归档恢复 | 已完成上述候选的源码保全和恢复检查 |
| `runtime_started` | 匹配环境下能导入、启动 CLI 或执行数值检查 | CPU 环境、B0/重建求解器启动及数值测试已有记录；不等于模型通过验收 |
| `experiment_reproduced` | 指定源码、输入、配置和种子重新运行后产生完整新输出 | B0 已实际复跑；新版开发、校准和真实数据各有独立记录；guard 独立验证尚待完成，历史阶段一/二不能称已复现 |
| `acceptance_passed` | 冻结源码与阈值后，原样正式 harness 满足预定要求并保存结果 | 尚未运行正式新模型验收，因此当前没有“已通过”结论 |

78 项数值与接口测试通过，不能代替正式模型验收。baseline-only 退出 0 也不代表新模型的 S0/S1/Ga 门槛已通过。Ga 检出只验证内部标准检查，真实光谱的未知组成或 ppm 仍未获得认证真值验证。

## 后续补充位置

- Phase 1 已验收版本：待独立验证、原样正式验收与新归档保存完成后补充。
- Phase 2 源码和结果：Phase 1 通过后再实施；届时保留独立版本与归档，即使结果未改善也不删除。
- 两阶段最终比较报告：新实验完成后补充，清楚区分历史结果、新实验结果和未解决问题。

本索引不为这些尚未完成的项目提供占位下载链接，也没有进行未经明确授权的 GitHub 推送。
