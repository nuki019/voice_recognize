# XH-202615 四个外部归档迁移交接记录

## 1. 迁移范围

- 迁移日期：2026-08-09
- 原下载目录：`C:\Users\wfy\Downloads`
- 数据集根目录：`D:\XH-202615_V25b_datasets`
- 归档目录：`D:\XH-202615_V25b_datasets\archives`
- 本次只迁移四个已下载归档，未迁移其他 Downloads 文件
- 未修改模型、默认配置、推理算法或提交产物

## 2. 四个归档

| 文件 | 字节数 | SHA256 |
| --- | ---: | --- |
| `data_aishell3.tgz` | 19057141777 | `BE2507D431AD59419EC871E60674CAEDB2B585F84FFA01FE359784686DB0E0CC` |
| `dev-clean.tar.gz` | 337926286 | `76F87D090650617FCA0CAC8F88B9416E0EBF80350ACB97B343A85FA903728AB3` |
| `musan.tar.gz` | 11086114085 | `86D1061C7E15B5C9E906777685C519701DF51BFDE3001E1070DCC9FFAC955EE1` |
| `rirs_noises.zip` | 1311166223 | `3B50CFDE915B3984738169B4BEB341E9F6B8062AE4C2076146C5DB71C2C05DC7` |

四个归档总大小为 `31792348371` 字节。官方 HostUrl 保留在 Windows `Zone.Identifier` 中。许可证正文和署名记录位于：

`D:\XH-202615_V25b_external_data\licenses`

## 3. 项目接入与隔离

项目路径：`C:\Users\wfy\Desktop\voice_recognize\work\v25b_phase0_external_data`

该路径是指向 `D:\XH-202615_V25b_external_data` 的目录联接。四个大归档不复制到项目目录，不混入 Dataset A、探索包或提交产物。

归档 receipt：`work/v25b_phase0_external_data/download_receipts.json`。原始网络传输日志未保留；receipt 明确记录这一点，并保存官方 HostUrl、观察时间、核验时间、字节数和 SHA256。历史下载前容量检查见 `network_blocker_receipt.json`，当前完整归档状态以 `download_receipts.json` 为准。

## 4. Phase 0 状态

四个归档已经完成导入、哈希核验和 speaker/file split materialize。最终审计结果为 `audit_ok=true`、`training_ready=true`、`decision=GO_TO_EXTERNAL_TRAINING`。这只表示外部材料齐备，不表示已经启动训练。

本轮没有训练 pVAD，没有生成伪标签，没有读取 Dataset A 标签值，也没有接入提交推理链路。

项目 manifest：

- `configs/v25b_phase0_external_data_manifest.json`
- `configs/v25b_phase0_speaker_split_manifest.json`
- `outputs/v25b_phase0_audit.json`

复核命令：

```powershell
$root = 'D:\XH-202615_V25b_datasets\archives'
Get-FileHash "$root\data_aishell3.tgz" -Algorithm SHA256
Get-FileHash "$root\dev-clean.tar.gz" -Algorithm SHA256
Get-FileHash "$root\musan.tar.gz" -Algorithm SHA256
Get-FileHash "$root\rirs_noises.zip" -Algorithm SHA256

Set-Location 'C:\Users\wfy\Desktop\voice_recognize'
conda run -n voice-recognize python -m src.v25b_phase0_audit --require-training-ready
```
