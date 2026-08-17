# V30 P0b 外部数据容量门结果

日期：2026-08-16  
状态：`V30_P0B_DATA_CAPACITY_PASS`  
授权：`GO_TO_MIXTURE_MATERIALIZATION_ONLY`

## 结论

本机 LibriSpeech train-clean-100 完整归档足以支持 P0b 的新 speaker-disjoint 跟踪/presence 实验。归档复哈希和元数据扫描确认 251 名说话人、28,539 条音频；排除 V25b Phase2 已实际使用的 32 名后，剩余 219 名，恰好冻结为 60 evaluation、60 dev、99 train。

这只是语言相对独立的音色跟踪、说话人归属、activity 和 open-set presence 证据。英文 LibriSpeech 不能替代中文 ASR CER 评估，也不能证明测试集 B 泛化。

## 冻结划分

| split | 说话人数 | 归档音频成员数 |
|---|---:|---:|
| evaluation | 60 | 6,881 |
| dev | 60 | 6,801 |
| train | 99 | 11,244 |
| 合计 | 219 | 24,926 |

`evaluation/dev/train` 三组说话人两两交集均为 0。分配顺序固定为 evaluation → dev → train，排序键固定为 `sha256(seed + ':' + speaker_id)`，防止后续因训练容量变化重选 evaluation。

## 历史排除与边界

- 排除 V25b Phase2 已使用的 32 名 train-clean-100 说话人；
- 对照 Phase0 LibriSpeech 40 名说话人清单；它们来自 dev-clean，与本归档无交集；
- 对照 V29 全局历史账本；旧账本没有 namespace-aware 的数字 LibriSpeech speaker key，因此本轮同时绑定 V25b holdout receipt 和 Phase0 manifest，而不是仅依赖旧账本；
- 容量阶段只读取 tar 元数据：未提取音频、未解码音频、未加载模型；
- Dataset A 音频访问 0 次，标签 join 0 次；
- 正式 V5 三个受保护文件哈希不变。

## 下一步硬边界

容量通过后已继续冻结 P0b 外部混音配方：train/dev/evaluation 各 3,600 条，六个条件各 600 条，总计 10,800 条；所有 role 校验通过。当前仍只记录归档成员路径，尚未提取、解码或混合音频。

下一阶段必须：

1. 按 split 分离 enrollment、target command、interferer、noise 和 RIR 文件；
2. 建立 namespace-aware 账本：`(dataset_id, speaker_id)`、`(dataset_id, relative_path)`、`audio_sha256`；
3. 分别物化 clean、顺序双人、部分重叠、强重叠、target-absent、wrong-enrollment 六格；
4. wrong-enrollment 必须真正替换 enrollment 或明确 intended/enrolled/command 三个说话人，不能与普通 target-absent 同构；
5. 在 mixture 本身上先训练 activity/attractor/no-target 头，不接 token/CTC ASR；
6. evaluation 只能在 dev 冻结唯一模型后解封一次。

中文 ASR token 头和中文 CER 仍需要新的中文 speaker-disjoint 数据或最终隐藏 B，不能从本次英文容量通过外推。

## 冻结证据

- `configs/v30_waketrack_p0b_capacity_protocol.json`
  - SHA256 `A00C006248DEAE42C8673E884F43DB9A90C2703C3E574845BBE257D27D61C2AB`
- `src/v30_waketrack_p0b_capacity.py`
  - SHA256 `C1D617FF5CD16FCC30538760BE8616B90D0B9D6ABA963D6E49EB84F22258CBA1`
- `outputs/v30_waketrack_p0b_capacity/V30_P0B_SPEAKER_SPLIT_MANIFEST.json`
  - SHA256 `BA50C22248E0F2B649486A99F02551EAD3EA41851B6B88797524314857B9703A`
- `outputs/v30_waketrack_p0b_capacity/V30_P0B_CAPACITY_PASS_RECEIPT.json`
  - SHA256 `CF875148E0DC58C3D6CFC855066045E8F211240EA0444365FBB9CA08103727FC`
- `outputs/v30_waketrack_p0b_recipes/V30_P0B_MIXTURE_RECIPES.jsonl`
  - SHA256 `7B0EFF83E3E88A3F6E7D73148FBD2BF3B11C995ADA84BFA2A4CF9B9180F0B713`
- `outputs/v30_waketrack_p0b_recipes/V30_P0B_RECIPE_FREEZE_RECEIPT.json`
  - SHA256 `50B2CBDC1912B269313F92D083C45A5DFFE82C9B32C88E1286439E8C79B6D440`

P0、容量和配方脚本共 10 个确定性单元测试通过。
