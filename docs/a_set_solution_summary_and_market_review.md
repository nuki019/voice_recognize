# XH-202615 A 集方案总结与市面方法复盘

本文按当前用户要求，以“先把 A 集做到足够好，再交给对方用 B 集验证”为当前交付口径。这里不把 B 集结果作为主结论，也不声称已经在官方 B 集验证通过；FAQ 中关于 B 集、脚本核查和效率的内容只作为提交边界和后续复核要求。

## 0. 当前口径：忽略 B 集，先把 A 集做强

当前没有官方真实 B 集，本项目现阶段也不把任何“B-like”判断作为主排序依据。当前目标是：**在 A 集上把 CER/RR 加权结果做到足够强、证据链足够清楚、脚本输出足够规范，然后交给对方用同格式 B 集统一验证。**

这意味着本文的所有方案排序都按 A 集可复现实验来解释：

- A 集是当前开发、调参和临时排行榜的唯一真实反馈源。
- B 集只作为 FAQ 中定义的最终外部复核集，不参与本文方案优先级排序。
- 唤醒音频只作为目标说话人参考 enrollment，不需要提交识别文本；统计的是待识别音频结果。
- 提交 JSON 只保留题目要求字段，不额外写入 `RR`、内存、耗时、`label`、`cer`、`ref_chars` 等本地分析字段。
- 正样本误拒会按删除错误伤 CER；负样本误接受会伤 RR，所以 A 集优化必须同时看 CER 和 RR。

一页结论如下：

| 市面方案方向 | 本项目是否使用 | A 集/当前结果 | 为什么没有成为单独最优 |
| --- | --- | --- | --- |
| 通用 ASR + VAD | 已使用，主干为 SenseVoiceSmall + FSMN-VAD | 正样本 CER `0.372056`，是当前识别上界参考 | 只会“听写”，没有负样本拒识能力 |
| Paraformer / 其他 ASR | 已对比 | Paraformer 正样本 CER `0.400126`，弱于 SenseVoice | 声学识别不如 SenseVoice，且仍缺少拒识 |
| CAM++ 说话人验证 | 已使用 | 静态 `t=0.28`：CER `0.460576`，RR `0.896624` | 单阈值误拒正样本太多，`369/1364` 正样本被拒 |
| 词典/热词/领域语法 | 已使用后处理语法，未把完整 dev 标签词典作为接受信号 | V4.2：CER `0.389403`，RR `0.898734` | 能修正文本，但不能修复声学层面听错；完整标签词典有过拟合风险 |
| 动态拒识/校准模型 | 已使用 | V2 `0.402019/0.898734`，V4 `0.390980/0.898734` | 能救 CER，但 RR 提升有限 |
| V5 post-ASR block | 已使用，当前 A 集综合默认 | CER `0.396131`，RR `0.930380`，近似 A 分 `0.613700` | RR 明显提升，但会多误拒一部分正样本 |
| 低分救援 | 已验证，不作为默认 | CER 可到 `0.330425`，但 RR 掉到 `0.683544` | 多放行会让负样本误接受暴涨 |
| segment gate / soft gate | 已实现/验证 | soft gate 收益弱且增加耗时 | 短窗 speaker embedding 不稳，改音频可能伤 ASR |
| TSE / SepFormer / VoiceFilter | 做过预研，不进默认 | 无当前 A 集全量收益证据 | 需要稳定 enrollment-conditioned 模型，耗时和部署不确定 |
| RNNoise / Wiener 降噪 | 调研过，未进默认 | 无当前 A 集全量收益证据 | 降噪可能损伤短命令音素，不能保证 CER/RR 同升 |
| N-best / token confidence 重打分 | 预留接口，未形成在线方案 | 未进入默认链路 | 当前 SenseVoice 输出链路缺少稳定候选和置信字段 |
| ONNX / TensorRT / FP16 加速 | 做了 runtime audit，未替换默认 | V5 Full A：pos `406.455s`，neg `140.521s`，显存约 `1GB` | 加速不直接提升 CER/RR，且可能改变阈值附近决策 |

## 1. FAQ 对当前工作的约束

根据题目 FAQ，需要明确以下边界：

- 临时排行榜主要按提交推理结果的 CER 和 RR 加权；A 集主要用于开发、调参和了解水平。
- 最终入围仍会看 B 集成绩、提交脚本核查、CER 40%、RR 40%、效率 20%，但本文当前只总结 A 集开发效果。
- 正样本只计算 CER；正样本被错误拒识会按删除错误计入 CER。
- 负样本只计算 RR；负样本输出任何内容都属于误接受。
- RR、内存、耗时不需要写入提交 JSON；评测方会根据推理结果和脚本统一统计。
- 测试集 B 格式与 A 一致；唤醒音频不需要提交识别结果，统计的是待识别音频结果。

因此，A 集优化不能只追正样本 CER，也不能只追负样本 RR。正样本拒识会直接伤 CER，负样本放行会直接伤 RR。

## 2. 当前 A 集结论

当前 A 集上最重要的现象是：**纯 ASR 的正样本 CER 较低，但缺少负样本拒识；加入说话人拒识后 RR 上升，但正样本误拒会抬高 CER。**

| 方案 | A 正样本 CER | A 负样本 RR | 近似 A 质量分 `0.4*(1-CER)+0.4*RR` | 当前判断 |
| --- | ---: | ---: | ---: | --- |
| SenseVoice + VAD，无遮挡拒识 | `0.372056` | 未形成有效 RR 主结果 | - | 正样本识别基础最好，但不能解决负样本误接受 |
| SenseVoice + VAD + CAM++ `t=0.28` + 词典 | `0.460576` | `0.896624` | `0.574419` | 静态阈值误拒太多，CER 明显变差 |
| V2 dynamic | `0.402019` | `0.898734` | `0.598686` | 比静态阈值稳定，但仍未解决 CER/RR 冲突 |
| V4 calibrated model | `0.390980` | `0.898734` | `0.603102` | 用校准二阶拒识改善 CER，不增加负样本误接受 |
| V4.2 calibrated + grammar | `0.389403` | `0.898734` | `0.603732` | 当前 A 集 CER 最好的“带拒识”在线候选 |
| V5 post-block | `0.396131` | `0.930380` | `0.613700` | A 集加权更优，主要靠 RR 提升；CER 比 V4.2 略差 |
| V9 slot conservative block，离线 replay | `0.401493` | `0.936709` | `0.614086` | A 加权略高，但 CER 退化、RR 提升不显著，暂不替换默认 |

如果只看 A 集临时加权，V5 与 V9 接近；V9 的离线分数略高，但它多拦截了正样本，且 RR 提升在 Full A 上不显著。因此当前 A 集综合默认仍是 `v5_post_block`；若只为 A 榜尝试，需要单独做在线入口和严格回归，不能直接把离线 replay 当作可提交方案。

## 3. 市面方案与本项目使用情况

### 3.1 通用 ASR：Paraformer / SenseVoice / FunASR

市面思路：

- 使用通用 ASR 模型直接识别待识别音频。
- 配合 VAD 去掉静音和明显非语音段。
- 代表工具链包括 FunASR、SenseVoice、Paraformer 等。

本项目使用情况：

- 已实际使用 FunASR 推理链路。
- 对比过 Paraformer、SenseVoice、VAD、ITN 等组合。
- 当前主 ASR 采用 `iic/SenseVoiceSmall`，配合 `fsmn-vad`。

结果：

- Paraformer + CAM++ scores、无拒识：A 正样本 CER `0.400126`。
- SenseVoice + VAD、无拒识：A 正样本 CER `0.372056`。
- SenseVoice 明显优于 Paraformer，成为后续主干。

效果不够好的原因：

- ASR-only 只解决“听写”，不解决“该不该输出”。
- 负样本如果进入 ASR，模型倾向输出可读文本，会造成 RR 下降。
- A 集任务不是普通 ASR，而是“目标说话人 + 命令 + 拒识”的组合问题。

### 3.2 词典、热词和领域语法

市面思路：

- 解码阶段做热词偏置或 contextual biasing。
- 后处理阶段做命令词典、拼音近音、设备/动作槽位纠错。
- 对固定指令集，硬约束词典能显著降低错字，但也容易过拟合。

本项目使用情况：

- 做过 dev command lexicon 的 after-decision 纠错。
- 做过领域实体和动作规则归一。
- 做过 V9 slot-level confidence 离线 replay。
- 没有把完整 dev 标签词典作为最终接受信号。

结果：

- SenseVoice + VAD + dev command lexicon、无拒识的离线估计 CER `0.316548`。
- V4.2 after-decision grammar：A CER `0.389403`，RR `0.898734`。
- V9 slot conservative block：A CER 从 V5 的 `0.396131` 退到 `0.401493`，RR 从 `0.930380` 升到 `0.936709`，但 RR 提升不显著。

效果不够好的原因：

- 完整 dev 标签词典会把 A 集标签记忆进后处理，A 上好看但不适合作为可复核方案。
- after-decision grammar 只能修正已经接受的文本，不能从声学层面恢复被噪声覆盖的命令。
- slot block 更像“拦截乱码”，对负样本有效，但会误伤合法长命令和开放式表达，正样本 CER 会变差。

### 3.3 说话人验证与静态拒识：CAM++

市面思路：

- 用唤醒音频作为 enrollment，待识别音频作为 test audio。
- 用 speaker embedding 相似度判断是否同一说话人。
- CAM++ 属于 speaker verification / diarization 方向，适合做说话人相似度打分。

本项目使用情况：

- 已实际接入 FunASR CAM++。
- 先做静态阈值，再做灰区、动态阈值和校准模型。

结果：

- 静态 CAM++ `t=0.28`：A 正样本 CER `0.460576`，负样本 RR `0.896624`。
- `t=0.28` 下正样本误拒 `369/1364`，负样本误接受 `49/474`。

效果不够好的原因：

- 单一 speaker score 无法同时覆盖短命令、低 SNR、重叠人声和远场收音。
- 正样本一旦被拒识，就按删除错误计入 CER，损失很大。
- 负样本如果阈值放宽，又容易被误接受。
- 整段音频 embedding 会被干扰人声、静音、噪声和混响污染，不能精确定位目标说话人片段。

### 3.4 动态拒识与校准模型：V2 / V4 / V5

市面思路：

- 不只看 speaker score，而是融合文本质量、音频时长、VAD/语音比例、领域匹配度等特征。
- 用校准模型或规则做二阶拒识，平衡正样本 CER 与负样本 RR。

本项目使用情况：

- V2：动态阈值、灰区策略、低分救援约束。
- V4：L2 logistic 校准模型。
- V4.2：校准模型 + after-decision grammar。
- V5：post-ASR block，规则锁定为 `text_len>=11 AND segment_mean_score<=0.28`。

结果：

- V2：A CER `0.402019`，RR `0.898734`。
- V4：A CER `0.390980`，RR `0.898734`。
- V4.2：A CER `0.389403`，RR `0.898734`。
- V5：A CER `0.396131`，RR `0.930380`。

效果不够好的原因：

- V4/V4.2 主要救回正样本，RR 没提升。
- V5 主要拦截长文本幻觉和干扰人误接受，RR 提升明显，但会误拒部分正样本。
- 这些方法仍是后置决策，不是真正的目标说话人增强；它们是在 ASR 出错后做“保留/清空”的选择。

### 3.5 低分救援、灰区救援和低门槛放行

市面思路：

- 对低 speaker score 但文本像命令的样本进行救援。
- 目标是降低正样本误拒，从而降低 CER。

本项目使用情况：

- 做过较宽松 low-score rescue。
- 做过灰区策略和动态低分救援门限。

结果：

- 宽松 low-score rescue 正样本 CER 可到 `0.330425`。
- 但负样本 RR 降到 `0.683544`。

效果不够好的原因：

- 这类方法本质是“多放行”，正样本 CER 会变好，但负样本误接受暴涨。
- FAQ 明确负样本只看 RR，负样本输出内容就是误接受，因此不能只追 CER。
- 如果没有强二次拒识兜底，低分救援不适合作为 A 集综合提交方案。

### 3.6 分段门控、segment evidence、软门控

市面思路：

- 不用整段音频做一次 speaker 判断，而是按 VAD 或滑窗切片，计算每段目标说话人证据。
- 对疑似非目标段做抑制或过滤，再交给 ASR。

本项目使用情况：

- 实现过 segment evidence。
- 实现过 segment gate / soft segment gate probe。
- V5 使用 segment evidence 作为 post-block 的关键特征。

结果：

- V3.1 evidence 保持 A CER/RR 约 `0.402019/0.898734`，没有明显超过 V4/V5。
- soft gate 在压力集 probe 中收益很弱，并增加耗时。
- V5 不是直接用 segment gate 改音频，而是使用 `segment_mean_score` 做后置拦截。

效果不够好的原因：

- 短窗 speaker embedding 不稳定，窗口过短会让相似度失真。
- 软门控会改变音频频谱，可能同时压低目标人声，导致 ASR 更差。
- 对 A 集而言，直接改音频的收益没有后置二次拒识稳定。

### 3.7 目标说话人提取 TSE / VoiceFilter / SpeakerBeam / SepFormer

市面思路：

- VoiceFilter、SpeakerBeam、TSE 方向用 enrollment 指定目标说话人，从混合语音中提取目标声音。
- SepFormer、Conv-TasNet 等 separation 模型可以分离混合语音。

本项目使用情况：

- 做过 V8 TSE / separation 预研审计。
- 没有接入最终默认，也没有声称 TSE 已提升 A 集。

结果：

- 当前工程环境没有可直接使用的 enrollment-conditioned TSE 后端和固定本地权重。
- 通用 separation 模型存在输出排列问题：它能分离多个源，但不天然知道哪一路是唤醒音频对应的目标说话人。
- 因此 V8 只保留为预研，不进入 A 集提交主线。

效果不够好的原因：

- 真正 TSE 需要稳定的目标说话人 enrollment 条件模型。
- 引入大模型会增加推理时间和部署不确定性。
- 没有 A 集全量证据时，临场接入 TSE 风险高于收益。

### 3.8 前端降噪：RNNoise / Wiener / 传统增强

市面思路：

- RNNoise 使用轻量神经网络做实时噪声抑制。
- Wiener、MMSE 等传统方法可压制平稳噪声。

本项目使用情况：

- 作为方案调研纳入过讨论。
- 没有作为当前默认链路接入。

结果：

- 当前没有 A 集全量证据证明前端降噪能改善 CER/RR。

效果不够好的原因：

- 本题主要难点不只是平稳噪声，而是目标说话人、干扰说话人、重叠语音和拒识决策。
- 降噪可能改善白噪声场景，但也可能损伤短命令音素，导致 ASR 插入/删除错误。
- 没有统一重跑 A 集 CER/RR/耗时前，不适合接入默认链路。

### 3.9 N-best、token confidence、ASR 重打分

市面思路：

- ASR 输出多个候选，再用命令语法、热词、speaker evidence 选最可信候选。
- 使用 token confidence 判断文本是否可靠。

本项目使用情况：

- 预留了 V9 `src/asr_rescore.py` 接口。
- 当前 SenseVoice 输出链路没有稳定可用的 N-best/token confidence 字段，因此没有形成在线方案。

结果：

- 未进入默认提交链路。

效果不够好的原因：

- 没有稳定候选和置信度，重打分就只能退化成后处理规则。
- 后处理规则无法恢复 ASR 没听到或听错的声学信息。

### 3.10 效率优化：ONNX / TensorRT / FP16 / 跳过 segment evidence

市面思路：

- 模型导出、半精度推理、批调度、跳过低风险样本的重计算。

本项目使用情况：

- 做了 V10 runtime audit。
- 没有做 ONNX/TensorRT/FP16 替换。

结果：

- Full A V5 positive：`406.455s`，RTF `0.1162`，CUDA peak `1000.207 MB`。
- Full A V5 negative：`140.521s`，RTF `0.0769`，CUDA peak `997.050 MB`。

效果不够好的原因：

- 效率优化本身不提升 CER/RR。
- FP16/ONNX/TensorRT 可能改变阈值附近数值，必须重新跑 A 集全量。
- 跳过 segment evidence 会影响 V5 post-block 依赖的 `segment_mean_score`，不能直接上线。

## 4. 为什么很多方案在 A 集上效果不好

核心原因不是单点模型太弱，而是目标函数冲突：

1. **正样本拒识直接伤 CER**  
   speaker 阈值越严格，RR 越高，但正样本误拒也越多。

2. **负样本放行直接伤 RR**  
   low-score rescue、宽松语法匹配、词典纠错都会让更多负样本输出内容。

3. **A 集标签词典容易制造假提升**  
   用完整 dev 标签做最近邻纠错，A 上 CER 会很好，但它不是稳健识别能力。

4. **后处理不能替代声学增强**  
   grammar、slot、post-block 都是在 ASR 后做选择，不能真正从重叠语音中提取目标说话人。

5. **整段 speaker score 信息太粗**  
   短命令、低 SNR、混响、干扰说话人会让 CAM++ 分数与真实目标人关系不稳定。

6. **增强模型缺少可复核证据**  
   RNNoise、SepFormer、TSE 等方向有市场成熟度，但没有在当前 A 集全链路证明 CER/RR 同时改善。

## 5. 当前最可靠的 A 集交付判断

如果以 A 集临时加权为当前目标，现阶段可以这样定位：

- **CER 优先候选**：V4.2，A CER `0.389403`，RR `0.898734`。
- **CER/RR 综合候选**：V5 post-block，A CER `0.396131`，RR `0.930380`，近似质量分 `0.613700`。
- **激进 A 榜候选**：V9 offline replay，A CER `0.401493`，RR `0.936709`，近似质量分 `0.614086`，但不是在线默认，且统计显著性不足。
- **不建议默认**：低分救援、完整 dev 标签词典、TSE/soft gate、ONNX/TensorRT/FP16。

当前建议保持：

```text
默认交付：v5_post_block
CER 回退/对照：v42_balanced
安全回退：v2_safe
```

如果下一阶段只围绕 A 集继续优化，最值得做的不是再接一个大模型，而是对 V5 的 A 集错误做更细的“正样本误拒 vs 负样本误接受”切片，寻找能救回正样本且不增加负样本误接受的特征。任何候选都必须在 A 集上同时报告 CER、RR、耗时和显存。

## 6. 参考资料

- [FunASR GitHub](https://github.com/modelscope/FunASR)：开源语音识别工具链，包含 ASR、VAD、说话人相关能力。
- [SenseVoice GitHub](https://github.com/FunAudioLLM/SenseVoice)：多语音理解模型，本项目当前主 ASR 来源。
- [CAM++ Hugging Face](https://huggingface.co/funasr/campplus)：speaker verification / diarization embedding 模型。
- [SpeechBrain separation docs](https://speechbrain.readthedocs.io/en/latest/API/speechbrain.inference.separation.html)：SepFormer 等 speech separation 推理接口。
- [VoiceFilter Google Research](https://google.github.io/speaker-id/publications/VoiceFilter/)：speaker-conditioned target voice separation。
- [Target Speaker Extraction paper](https://arxiv.org/html/2502.16611v1)：enrollment-conditioned TSE 的近期研究。
- [RNNoise GitHub](https://github.com/xiph/rnnoise)：轻量实时噪声抑制库。
