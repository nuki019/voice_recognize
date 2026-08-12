# V27c USEF-TSE 来源门禁

## 结论

USEF-TSE 是本轮检索到的第一个真正使用 enrollment 条件化目标说话人提取的公开实现。它的论文和官方 README 都符合机制方向，但不能进入比赛提交候选：官方仓库明确声明 `CC BY-NC 4.0`，且当前没有固定到本地的权重、权重 SHA256 和离线加载 receipt。

因此本候选登记为：

```text
NO_GO_SOURCE_LICENSE_KEEP_V5
```

这不是性能 No-Go，也没有运行模型；它是来源/许可/可复现部署门禁失败。没有访问 Dataset A，也没有修改 `src/infer.py`、`run_final.ps1` 或正式提交 JSON。

## 固定来源

- 官方仓库：<https://github.com/ZBang/USEF-TSE>
- 固定 commit：`bdaeb3609735b3a9dbedd1b0625343826f2cb5fe`
- 论文：<https://arxiv.org/abs/2409.02615>
- 官方 checkpoint 入口：<https://huggingface.co/ZBang/USEF-TSE>
- README：<https://raw.githubusercontent.com/ZBang/USEF-TSE/bdaeb3609735b3a9dbedd1b0625343826f2cb5fe/README.md>
- LICENSE：<https://raw.githubusercontent.com/ZBang/USEF-TSE/bdaeb3609735b3a9dbedd1b0625343826f2cb5fe/LICENSE>

README 明确描述 USEF-TSE 为 enrollment-conditioned cross-attention target speaker extraction，并指向官方 checkpoint；同一 README 和 LICENSE 明确写出 CC BY-NC 4.0。该许可不足以支持本比赛提交包的模型权重再分发和用途合规声明。

## 后续路线

保留 USEF-TSE 的 cross-attention 思路作为结构参考，不下载其权重、不接入默认链路。下一条具有新信息增益的路线是：只使用已核验许可的外部 AISHELL-3、MUSAN 和 RIR，训练一个自有的小型 enrollment-conditioned PSE，并在 speaker-disjoint 外部 test 上验证：

1. target-only 保真；
2. target-absent 空输出率；
3. correct/wrong enrollment 因果差异；
4. 0 dB 及低 SIR 混音的 ASR 改善；
5. 确定性、显存和 batch=1 资源。

通过以上外部门禁前，V5 仍是唯一可提交路径。
