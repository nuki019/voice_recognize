# 离线模型 staging

提交目录已包含以下从本机缓存 staged 的目录；如需替换为另一份已审计缓存，Docker
构建脚本也支持通过 `MODEL_ROOT` 重新复制：

- `clearvoice_runtime`
- `campp`
- `eres2netv2`
- `sensevoice`
- `paraformer`
- `firered_code`
- `firered_model`

本仓库不从网络下载模型。`model_inventory.generated.json` 已记录当前 staged 文件的
大小和 SHA256；各模型的许可证、来源和版本说明随对应目录的 README/LICENSE 保留，
目标构建机仍应在实际 build 前复核。
