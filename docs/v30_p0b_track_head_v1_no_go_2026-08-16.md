# V30 P0b Track Head V1 正式 No-Go

日期：2026-08-16  
结论：`V30_P0B_TRACK_HEAD_DEV_NO_GO / NO_GO_STOP_BEFORE_EVALUATION`

V1 的显式 no-target 头能把 dev 假接受控制到 `6/1200=0.005`，单侧 Clopper-Pearson 95% 上界为 `0.00984465`，但整体 present recall 只有 `0.744583`；partial-overlap accept 只有 `0.036667`，overlap target attribution 为 `0.526667`，平均 SI-SDR improvement 为 `-10.22895 dB`。因此它没有学会 enrollment 对应的目标人提取，不能读取 evaluation，更不能进入 Dataset A。

本轮保留 no-target 显式监督和外部平衡配方，停止继续增加 epoch、调 threshold 或重复小型 STFT-FiLM 掩码。追加式 successor `V30 P0c` 改为在 mixture 短窗上直接运行冻结 CAM++，训练 enrollment-relative 的时间连续 activity/presence 头；先验证“谁在说话”，不同时承担波形重建。

冻结证据：

- `D:/XH-202615_V30_p0b_waketrack/track_head_v1/full/V30_P0B_TRACK_HEAD_DEV_RECEIPT.json`
- checkpoint SHA256：`332226D9CDEC5F5A6DC456EC0DCB98234D056647112C82D47D44A6C447748F3D`
- Dataset A audio/label access：`0/0`
- evaluation audio read：`0`

