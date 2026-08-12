# XH-202615 V27 候选闭环封存报告

封存时间：2026-08-12T14:37:12.053221+00:00

## 结论

```text
NO_GO_V27_PUBLIC_CANDIDATE_SEARCH_EXHAUSTED_KEEP_V5
```

已核验 `23` 个具体 V27 候选的 frozen receipt 与报告。所有具体候选均为 No-Go；V27c 研究父路线及 V27k 公开来源占位同步关闭为等待新来源，不把尚未出现的新模型伪装成已评测候选。

## 当前正式方案

```text
run_final.ps1 -Profile v5_post_block
CER = 0.394028595
RR  = 0.930379747
```

## 具体候选证据

| 候选 | 决策 | receipt | 报告 |
| --- | --- | --- | --- |
| `V27a_FireRedASR2_AED` | `NO_GO_FIREREDASR2_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27a_firered_evaluation\v27a_firered_completion_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27a_firered_aed_final_report_2026-08-10.md` |
| `V27b_MossFormer2_SS_16K_CAMPP_separate_select` | `NO_GO_V27B_MOSSFORMER2_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27b_external_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27b_external_gate_report_2026-08-10.md` |
| `V27c_USEF_TSE_official` | `NO_GO_SOURCE_LICENSE_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27c_usef_tse_source_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27c_usef_tse_source_gate_2026-08-10.md` |
| `V27c_self_trained_external_enrollment_conditioned_pse` | `NO_GO_V27C_SELF_TRAINED_PSE_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27c_external_pse_gate_receipt_corrected.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27c_external_pse_gate_report_2026-08-10.md` |
| `V27d_phase_consistent_pse` | `NO_GO_V27D_PHASE_SYNTHESIS_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27d_phase_consistent_pse_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27d_phase_consistent_pse_gate_report_2026-08-10.md` |
| `V27e_CAMPP_sliding_target_evidence` | `NO_GO_V27E_CAMPP_SLIDING_EVIDENCE_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27e_external_campp_sliding_target_evidence_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27e_external_campp_sliding_target_evidence_gate_report_2026-08-10.md` |
| `V27f_CAMPP_cohort_presence` | `NO_GO_V27F_COHORT_PRESENCE_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27f_external_camp_cohort_presence_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27f_external_camp_cohort_presence_gate_report_2026-08-10.md` |
| `V27g_CAMPP_ASNorm` | `NO_GO_V27G_ASNORM_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27g_external_campp_asnorm_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27g_external_campp_asnorm_report_2026-08-10.md` |
| `V27h_FPR_calibrated_ASNorm` | `NO_GO_V27H_FPR_CALIBRATED_ASNORM_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27h_external_fpr_calibrated_asnorm_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27h_external_fpr_calibrated_asnorm_report_2026-08-10.md` |
| `V27i_HMM_target_mask` | `NO_GO_V27I_HMM_TARGET_MASK_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27i_conditional_hmm_target_mask_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27i_conditional_hmm_target_mask_report_2026-08-10.md` |
| `V27j_AV_MossFormer2_TSE` | `NO_GO_V27J_AV_MOSSFORMER2_TSE_NOT_AUDIO_ONLY_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27j_av_mossformer2_tse_source_receipt_corrected.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27j_av_mossformer2_tse_source_gate_report_2026-08-10_corrected.md` |
| `V27k_WeSep` | `NO_GO_V27K_WESEP_CODE_LICENSE_UNCLEAR_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27k_wesep_source_gate_receipt_corrected.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27k_wesep_source_gate_report_2026-08-10_corrected.md` |
| `V27l_AD_FlowTSE` | `NO_GO_V27L_AD_FLOWTSE_WEIGHT_PROVENANCE_UNCLEAR_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27l_ad_flowtse_source_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27l_ad_flowtse_source_gate_report_2026-08-10.md` |
| `V27m_REAL_TSE` | `NO_GO_V27M_REAL_TSE_WEIGHT_PROVENANCE_UNCLEAR_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27m_real_tse_source_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27m_real_tse_source_gate_report_2026-08-10.md` |
| `V27n_Target_Conversation_Extraction` | `NO_GO_V27N_TARGET_CONVERSATION_WEIGHT_PROVENANCE_UNCLEAR_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27n_target_conversation_extraction_source_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27n_target_conversation_extraction_source_gate_report_2026-08-10.md` |
| `V27o_DAVE` | `NO_GO_V27O_DAVE_NO_AUDIO_ENROLLMENT_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27o_dave_source_gate_receipt_corrected_v2.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27o_dave_source_gate_report_2026-08-12_corrected_v2.md` |
| `V27p_Pos_Neg_Enrollment_TSE` | `NO_GO_V27P_POS_NEG_ENROLL_INPUT_OR_LICENSE_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27p_posneg_enroll_source_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27p_posneg_enroll_source_gate_report_2026-08-12.md` |
| `V27q_VoiceFilter_Lite` | `NO_GO_V27Q_VOICEFILTER_LITE_NO_OFFICIAL_WEIGHT_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27q_voicefilter_lite_source_gate_receipt_corrected_v2.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27q_voicefilter_lite_source_gate_report_2026-08-12_corrected_v2.md` |
| `V27r_DAE_TSE_keyword_cue` | `NO_GO_V27R_DAE_TSE_KEYWORD_CUE_NOT_AUDIO_ENROLLMENT_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27r_dae_tse_source_gate_receipt_corrected_v2.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27r_dae_tse_source_gate_report_2026-08-12_corrected_v2.md` |
| `V27s_TD_SpeakerBeam` | `NO_GO_V27S_TD_SPEAKERBEAM_NO_OFFICIAL_WEIGHT_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27s_td_speakerbeam_source_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27s_td_speakerbeam_source_gate_report_2026-08-12.md` |
| `V27t_3S_TSE` | `NO_GO_V27T_3S_TSE_SIX_MIC_OR_WEIGHT_GATE_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27t_3s_tse_source_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27t_3s_tse_source_gate_report_2026-08-12.md` |
| `V27u_OpenSpeakerBeam_SS` | `NO_GO_V27U_OPENSPKBEAM_LICENSE_OR_WEIGHT_GATE_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27u_openspeakerbeam_ss_source_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27u_openspeakerbeam_ss_source_gate_report_2026-08-12.md` |
| `V27v_DAGGER` | `NO_GO_V27V_DAGGER_ORACLE_DIARIZATION_OR_WEIGHT_GATE_KEEP_V5` | `C:\Users\wfy\Desktop\voice_recognize\outputs\v27_campaign\v27v_dagger_source_gate_receipt.json` | `C:\Users\wfy\Desktop\voice_recognize\docs\v27v_dagger_source_gate_report_2026-08-12.md` |

## 研究父路线

- `V27c_conditional_TSE_or_SE_DiCoW`：所有已登记子路线均已封存 No-Go；后续只等满足完整 source gate 的新来源。
- `V27k_licensed_audio_only_tse_source_gate`：WeSep 已因代码许可证门禁 No-Go；未来来源必须重新满足全部门禁，不能复用该失败候选。

## 下一条路线

只保留条件式 enrollment-conditioned TSE/PSE source gate，不进入默认链路。必须先通过单通道输入、单路唤醒 enrollment、代码/权重许可证、固定 revision/SHA256、断网加载、batch=1 确定性和外部身份/拒识门禁，之后才允许任何 Dataset A shadow。

## 保护边界

- 本次只读取已封存 receipt/report 和 registry；没有新增音频推理。
- Dataset A 未访问，正式提交策略未修改，历史 No-Go receipt 未覆盖。
- `src/infer.py`、`run_final.ps1`、V5 阈值和正式提交 JSON 保持不变。
