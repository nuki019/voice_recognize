"""逐条试听页：混音 + 分轨 + 门控/文本池/选句中间结果。

诊断页，不是成绩。不改 v5_post_block 与提交 runtime。
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from urllib.parse import quote

from src.domain_grammar import score_domain_command
from src.metrics import cer_counts, normalize_text
from submission.r2g4_track.runtime.text_postprocess import (
    is_junk_track_text,
    latin_ratio,
    pick_prefer_track_firered,
    score_domain,
)

ROOT = Path(__file__).resolve().parents[1]
R2 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
R1 = Path(r"D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION")
PARENT = R2 / "diagnostics/R2G3_keep_trying_20260829/empty_u1_cover_no_actemp_no_xiangting_predictions.jsonl"
PRED = R2 / "diagnostics/R2G3_long_adj_reject_20260830/empty_u1_long_adj_reject_predictions.jsonl"
CHAMP = R2 / "diagnostics/R2G3_selector_replay_20260828/firered_no_max_domain_predictions.jsonl"
G3_ROWS = R2 / "evaluation_r2/candidates/R2G3_track_fixed/evaluation_rows.csv"
G1_ROWS = R2 / "evaluation_r2/candidates/R2G1_track_fixed/evaluation_rows.csv"
TRACE = R2 / "A_DOMAIN_R2_GATE_TRACE_SEALED.jsonl"
FEAT = R2 / "A_DOMAIN_R2_GATE_FEATURES.jsonl"
HYP = R2 / "text_pool_r2/A_DOMAIN_R2_TEXT_HYPOTHESES.jsonl"
W2_TRACE = R2 / "diagnostics/R2G1_wake_replay_20260826/W2_dualscale_2s_1s_SCORE_TRACE.jsonl"
JOIN = Path(r"D:/XH-202615_V43_V56/successor_v48_v56_r3/dataset_a_evaluation/dataset_a_join_snapshot.jsonl")
ENROLL = R1 / "enrollment_r1/A_DOMAIN_R1_ENROLLMENT_TRACE.jsonl"
NEUTRAL_DEV = R1 / "dev/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl"
NEUTRAL_HOLD = R1 / "holdout/A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl"
BLIND = ROOT / "work" / "v28_blind"
GLOBAL_WAV = R1 / "global_tracks_r1" / "wav"
SHARE_ROOT = ROOT / "xh202615_listening_q864_20260831"
HTML_PATH = SHARE_ROOT / "index.html"


def nonempty(text: str | None) -> bool:
    return bool(normalize_text(text or ""))


def load_jsonl(path: Path, key: str = "row_id") -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            out[obj[key]] = obj
    return out


def audio_src(path: Path | None, rel: str | None = None) -> str:
    if path is None or not path.is_file():
        return ""
    path = path.resolve()
    if rel:
        dest = SHARE_ROOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(path, dest)
        return rel.replace("\\", "/")
    try:
        relative = path.relative_to(ROOT.resolve()).as_posix()
        return quote(relative, safe="/")
    except ValueError:
        return path.as_uri()


def list_track_wavs(
    stream: str,
    sample_id: str,
    selected_uid: str | None,
    extras: dict[str, dict] | None = None,
    row_id: str | None = None,
) -> list[dict]:
    folder = GLOBAL_WAV / stream / sample_id
    rows: list[dict] = []
    if not folder.is_dir():
        return rows
    extras = extras or {}
    for path in sorted(folder.glob("*.wav")):
        uid = path.stem
        extra = extras.get(uid) or {}
        mark = "★已送去识别 " if selected_uid and uid == selected_uid else "未送去识别 "
        bits = [mark, "命令轨" if stream == "command" else "唤醒轨", uid[-8:]]
        if extra.get("coverage") is not None:
            bits.append(f"覆盖度{float(extra['coverage']):.2f}")
        if extra.get("asr"):
            bits.append("听写「" + str(extra["asr"])[:24] + "」")
        if extra.get("score") is not None:
            bits.append(f"和唤醒像不像{float(extra['score']):.2f}")
        rows.append(
            {
                "uid": uid,
                "label": " ".join(bits),
                "selected": bool(selected_uid and uid == selected_uid),
                "src": audio_src(path, f"audio/{stream}/{row_id}/{path.name}" if row_id else None),
                "hint": extra.get("hint") or "",
            }
        )
        if len(rows) >= 6:
            break
    return rows


def cluster_rows(hyp: dict, gate: str) -> list[dict]:
    pool = (((hyp.get("gates") or {}).get(gate) or {}).get("pools") or {}).get("track") or {}
    rows = []
    for cluster in pool.get("clusters") or []:
        text = cluster.get("text") or ""
        origins = [str(item) for item in (cluster.get("origins") or [])]
        rows.append(
            {
                "text": text,
                "origins": origins,
                "support": int(cluster.get("family_support") or 0),
                "domain": round(float(score_domain(text)), 2) if nonempty(text) else 0.0,
                "junk": bool(nonempty(text) and is_junk_track_text(text)),
            }
        )
    fixed = (pool.get("fixed") or {}).get("content") or ""
    policy = (pool.get("fixed") or {}).get("selection_policy") or ""
    return rows, fixed, policy


def firered_pick(clusters: list[dict], fallback: str) -> str:
    hyps: list[tuple[str, int, str]] = []
    for cluster in clusters:
        text = cluster.get("text") or ""
        for origin in cluster.get("origins") or []:
            origin = str(origin)
            if "firered" not in origin:
                continue
            rank = 1 if "top1" in origin else 2 if "top2" in origin else 9
            hyps.append(("firered", rank, text))
    return pick_prefer_track_firered(hyps, fallback)


def commandish(text: str) -> str:
    if not nonempty(text):
        return "empty"
    score = float(score_domain_command(text).score)
    n = len(normalize_text(text))
    if n >= 18:
        return "long_or_chatter"
    if score >= 0.55:
        return "like_command"
    if score >= 0.35:
        return "weak_command"
    return "not_command"


def gate_reason(score_f: float | None, adj: int | None) -> str:
    if score_f is None:
        return "no_path"
    if score_f >= 0.45:
        if adj is not None and score_f < 0.48 and adj >= 4:
            return "long_adj_reject"
        return "g3_accept"
    if adj is not None and score_f >= 0.42 and adj <= 2:
        return "gray_eligible"
    return "hard_reject"


def engine_tag(origins: list[str]) -> str:
    blob = " ".join(origins).lower()
    if "firered" in blob:
        return "FireRed"
    if "sensevoice" in blob or "sense" in blob:
        return "SenseVoice"
    if "paraformer" in blob:
        return "Paraformer"
    if origins:
        return "其他"
    return "未知"


def cluster_origins(clusters: list[dict], text: str) -> list[str]:
    want = normalize_text(text)
    for cluster in clusters:
        if normalize_text(cluster.get("text") or "") == want:
            return [str(x) for x in (cluster.get("origins") or [])]
    return []


def clip(text: str | None, n: int = 36) -> str:
    value = str(text or "").replace("\n", " ")
    return value if len(value) <= n else value[: n - 1] + "…"


CHAR_W = 0.5 / 9512
FA_W = 0.5 / 474
BUCKET_ORDER = ["本次加拒清空", "池顶无更好句", "正样本空拒", "池内有更好句", "G3过门误放", "填空误放"]


def nv(value: object, nd: int = 3) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.{nd}f}"
    if isinstance(value, bool):
        return "是" if value else "否"
    return str(value)


def main() -> None:
    SHARE_ROOT.mkdir(parents=True, exist_ok=True)
    preds = load_jsonl(PRED)
    parents = load_jsonl(PARENT) if PARENT.is_file() else {}
    champs = load_jsonl(CHAMP) if CHAMP.is_file() else {}
    traces = load_jsonl(TRACE)
    hyps = load_jsonl(HYP)
    feats = load_jsonl(FEAT)
    w2s = load_jsonl(W2_TRACE)
    enrolls = load_jsonl(ENROLL, "sample_id") if ENROLL.is_file() else {}
    joins = load_jsonl(JOIN) if JOIN.is_file() else {}
    with G3_ROWS.open(encoding="utf-8") as handle:
        rows = {row["row_id"]: row for row in csv.DictReader(handle)}
    g1_pred = {}
    if G1_ROWS.is_file():
        with G1_ROWS.open(encoding="utf-8") as handle:
            g1_pred = {row["row_id"]: row.get("prediction_text") or "" for row in csv.DictReader(handle)}
    wake_text: dict[str, str] = {}
    for path in (NEUTRAL_DEV, NEUTRAL_HOLD):
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                obj = json.loads(line)
                wake_text[obj["sample_id"]] = obj.get("wake_text") or ""

    cases: list[dict] = []
    counts = {
        "fa": 0, "fr": 0, "wrong_select": 0, "pool_miss": 0,
        "other_speech": 0, "exact": 0, "correct_reject": 0,
        "other_wake_unclear": 0, "other_wake_ok_two_cmd": 0, "other_extra_cmd": 0, "other_wake_wrong": 0,
        "fa_g3": 0, "fa_fill": 0,
    }

    for row_id, base in rows.items():
        hyp_text = (preds.get(row_id) or {}).get("prediction_text") or ""
        parent_text = (parents.get(row_id) or {}).get("prediction_text") or ""
        cls = base["class"]
        ref = base.get("reference_text") or ""
        is_pos = cls == "positive"
        empty = not nonempty(hyp_text)
        cleared = nonempty(parent_text) and empty
        if is_pos and nonempty(hyp_text) and normalize_text(hyp_text) == normalize_text(ref):
            counts["exact"] += 1
            continue
        if (not is_pos) and empty and not cleared:
            counts["correct_reject"] += 1
            continue

        hyp_obj = hyps.get(row_id) or {}
        sample_id = hyp_obj.get("sample_id") or (traces.get(row_id) or {}).get("sample_id") or ""
        trace = ((traces.get(row_id) or {}).get("candidates") or {}).get("G3_utility40") or {}
        score = trace.get("score")
        score_f = None if score is None else float(score)
        w2 = (((w2s.get(row_id) or {}).get("candidates") or {}).get("G3_utility40") or {}).get("score")
        feat = ((feats.get(row_id) or {}).get("recipes") or {}).get("coverage_top1_mean") or {}
        paths = feat.get("top_paths") or []
        top1 = paths[0] if paths else {}
        top2 = paths[1] if len(paths) > 1 else {}
        adj_raw = top1.get("longest_adjacent_windows")
        adj = None if adj_raw is None else int(adj_raw)
        reason = gate_reason(score_f, adj)
        selected_cmd = str(top1.get("command_track_uid") or "")
        selected_wake = str(top1.get("wake_track_uid") or "")
        n_cmd = int((feats.get(row_id) or {}).get("command_global_track_count") or 0)
        n_wake = int((feats.get(row_id) or {}).get("wake_global_track_count") or 0)
        g3_clusters, g3_fixed, g3_policy = cluster_rows(hyp_obj, "G3_utility40")
        g1_clusters, g1_fixed, _g1_policy = cluster_rows(hyp_obj, "G1_high_recall")
        pool_texts = [row["text"] for row in g3_clusters if nonempty(row["text"])] or [
            row["text"] for row in g1_clusters if nonempty(row["text"])
        ]
        firered = firered_pick(g3_clusters or g1_clusters, g3_fixed or g1_fixed)
        champ_text = (champs.get(row_id) or {}).get("prediction_text") or ""
        wake_cands = (enrolls.get(sample_id) or {}).get("candidates") or []
        wake_extra: dict[str, dict] = {}
        coverages: list[tuple[str, float]] = []
        wake_proc: list[str] = []
        for cand in wake_cands:
            uid = str(cand.get("global_track_uid") or "")
            cov = float(cand.get("wake_phrase_coverage") or 0.0)
            asr_w = str(cand.get("asr_text") or "")
            coverages.append((uid, cov))
            wake_extra[uid] = {
                "coverage": cov,
                "asr": asr_w,
                "hint": "这条唤醒分轨听写出来的字，用来看像不像唤醒词",
            }
            mark = "★" if uid == selected_wake else "·"
            wake_proc.append(f"{mark}覆盖度{cov:.2f} 听写「{clip(asr_w, 20)}」")
        sel_cov = next((cov for uid, cov in coverages if uid == selected_wake), None)
        max_cov = max((cov for _uid, cov in coverages), default=None)
        cmd_extra: dict[str, dict] = {}
        if selected_cmd:
            cmd_extra[selected_cmd] = {"score": top1.get("score"), "hint": "现网只把这条送进识别器"}
        if top2.get("command_track_uid"):
            cmd_extra[str(top2["command_track_uid"])] = {
                "score": top2.get("score"),
                "hint": "拼出来了但分差大时通常不送去识别",
            }

        err = None
        nref = None
        best_text = hyp_text
        best_err = None
        exact_in_pool = False
        bucket = ""
        link = ""
        verdict = ""
        listen = ""
        if is_pos:
            err, nref = cer_counts(ref, hyp_text)
            best_err = err
            for cand in pool_texts:
                c_err, _ = cer_counts(ref, cand)
                if normalize_text(cand) == normalize_text(ref):
                    exact_in_pool = True
                if c_err < best_err:
                    best_err = c_err
                    best_text = cand
            if cleared:
                bucket = "本次加拒清空"
                counts["fr"] += 1
                link = "正样本被加拒误伤"
                verdict = "上一版写出了字，本版因平均分 < 0.48 且邻窗 ≥ 4 被清空。听完判断该不该拒。"
                listen = "听命令混音和★命令轨。若确实是目标人在下指令，这条就是误伤。"
            elif empty:
                bucket = "正样本空拒"
                counts["fr"] += 1
                if reason == "no_path":
                    link = "无配对路径"
                    verdict = "enrollment 或跟轨没有给出配对路径，后面没有分数。"
                elif pool_texts and exact_in_pool:
                    link = "门拒了但池里已有正确句"
                    verdict = "不是 ASR 不会写。G3/G1 池里已经有逐字正确句，门不让输出。"
                    listen = "听命令混音：人在不在。再看下面文本池里标成「池内更好」的那句。"
                elif pool_texts:
                    link = "门拒了且池里也没有对的句"
                    verdict = "门没过；即便写出，池里的字也对不上标签。"
                else:
                    link = "门拒了且文本池是空的"
                    verdict = "硬拒之后这条命令轨上几家 ASR 都没有字，像是没把目标人送进识别器。"
                    listen = "听★命令轨有没有人声。没有 → 拆声/跟轨；有人声但池空 → ASR 空输出。"
                listen = listen or "对照说话人分和 0.45 门槛。"
            elif exact_in_pool or (best_err is not None and best_err < err):
                bucket = "池内有更好句"
                counts["wrong_select"] += 1
                hyp_eng = engine_tag(cluster_origins(g3_clusters or g1_clusters, hyp_text))
                best_eng = engine_tag(cluster_origins(g3_clusters or g1_clusters, best_text))
                if exact_in_pool:
                    link = f"池内已有正确句，选成了{hyp_eng}"
                    verdict = f"文本池里已经有和标签一样的句，现网却写成了 {hyp_eng} 的「{clip(hyp_text)}」。"
                elif hyp_eng == "FireRed" and best_eng != "FireRed":
                    link = "轨 FireRed 优先压过更好 ASR"
                    verdict = f"现网强制优先 FireRed。更好的是 {best_eng}：「{clip(best_text)}」。"
                elif nonempty(hyp_text) and is_junk_track_text(hyp_text):
                    link = "垃圾句没换上更好句"
                    verdict = "写出的像垃圾句，池里有更像样的句但没换上。"
                else:
                    link = f"选了次优（{hyp_eng}，更好是{best_eng}）"
                    verdict = f"池内更好句少 {err - best_err} 个错字。"
                listen = "对照 G3 文本池：蓝框是现网，绿框是池内更好。"
            elif (nref or 0) and err / max(nref, 1) >= 0.7:
                bucket = "池顶无更好句"
                counts["pool_miss"] += 1
                counts["other_speech"] += 1
                if sel_cov is not None and max_cov is not None and sel_cov + 0.10 < max_cov:
                    link = "覆盖度选错唤醒轨"
                    counts["other_wake_wrong"] += 1
                    verdict = "另一条唤醒分轨更像唤醒词，系统没用它当本人音色。"
                    listen = "先听两条唤醒分轨。★ 应标在正在说唤醒词的那条上。"
                elif (sel_cov is not None and sel_cov < 0.25) and (max_cov is not None and max_cov < 0.25):
                    link = "唤醒没拆干净"
                    counts["other_wake_unclear"] += 1
                    verdict = "两条唤醒分轨覆盖度都低于 0.25。不是编号选错，是两路没把说唤醒词的人拆出来。"
                    listen = "听唤醒混音和两条唤醒分轨。混音里有唤醒词、分轨都没有，就是拆丢了。"
                elif n_cmd >= 3:
                    link = "命令≥3条但只听 top1"
                    counts["other_extra_cmd"] += 1
                    verdict = "唤醒覆盖度最高的已选中；命令拼出 3 条以上，通常只识别第 1 条。"
                    listen = "听没有★的命令分轨，看标签那句在不在上面。"
                else:
                    link = "两路命令跟错人或装不下"
                    counts["other_wake_ok_two_cmd"] += 1
                    verdict = "唤醒人选的是覆盖度最高的那条。命令几乎只有两路：人拆出来了但跟错命令轨，或两路装不下目标人。"
                    listen = "1）听★命令轨是不是系统写的闲聊。2）听没有★的命令轨有没有标签指令。"
            elif nonempty(hyp_text) and (is_junk_track_text(hyp_text) or latin_ratio(hyp_text) >= 0.5):
                bucket = "池顶无更好句"
                counts["pool_miss"] += 1
                link = "ASR 听成垃圾/英文/过长"
                verdict = "人基本跟对了，但这条轨上几家模型都写成垃圾句或英文，池里也没有更好句。"
                listen = "听★命令轨：是目标人在说指令，还是旁边人/噪声。"
            else:
                bucket = "池顶无更好句"
                counts["pool_miss"] += 1
                link = "ASR 近错（同指令写错字）"
                verdict = "跟轨方向对，池顶就是写错几个字的同一句指令。换选择器救不回来。"
                listen = "对照标签和现网，看是音近还是关键词听岔。"
        else:
            kind = commandish(hyp_text if not cleared else parent_text)
            if cleared:
                bucket = "本次加拒清空"
                link = "负样本误放被清掉"
                verdict = "上一版误写成了字，本版因平均分 < 0.48 且邻窗 ≥ 4 清空。听完确认是不是别人/不像目标人。"
                listen = "听命令混音：有没有目标音色在下指令。没有 → 这刀砍对了。"
            elif reason == "g3_accept":
                counts["fa"] += 1
                bucket = "G3过门误放"
                counts["fa_g3"] += 1
                if kind in {"not_command", "long_or_chatter"} or is_junk_track_text(hyp_text):
                    link = "过门后本可当垃圾句清掉"
                    verdict = "说话人分已经过 0.45，但写出的不像口令（过长/英文/领域分低）。现网 junk 只换句、不清空。"
                elif kind == "like_command":
                    link = "过门且文本像真口令"
                    verdict = "负样本上目标人（或很像的人）说了一句像指令的话，声纹门认为该写。"
                else:
                    link = "过门、弱口令"
                    verdict = "过门后文本有一点像口令， junk 规则没清掉。"
                listen = "听命令混音：有没有人在下指令。再看 junk / 领域分。"
            else:
                counts["fa"] += 1
                bucket = "填空误放"
                counts["fa_fill"] += 1
                link = "硬拒后仍写出" if reason != "gray_eligible" else "灰区邻窗填空"
                if nonempty(champ_text):
                    verdict = "08-28 冠军已经写出这句话。empty-U1 没有新添这条误接受。来自灰区/G1/Raw 在门下填空。"
                else:
                    verdict = "原门该拒，后来填空才写出。"
                listen = "对照「冠军已写出」和当前输出是否同一句。"

        stage = bucket
        filled_below = (not is_pos and nonempty(hyp_text) and reason != "g3_accept") or (
            is_pos and nonempty(hyp_text) and reason == "hard_reject"
        )
        tags = [bucket, link, "正样本" if is_pos else "负样本"]
        if reason == "g3_accept":
            tags.append("第三档门过了")
        elif reason == "gray_eligible":
            tags.append("灰区可填")
        elif reason == "long_adj_reject":
            tags.append("长邻窗加拒")
        elif reason == "hard_reject":
            tags.append("硬伤门")
        else:
            tags.append("无配对路径")
        if filled_below:
            tags.append("门下仍写出")
        if nonempty(hyp_text) and is_junk_track_text(hyp_text):
            tags.append("输出像垃圾句")
        if bucket == "池顶无更好句" and (nref or 0) and (err or 0) / max(nref, 1) >= 0.7:
            tags.append("跑题听成别人")

        reason_cn = {
            "g3_accept": "过 0.45，允许写字",
            "gray_eligible": "灰区 0.42–0.45 且邻窗≤2，可填空",
            "long_adj_reject": "过 0.45 但平均分<0.48 且邻窗≥4，本版清空",
            "hard_reject": "低于门槛，按门应空",
            "no_path": "没有配对路径",
        }.get(reason, reason)

        step4_state = "bad" if (is_pos and empty) or ((not is_pos) and nonempty(hyp_text)) else "ok"
        if bucket == "本次加拒清空":
            step4_state = "warn"
        step6_state = "warn" if bucket in {"池内有更好句", "本次加拒清空"} else (
            "bad" if bucket in {"池顶无更好句", "正样本空拒", "G3过门误放", "填空误放"} else "ok"
        )
        domain_now = float(score_domain(hyp_text)) if nonempty(hyp_text) else 0.0
        latin_now = latin_ratio(hyp_text) if hyp_text else 0.0
        norm_len = len(normalize_text(hyp_text))
        top2_score = None if top2.get("score") is None else float(top2["score"])
        score_gap = None if score_f is None or top2_score is None else abs(score_f - top2_score)
        dq = round((err or 0) * CHAR_W, 6) if is_pos else round(FA_W, 6)
        if cleared and is_pos:
            dq = round((nref or 0) * CHAR_W, 6)
        junk_now = bool(nonempty(hyp_text) and is_junk_track_text(hyp_text))
        steps = [
            {
                "name": "1 拆声",
                "inn": "输入：唤醒混音、命令混音",
                "out": f"输出：唤醒 {n_wake} 条轨，命令 {n_cmd} 条轨",
                "detail": "听混音再听分轨，看人有没有被拆进某一条。",
                "state": "warn" if (sel_cov is not None and sel_cov < 0.25 and max_cov is not None and max_cov < 0.25) else ("ok" if n_cmd else "bad"),
                "params": [
                    ["分离器", "MossFormer2"],
                    ["每窗固定路数", "2"],
                    ["本条唤醒轨数", str(n_wake)],
                    ["本条命令轨数", str(n_cmd)],
                    ["命令轨上限（页上最多列出）", "6"],
                ],
            },
            {
                "name": "2 跟唤醒",
                "inn": "输入：各唤醒轨听写 vs 官方唤醒词",
                "out": "；".join(wake_proc) if wake_proc else "没有 enrollment 覆盖度",
                "detail": "★ 应是正在说唤醒词的人。两条覆盖度都低 = 拆丢了人，不是编号选错。",
                "state": "warn" if sel_cov is not None and sel_cov < 0.25 else "ok",
                "params": [
                    ["规则", "coverage_top1（覆盖度最高的唤醒轨 = 本人）"],
                    ["官方唤醒词", wake_text.get(sample_id, "") or "—"],
                    ["选定唤醒轨覆盖度", nv(sel_cov, 2)],
                    ["全部唤醒轨里最高覆盖度", nv(max_cov, 2)],
                    ["诊断线（本页）", "覆盖度 < 0.25 视为没拆干净"],
                    ["选定唤醒轨 uid 尾号", (selected_wake or "—")[-8:]],
                ],
            },
            {
                "name": "3 声纹打分",
                "inn": "输入：选定唤醒轨音色 vs 各命令轨",
                "out": f"说话人分 {nv(score_f)}，邻窗 {nv(adj, 0)}",
                "detail": "现网通常只把 top1 送进 ASR。",
                "state": "ok" if score_f is not None and score_f >= 0.45 else ("warn" if score_f is not None else "bad"),
                "params": [
                    ["声纹模型", "CAM++ 与 ERes2NetV2，现网用平均分"],
                    ["本条 CAM++", nv(top1.get("campp_similarity"))],
                    ["本条 ERes2NetV2", nv(top1.get("eres2netv2_similarity"))],
                    ["本条平均分（现网）", nv(score_f)],
                    ["第 2 命令轨平均分", nv(top2_score)],
                    ["top1 与 top2 分差", nv(score_gap)],
                    ["加 top2 的系统条件", "分差 < 0.05 才额外识别第 2 条"],
                    ["邻窗 longest_adjacent_windows", nv(adj, 0)],
                    ["W2 双尺度对照分（未进 runtime）", nv(None if w2 is None else float(w2))],
                    ["选定命令轨 uid 尾号", (selected_cmd or "—")[-8:]],
                ],
            },
            {
                "name": "4 过门",
                "inn": "输入：平均分、邻窗、灰区规则、长邻窗加拒",
                "out": reason_cn + ("；门下仍写出" if filled_below else ""),
                "detail": "正样本空着看这一步；负样本非空也看这一步。本版新增：已过 0.45 但分<0.48 且邻窗≥4 仍清空。",
                "state": step4_state,
                "params": [
                    ["G3 过线", "score ≥ 0.45 → 允许写字"],
                    ["灰区填空", "0.42 ≤ score < 0.45 且邻窗 ≤ 2"],
                    ["长邻窗加拒", "0.45 ≤ score < 0.48 且邻窗 ≥ 4 → 清空"],
                    ["硬拒", "score < 0.42，或灰区但邻窗 > 2"],
                    ["本条平均分", nv(score_f)],
                    ["本条邻窗", nv(adj, 0)],
                    ["本条判定", reason_cn],
                    ["门下仍写出", nv(filled_below)],
                    ["empty-U1 救援", "只填原空且原分 < 0.36 的正样本软空"],
                ],
            },
            {
                "name": "5 文本池 ASR",
                "inn": "输入：送去识别的命令轨波形",
                "out": f"G3 簇 {len(g3_clusters)}，G1 簇 {len(g1_clusters)}",
                "detail": "池空 = 没把人送进识别器或 ASR 空输出。",
                "state": "ok" if pool_texts else "bad",
                "params": [
                    ["ASR 引擎", "FireRed（主）+ SenseVoice + Paraformer"],
                    ["G3 池簇数", str(len(g3_clusters))],
                    ["G1 池簇数（对照，更松门）", str(len(g1_clusters))],
                    ["G3 投票句", clip(g3_fixed, 48) or "（空）"],
                    ["G3 选择策略", g3_policy or "—"],
                    ["轨 FireRed 句", clip(firered, 48) or "（空）"],
                    ["G1 对照输出", clip(g1_pred.get(row_id) or g1_fixed, 48) or "（空）"],
                    ["池内是否有更好句", nv(bucket == "池内有更好句")],
                    ["池内更好句错字", nv(best_err) if best_err is not None else "—"],
                ],
            },
            {
                "name": "6 选句与填空",
                "inn": "输入：轨优先 FireRed、junk、灰区/G1/Raw、empty-U1",
                "out": f"现网「{clip(hyp_text, 40) or '空'}」",
                "detail": verdict,
                "state": step6_state,
                "params": [
                    ["prefer_track_firered", "true（轨 FireRed 优先）"],
                    ["domain_select", "false（不做领域抢句）"],
                    ["gray_fill", "true"],
                    ["raw_challenger", "true（轨文本像 junk 且 Raw 领域分 ≥ 0.55 才换）"],
                    ["junk 判定", "latin≥0.5 或 循环 或 去标点字数≥18 或 领域分<0.35"],
                    ["junk 动作", "只换句，不清空"],
                    ["本条去标点字数", str(norm_len)],
                    ["本条 latin 比例", nv(latin_now, 2)],
                    ["本条领域分", nv(domain_now, 2)],
                    ["本条是否 junk", nv(junk_now)],
                    ["现网输出", clip(hyp_text, 60) or "（空）"],
                    ["加拒前输出", clip(parent_text, 60) or "（空）"],
                    ["08-28 冠军输出", clip(champ_text, 60) or "（空）"],
                    ["V5 对照", clip(base.get("v5_text") or "", 60) or "（空）"],
                    ["本条错字 / 扣 Q", f"{nv(err, 0)} 字 · ΔQ {dq:.4f}"],
                ],
            },
        ]

        cmd_tracks = list_track_wavs("command", sample_id, selected_cmd, cmd_extra, row_id=row_id)
        wake_tracks = list_track_wavs("wake", sample_id, selected_wake, wake_extra, row_id=row_id)
        top1_wav = Path(str(top1.get("wav_path") or ""))
        top1_src = audio_src(top1_wav, f"audio/command/{row_id}/{top1_wav.name}") if top1_wav.is_file() else ""
        if top1_src and not any(item["src"] == top1_src for item in cmd_tracks):
            cmd_tracks.insert(
                0,
                {"uid": selected_cmd, "label": "★已送去识别 命令轨", "selected": True, "src": top1_src, "hint": ""},
            )

        cases.append(
            {
                "row_id": row_id,
                "sample_id": sample_id,
                "original_id": (joins.get(row_id) or {}).get("original_id") or "",
                "is_pos": is_pos,
                "stage": stage,
                "bucket": bucket,
                "link": link,
                "tags": tags,
                "wake_text": wake_text.get(sample_id, ""),
                "reference": ref if is_pos else "",
                "current": hyp_text,
                "prev": parent_text,
                "champ": champ_text,
                "v5": base.get("v5_text") or "",
                "g1": g1_pred.get(row_id) or g1_fixed,
                "firered": firered,
                "oracle": best_text if bucket == "池内有更好句" else "",
                "errors": err,
                "best_err": best_err,
                "score": score_f,
                "w2": None if w2 is None else float(w2),
                "adj": adj,
                "reason": reason,
                "campp": top1.get("campp_similarity"),
                "eres": top1.get("eres2netv2_similarity"),
                "top2_score": top2.get("score"),
                "cmd_uid": selected_cmd,
                "wake_uid": selected_wake,
                "policy": g3_policy,
                "mix_cmd": audio_src(BLIND / "command_audio" / f"{row_id}.wav", f"audio/mix/{row_id}_cmd.wav"),
                "mix_wake": audio_src(BLIND / "wake_audio" / f"{row_id}.wav", f"audio/mix/{row_id}_wake.wav"),
                "cmd_tracks": cmd_tracks,
                "wake_tracks": wake_tracks,
                "g3_pool": g3_clusters[:10],
                "g1_pool": g1_clusters[:10],
                "steps": steps,
                "verdict": verdict,
                "listen": listen,
                "n_cmd": n_cmd,
                "n_wake": n_wake,
                "sel_cov": sel_cov,
                "max_cov": max_cov,
                "dq": dq,
            }
        )

    cases.sort(key=lambda row: (row["bucket"], row["link"], -(row["errors"] or 0), row["row_id"]))
    n_all = len(cases)
    dq_all = sum(float(row["dq"]) for row in cases) or 1.0
    big_menu: list[dict] = []
    small_menu: dict[str, list[dict]] = {}
    for name in BUCKET_ORDER:
        group = [row for row in cases if row["bucket"] == name]
        dq = sum(float(row["dq"]) for row in group)
        big_menu.append(
            {
                "id": name,
                "n": len(group),
                "pct_n": round(100.0 * len(group) / n_all, 1) if n_all else 0.0,
                "dq": round(dq, 4),
                "pct_dq": round(100.0 * dq / dq_all, 1),
            }
        )
        links: dict[str, list[dict]] = {}
        for row in group:
            links.setdefault(row["link"] or "未标注", []).append(row)
        small_rows = []
        for link_name, items in sorted(links.items(), key=lambda kv: -sum(float(x["dq"]) for x in kv[1])):
            ldq = sum(float(x["dq"]) for x in items)
            small_rows.append(
                {
                    "id": link_name,
                    "n": len(items),
                    "pct_n": round(100.0 * len(items) / max(len(group), 1), 1),
                    "dq": round(ldq, 4),
                    "pct_dq": round(100.0 * ldq / max(dq, 1e-12), 1),
                }
            )
        small_menu[name] = small_rows
    payload = json.dumps(
        {
            "counts": counts,
            "pred": str(PRED),
            "iteration": "20260830_long_adj_reject",
            "n_error": n_all,
            "dq_all": round(dq_all, 4),
            "q_now": 0.8642,
            "headline": "A 缓存诊断 CER 0.1999 / RR 0.9283 / Q 0.8642 / 误接受 34。不是比赛 B 成绩。",
            "menu": {"big": big_menu, "small": small_menu},
            "cases": cases,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    payload = payload.replace("</", "<\\/")
    HTML_PATH.write_text(TEMPLATE.replace("%%PAYLOAD%%", payload), encoding="utf-8")
    readme = SHARE_ROOT / "打开方式.txt"
    readme.write_text(
        "把整个文件夹打包发给别人即可，不要只发 index.html。\n"
        "解压后双击 index.html。音频在同目录 audio/ 下，用相对路径，不依赖 D 盘。\n"
        "这是练习集缓存试听，不是比赛成绩。本版等权 Q 约 0.864（上一版约 0.855）。\n"
        "大问题里的「本次加拒清空」= 因 平均分<0.48 且邻窗≥4 从有字改成空的 15 条。\n"
        "备注存在打开该页的浏览器里。用页顶「导出备注 JSON」发给对方。\n",
        encoding="utf-8",
    )
    print(json.dumps({"html": str(HTML_PATH), "rows": len(cases), "counts": counts, "bytes": HTML_PATH.stat().st_size}, ensure_ascii=False))


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Q0.864 长邻窗加拒 · 分步试听</title>
  <style>
    :root { color-scheme: light dark; --bg:#eef2f6; --panel:#fff; --text:#1b2430; --muted:#5f6b7a; --line:#d5dde8; --accent:#2b6de0; --soft:#eaf1ff; --ok:#0d7a4f; --bad:#b42318; --warn:#9a6700; }
    @media (prefers-color-scheme: dark) {
      :root { --bg:#10151b; --panel:#1b232d; --text:#eef2f7; --muted:#9aa6b4; --line:#3a4452; --accent:#7eabff; --soft:#24344d; --ok:#6ed6a6; --bad:#ff8d84; --warn:#f0c674; }
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.5 system-ui, "Microsoft YaHei", sans-serif; }
    button, input { font: inherit; }
    button { cursor: pointer; }
    .shell { width: min(1100px, 100%); margin: auto; padding: 16px 16px 88px; }
    h1 { margin: 0; font-size: 22px; }
    .sub { color: var(--muted); margin: 6px 0 0; }
    .row { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0; align-items: center; }
    .btn { border: 1px solid var(--line); background: var(--panel); color: var(--text); border-radius: 8px; padding: 6px 10px; text-align: left; max-width: 280px; }
    .btn .pct { display: block; font-size: 12px; opacity: 0.88; font-weight: 400; }
    .lab { color: var(--muted); font-size: 13px; margin: 8px 0 4px; font-weight: 600; }
    .params { display: grid; grid-template-columns: 168px 1fr; gap: 3px 10px; font-size: 13px; margin-top: 8px; }
    .params b { color: var(--muted); font-weight: 600; }
    .btn.on, .btn.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
    .card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 14px; margin: 10px 0; }
    .badge { display: inline-block; margin: 0 6px 6px 0; padding: 2px 8px; border-radius: 999px; background: var(--soft); color: var(--accent); font-size: 12px; }
    .audio-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    audio { width: 100%; margin-top: 4px; }
    .kv { display: grid; grid-template-columns: 132px 1fr; gap: 5px 10px; }
    .kv b { color: var(--muted); font-weight: 600; }
    .empty { color: var(--bad); }
    .ok { color: var(--ok); }
    .steps { display: grid; gap: 8px; }
    .step { border: 1px solid var(--line); border-radius: 10px; padding: 8px 10px; }
    .step.ok { border-left: 4px solid var(--ok); }
    .step.warn { border-left: 4px solid var(--warn); }
    .step.bad { border-left: 4px solid var(--bad); }
    .pool { display: grid; gap: 6px; }
    .cand { border: 1px dashed var(--line); border-radius: 8px; padding: 8px; }
    .cand.hit { border-style: solid; border-color: var(--ok); }
    .cand.cur { border-style: solid; border-color: var(--accent); }
    .nav { position: sticky; bottom: 0; display: grid; grid-template-columns: 1fr auto 1fr auto; gap: 10px; padding: 10px 0; background: color-mix(in srgb, var(--bg) 88%, transparent); }
    .nav .next { justify-self: end; }
    .export-bar { position: sticky; top: 0; z-index: 5; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 10px 0 8px; background: var(--bg); }
    #export_box { display: none; }
    #export_box textarea { min-height: 160px; font: 12px/1.4 ui-monospace, Consolas, monospace; }
    input[type=search] { flex: 1; min-width: 180px; border: 1px solid var(--line); border-radius: 8px; padding: 7px 10px; background: var(--panel); color: var(--text); }
    textarea { width: 100%; min-height: 64px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); color: var(--text); padding: 8px; }
    .callout { background: var(--soft); border-radius: 10px; padding: 10px 12px; margin: 8px 0; }
    .dl { display: grid; grid-template-columns: 160px 1fr; gap: 4px 10px; font-size: 13px; }
    .dl b { color: var(--muted); font-weight: 600; }
  </style>
</head>
<body>
  <main class="shell">
    <h1>长邻窗加拒后 · 大问题 / 小问题</h1>
    <div class="export-bar">
      <button class="btn primary" id="export_notes" type="button">导出备注 JSON</button>
      <button class="btn" id="copy_notes" type="button">复制备注</button>
      <span class="sub" id="note_count">本机备注：读取中</span>
    </div>
    <section class="card" id="export_box">
      <b>若浏览器没弹出下载，请全选复制下面文本，存成 .json 发给我</b>
      <textarea id="export_text" readonly></textarea>
    </section>
    <p class="sub" id="lead"></p>
    <p class="lab">大问题（占错误条数 · 占综合分损失 ΔQ）</p>
    <div class="row" id="big"></div>
    <p class="lab" id="small_lab">小问题（占当前大问题）</p>
    <div class="row" id="small"></div>
    <div class="row">
      <input id="search" type="search" placeholder="搜 row_id / 样本编号 / 文本">
      <span class="sub" id="counter"></span>
    </div>
    <section class="card" id="verdict_card">
      <b>这一条卡在哪</b>
      <p id="linkline" class="sub"></p>
      <p id="verdict" class="callout"></p>
      <p class="sub" id="listen"></p>
    </section>
    <section class="card">
      <div id="tags"></div>
      <div class="sub" id="ids"></div>
      <div class="params" id="texts" style="margin-top:8px"></div>
      <div class="audio-grid" style="margin-top:10px">
        <div><strong>命令混音</strong> <span class="sub">空格播放</span><audio id="mix_cmd" controls preload="metadata"></audio></div>
        <div><strong>唤醒混音</strong><audio id="mix_wake" controls preload="metadata"></audio></div>
      </div>
    </section>
    <section class="card">
      <b>命令分轨</b>
      <p class="sub">★ 是现网送去听写的那条。没有★的要听：有没有标签里那句指令。</p>
      <div class="audio-grid" id="cmd_tracks"></div>
    </section>
    <section class="card">
      <b>唤醒分轨</b>
      <p class="sub">★ 应是正在说页面「唤醒词」的那个人。覆盖度低 = 这条听写对不上唤醒词。</p>
      <div class="audio-grid" id="wake_tracks"></div>
    </section>
    <section class="card">
      <b>这一条 6 步（每步都是系统参数 + 本条测到的数）</b>
      <p class="sub">左边灰字是参数名。绿/黄/红 = 这一步像不像出错点。空格播命令混音，左右翻页，1–6 播命令分轨。</p>
      <div class="steps" id="steps"></div>
    </section>
    <section class="card">
      <b>G3 文本池</b>
      <p class="sub">G3：第三档门过了之后，送去听写的轨上几家模型写出的句子。</p>
      <div class="pool" id="g3_pool"></div>
      <p class="sub" style="margin-top:10px">G1 宽松池（对照）</p>
      <div class="pool" id="g1_pool"></div>
    </section>
    <section class="card">
      <b>备注</b>
      <textarea id="note" placeholder="听完可写：选错轨、FireRed 听岔、唤醒载体脏、标签可疑……"></textarea>
    </section>
    <nav class="nav">
      <button class="btn" id="prev">上一句</button>
      <span class="sub" id="saved">左右键翻页，1–6 播命令分轨</span>
      <button class="btn next primary" id="next">下一句</button>
    </nav>
  </main>
  <script>
    const DATA = %%PAYLOAD%%;
    const CASES = DATA.cases;
    const KEY = "r2g3-step-listening-v5-q864";
    const notes = JSON.parse(localStorage.getItem(KEY) || "{}");
    let big = "全部";
    let small = "全部";
    let index = 0;
    const $ = id => document.getElementById(id);
    $("lead").textContent = (DATA.headline || "练习集缓存，不是比赛成绩。") + " 本页 " + (DATA.n_error||CASES.length) + " 条。分享请打包整个文件夹（含 audio/），不要只发 html。";
    function noteDump() {
      const nonempty = Object.fromEntries(Object.entries(notes).filter(([,v]) => String(v||"").trim()));
      return JSON.stringify({key: KEY, n_nonempty: Object.keys(nonempty).length, notes: nonempty}, null, 2);
    }
    function refreshNoteCount() {
      const n = Object.values(notes).filter(v => String(v||"").trim()).length;
      $("note_count").textContent = "本机备注 " + n + " 条";
    }
    $("export_notes").onclick = () => {
      const text = noteDump();
      $("export_text").value = text;
      $("export_box").style.display = "block";
      const blob = new Blob([text], {type: "application/json"});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "r2g3-listening-notes-q864.json";
      a.click();
    };
    $("copy_notes").onclick = async () => {
      const text = noteDump();
      $("export_text").value = text;
      $("export_box").style.display = "block";
      try { await navigator.clipboard.writeText(text); $("note_count").textContent = "已复制"; }
      catch (e) { $("note_count").textContent = "请手动全选复制"; }
    };
    function list() {
      const q = $("search").value.trim().toLowerCase();
      return CASES.map((c,i) => [c,i]).filter(([c]) => {
        if (big !== "全部" && c.bucket !== big) return false;
        if (small !== "全部" && c.link !== small) return false;
        if (!q) return true;
        const blob = [c.row_id, c.sample_id, c.original_id, c.current, c.reference, c.wake_text, c.link].join(" ").toLowerCase();
        return blob.includes(q);
      }).map(([,i]) => i);
    }
    function move(d) {
      const xs = list();
      if (!xs.length) return;
      let p = xs.indexOf(index);
      if (p < 0) { index = xs[0]; render(); return; }
      index = xs[(p + d + xs.length) % xs.length];
      render();
      window.scrollTo({top:0, behavior:"smooth"});
    }
    function txt(v) { return v ? v : "（空）"; }
    function num(v) {
      if (v === null || v === undefined || v === "") return "—";
      return Number(v).toFixed(3);
    }
    function cell(k, v, cls) { return `<b>${k}</b><div class="${cls||""}">${v}</div>`; }
    function audios(items, boxId) {
      const box = $(boxId);
      if (!items || !items.length) { box.innerHTML = "<p class='sub'>没有找到分轨文件</p>"; return; }
      box.innerHTML = items.map((t,i) => `<div><strong>${t.label}</strong><div class="sub">${boxId==="cmd_tracks" ? (i+1)+" 键播放" : ""} ${t.hint||""}</div><audio data-kind="${boxId}" data-i="${i}" controls preload="metadata" src="${t.src||""}"></audio></div>`).join("");
    }
    function poolHtml(rows, current, oracle) {
      if (!rows || !rows.length) return "<p class='sub'>空池</p>";
      return rows.map(r => {
        const cur = r.text && current && r.text === current;
        const hit = r.text && oracle && r.text === oracle;
        const cls = hit ? "cand hit" : (cur ? "cand cur" : "cand");
        return `<div class="${cls}"><div>${txt(r.text)}</div><div class="sub">来源 ${ (r.origins||[]).join(" / ") || "—" }　领域分 ${r.domain}　票 ${r.support}${r.junk ? "　像垃圾句" : ""}${cur ? "　← 现网选用" : ""}${hit ? "　← 池内更好" : ""}</div></div>`;
      }).join("");
    }
    function pill(id, label, on) {
      return `<button class="btn ${on?"on":""}" data-id="${id}">${label}</button>`;
    }
    function pctLine(row, ofWhat) {
      return `${row.n}条 ${row.pct_n}%${ofWhat} · ΔQ ${row.dq}（${row.pct_dq}%）`;
    }
    function renderFilters() {
      const menu = DATA.menu || {big:[], small:{}};
      const allN = DATA.n_error || CASES.length;
      const allDq = DATA.dq_all || 0;
      const bigBtns = [pill("全部", `全部<br><span class="pct">${allN}条 100% · ΔQ ${allDq}（100%）`, big==="全部")]
        .concat(menu.big.map(row => pill(row.id, `${row.id}<br><span class="pct">${pctLine(row, "错误")}</span>`, big===row.id)));
      $("big").innerHTML = bigBtns.join("");
      $("big").querySelectorAll("[data-id]").forEach(b => b.onclick = () => {
        big = b.dataset.id;
        small = "全部";
        const xs = list();
        if (!xs.includes(index)) index = xs[0] ?? 0;
        renderFilters(); render();
      });
      const smalls = big === "全部" ? [] : (menu.small[big] || []);
      $("small_lab").style.display = big === "全部" ? "none" : "";
      $("small").style.display = big === "全部" ? "none" : "";
      if (big !== "全部") {
        const sub = [pill("全部", `这类全部<br><span class="pct">先看小类占比再点进去</span>`, small==="全部")]
          .concat(smalls.map(row => pill(row.id, `${row.id}<br><span class="pct">${row.n}条 ${row.pct_n}%本类 · ΔQ ${row.dq}（${row.pct_dq}%本类）</span>`, small===row.id)));
        $("small").innerHTML = sub.join("");
        $("small").querySelectorAll("[data-id]").forEach(b => b.onclick = () => {
          small = b.dataset.id;
          const xs = list();
          if (!xs.includes(index)) index = xs[0] ?? 0;
          renderFilters(); render();
        });
      }
    }
    function render() {
      const xs = list();
      $("counter").textContent = xs.length ? `${xs.indexOf(index)+1} / ${xs.length}` : "这一类没有样本";
      if (!xs.length) return;
      if (!xs.includes(index)) index = xs[0];
      const c = CASES[index];
      $("verdict").textContent = c.verdict || "";
      $("listen").textContent = c.listen || "";
      $("linkline").textContent = (c.bucket || "") + (c.link ? " · " + c.link : "") + (c.dq != null ? " · 本条 ΔQ " + Number(c.dq).toFixed(4) : "");
      $("verdict_card").style.display = "";
      $("tags").innerHTML = (c.tags||[]).map(t => `<span class="badge">${t}</span>`).join("");
      $("ids").textContent = `${c.row_id}　${c.sample_id || ""}　${c.is_pos ? "正样本，应该写出指令" : "负样本，应该保持沉默"}`;
      $("texts").innerHTML = [
        `<b>唤醒词</b><div>${txt(c.wake_text)}</div>`,
        `<b>标准答案</b><div>${c.is_pos ? txt(c.reference) : "负样本无答案，应空"}</div>`,
        `<b>现网输出</b><div class="${c.current?"":"empty"}">${txt(c.current)}</div>`,
        `<b>加拒前输出</b><div>${txt(c.prev)}</div>`,
      ].join("");
      $("mix_cmd").src = c.mix_cmd || "";
      $("mix_wake").src = c.mix_wake || "";
      audios(c.cmd_tracks, "cmd_tracks");
      audios(c.wake_tracks, "wake_tracks");
      $("steps").innerHTML = c.steps.map(s => {
        const ps = (s.params||[]).map(p => `<b>${p[0]}</b><div>${p[1]}</div>`).join("");
        return `<div class="step ${s.state}"><b>${s.name}</b><div class="sub">${s.inn||""} → ${s.out||""}</div><div class="params">${ps}</div><div style="margin-top:6px">${s.detail||""}</div></div>`;
      }).join("");
      $("g3_pool").innerHTML = poolHtml(c.g3_pool, c.current, c.oracle);
      $("g1_pool").innerHTML = poolHtml(c.g1_pool, c.current, c.oracle);
      $("note").value = notes[c.row_id] || "";
      refreshNoteCount();
    }
    $("note").oninput = () => {
      notes[CASES[index].row_id] = $("note").value;
      localStorage.setItem(KEY, JSON.stringify(notes));
      $("saved").textContent = "备注已保存在本机浏览器";
    };
    $("prev").onclick = () => move(-1);
    $("next").onclick = () => move(1);
    $("search").oninput = () => { const xs = list(); if (xs.length && !xs.includes(index)) index = xs[0]; render(); };
    document.addEventListener("keydown", e => {
      if (["INPUT","TEXTAREA","SELECT"].includes(document.activeElement.tagName)) return;
      if (e.key === "ArrowLeft") move(-1);
      if (e.key === "ArrowRight") move(1);
      if (e.key === " ") {
        e.preventDefault();
        const a = $("mix_cmd");
        a.paused ? a.play() : a.pause();
      }
      const n = parseInt(e.key, 10);
      if (n >= 1 && n <= 6) {
        const nodes = document.querySelectorAll("#cmd_tracks audio");
        const a = nodes[n-1];
        if (a) { e.preventDefault(); a.paused ? a.play() : a.pause(); }
      }
    });
    renderFilters();
    render();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
