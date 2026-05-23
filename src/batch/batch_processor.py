from __future__ import annotations

import csv
import json
import math
import re
import shutil
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from src.speaker.speaker_suggestion import ROLE_A, ROLE_B, apply_speaker_decisions, suggest_speakers, suggested_b_ranges
from src.speaker.diarization import DiarizationConfig, diarize_and_assign_rows, replace_bilingual_segments

PipelineFactory = Callable[[], Any]
ProgressCallback = Callable[[int, int, "BatchItemResult"], None]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

EDGE_HOAI_MY_LABEL = "Edge - Nữ Việt Nam - Hoài My"
EDGE_NAM_MINH_LABEL = "Edge - Nam Việt Nam - Nam Minh"
FPT_BAN_MAI_LABEL = "FPT - Nữ Bắc - Ban Mai"
DEFAULT_RATE_VALUE = "+0%"
DEFAULT_FAST_RATE_VALUE = "+15%"

# Fallback values để batch vẫn chạy được nếu import voice_profiles lỗi.
VOICE_VALUE_FALLBACKS = {
    EDGE_HOAI_MY_LABEL: "vi-VN-HoaiMyNeural",
    EDGE_NAM_MINH_LABEL: "vi-VN-NamMinhNeural",
    "Edge - Nữ Việt Nam - Hoài My": "vi-VN-HoaiMyNeural",
    "Edge - Nam Việt Nam - Nam Minh": "vi-VN-NamMinhNeural",
    "Edge - Nữ Việt Nam - Hoài My": "vi-VN-HoaiMyNeural",
    FPT_BAN_MAI_LABEL: "fpt:banmai",
}

def make_batch_run_id(prefix: str = "batch") -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

def safe_name(name: str) -> str:
    keep = []
    for ch in str(name):
        if ch.isalnum() or ch in ("-", "_", ".", " "):
            keep.append(ch)
        else:
            keep.append("_")
    output = "".join(keep).strip().replace(" ", "_")
    return output or "video"

def is_video_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS

def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")

def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value

def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return default
        return result
    except Exception:
        return default

def _segment_id(seg: dict[str, Any], fallback: int) -> int:
    for key in ("segment_id", "id", "index"):
        try:
            value = int(seg.get(key))
            if value > 0:
                return value
        except Exception:
            pass
    return fallback

def _get_segment_text(seg: dict[str, Any]) -> str:
    for key in ("vi_text", "final_vi", "final_text", "translation", "text_vi", "target_text"):
        value = str(seg.get(key) or "").strip()
        if value:
            return value
    return ""

def _set_segment_text(seg: dict[str, Any], text: str) -> None:
    # Giữ đồng bộ các field mà render/editor hay đọc.
    seg["vi_text"] = text
    seg["final_vi"] = text
    seg["target_text"] = text

def _get_source_text(seg: dict[str, Any]) -> str:
    for key in ("source_text", "en_text", "original_text", "text"):
        value = str(seg.get(key) or "").strip()
        if value:
            return value
    return ""

def _is_fpt_voice_value(voice_value: str | None) -> bool:
    value = str(voice_value or "").strip().lower()
    return value.startswith("fpt:") or "fpt" in value or "banmai" in value or "leminh" in value

def _resolve_voice_value(label_or_value: str | None, fallback_label: str = EDGE_HOAI_MY_LABEL) -> str:
    raw = str(label_or_value or "").strip()
    if not raw:
        raw = fallback_label

    try:
        from src.tts.voice_profiles import get_voice_value  # type: ignore

        resolved = str(get_voice_value(raw) or "").strip()
        if resolved:
            return resolved
    except Exception:
        pass

    return VOICE_VALUE_FALLBACKS.get(raw, raw)

def _resolve_voice_label(label_or_value: str | None, fallback_label: str = EDGE_HOAI_MY_LABEL) -> str:
    raw = str(label_or_value or "").strip() or fallback_label
    try:
        from src.tts.voice_profiles import get_voice_label_from_value  # type: ignore

        value = _resolve_voice_value(raw, fallback_label)
        return str(get_voice_label_from_value(value) or raw)
    except Exception:
        return raw

def _rate_rank(rate_value: str) -> int:
    order = {"-10%": -10, "+0%": 0, "0%": 0, "+10%": 10, "+15%": 15, "+20%": 20}
    return order.get(str(rate_value or "").strip(), 0)

def _max_rate(a: str, b: str) -> str:
    return a if _rate_rank(a) >= _rate_rank(b) else b

def _auto_rate_for_segment(text: str, duration: float, base_rate: str, voice_value: str) -> str:
    if duration <= 0:
        return base_rate
    if _is_fpt_voice_value(voice_value):
        # FPT.AI đọc khá nhanh, tránh ép +15/+20 làm giọng gấp và dễ lỗi.
        return DEFAULT_RATE_VALUE

    cps = len(str(text or "")) / duration
    suggested = base_rate or DEFAULT_RATE_VALUE
    if cps > 21:
        suggested = _max_rate(suggested, "+20%")
    elif cps > 18:
        suggested = _max_rate(suggested, "+15%")
    elif cps > 14:
        suggested = _max_rate(suggested, "+10%")
    return suggested

def _split_text_light(text: str, max_chars: int = 220) -> list[str]:
    text = " ".join(str(text or "").split()).strip()
    if not text:
        return [""]
    if len(text) <= max_chars:
        return [text]

    try:
        from src.subtitle.segment_text_guard import auto_split_text  # type: ignore

        parts = [p.strip() for p in auto_split_text(text, max_chars=max_chars) if str(p).strip()]
        if parts:
            return parts
    except Exception:
        pass

    # Fallback: cắt theo dấu câu trước, sau đó theo từ.
    raw_parts = re.split(r"(?<=[.!?。！？;:])\s+", text)
    parts: list[str] = []
    current = ""
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if current and len(current) + 1 + len(part) > max_chars:
            parts.append(current.strip())
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        parts.append(current.strip())

    final_parts: list[str] = []
    for part in parts or [text]:
        if len(part) <= max_chars:
            final_parts.append(part)
            continue
        words = part.split()
        chunk = ""
        for word in words:
            if chunk and len(chunk) + 1 + len(word) > max_chars:
                final_parts.append(chunk.strip())
                chunk = word
            else:
                chunk = f"{chunk} {word}".strip()
        if chunk:
            final_parts.append(chunk.strip())
    return final_parts or [text]

def _split_source_text_to_count(text: str, count: int) -> list[str]:
    text = " ".join(str(text or "").split()).strip()
    if count <= 1:
        return [text]
    if not text:
        return [""] * count

    rough = max(40, int(len(text) / count) + 10)
    parts = _split_text_light(text, max_chars=rough)
    if len(parts) == count:
        return parts

    # Fallback chia theo số từ để khớp số mảnh tiếng Việt.
    words = text.split()
    if not words:
        return [text] + [""] * (count - 1)
    buckets: list[str] = []
    for idx in range(count):
        start = round(idx * len(words) / count)
        end = round((idx + 1) * len(words) / count)
        buckets.append(" ".join(words[start:end]).strip())
    return buckets

def _parse_segment_ranges(range_text: str | None) -> set[int]:
    ids: set[int] = set()
    text = str(range_text or "").strip()
    if not text:
        return ids
    for token in re.split(r"[,;\s]+", text):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            left, right = token.split("-", 1)
            try:
                a = int(left.strip())
                b = int(right.strip())
            except Exception:
                continue
            if a > b:
                a, b = b, a
            ids.update(range(a, b + 1))
        else:
            try:
                ids.add(int(token))
            except Exception:
                continue
    return ids

def _renumber_segments(segments: list[dict[str, Any]]) -> None:
    for idx, seg in enumerate(segments, start=1):
        seg["segment_id"] = idx
        seg["id"] = idx
        start = _safe_float(seg.get("start"), 0.0)
        end = _safe_float(seg.get("end"), start)
        seg["duration"] = max(0.01, round(end - start, 3))

def _auto_split_segments(
    segments: list[dict[str, Any]],
    *,
    max_duration_sec: float = 15.0,
    max_chars: int = 240,
) -> tuple[list[dict[str, Any]], int]:
    """Shared deterministic auto-split used by Batch.

    The actual split algorithm lives in src.subtitle.segment_text_guard so the
    Single tab and Batch tab never drift apart again.
    """
    before_by_id = {str(_segment_id(seg, idx)): len(_get_segment_text(seg)) for idx, seg in enumerate(segments, start=1)}
    try:
        from src.subtitle.segment_text_guard import auto_split_segments_for_tts, repair_tiny_tts_segments  # type: ignore

        new_segments = auto_split_segments_for_tts(
            segments,
            max_duration_sec=max_duration_sec,
            max_chars=max_chars,
            max_passes=4,
        )
        # Render thật cũng merge mẩu TTS quá ngắn; làm trước ở đây để preview == số file TTS.
        new_segments = repair_tiny_tts_segments(
            new_segments,
            min_duration_sec=1.0,
            min_chars=12,
            max_gap_sec=1.20,
            protect_voice_boundary=True,
            merge_semantic_continuations=False,
        )
    except Exception:
        # Safe fallback keeps batch usable if the subtitle helper cannot be imported.
        new_segments = []
        for idx, seg in enumerate(segments, start=1):
            start = _safe_float(seg.get("start"), 0.0)
            end = _safe_float(seg.get("end"), start)
            duration = max(0.01, end - start)
            text = _get_segment_text(seg)
            source = _get_source_text(seg)
            too_long = duration > max_duration_sec or len(text) > max_chars
            if not too_long or not text:
                new_segments.append(dict(seg))
                continue
            vi_parts = _split_text_light(text, max_chars=max_chars)
            if len(vi_parts) <= 1:
                new_segments.append(dict(seg))
                continue
            source_parts = _split_source_text_to_count(source, len(vi_parts))
            total_chars = max(1, sum(max(1, len(p)) for p in vi_parts))
            cursor = start
            for part_idx, part in enumerate(vi_parts):
                part_end = end if part_idx == len(vi_parts) - 1 else min(end, cursor + duration * (max(1, len(part)) / total_chars))
                child = dict(seg)
                child["start"] = round(cursor, 3)
                child["end"] = round(part_end, 3)
                child["duration"] = round(max(0.01, part_end - cursor), 3)
                child["source_text"] = source_parts[part_idx] if part_idx < len(source_parts) else source
                _set_segment_text(child, part)
                child["auto_split_from"] = _segment_id(seg, idx)
                child["auto_split_part"] = part_idx + 1
                child["auto_split_total"] = len(vi_parts)
                new_segments.append(child)
                cursor = part_end
        _renumber_segments(new_segments)
        try:
            from src.subtitle.segment_text_guard import repair_tiny_tts_segments  # type: ignore
            new_segments = repair_tiny_tts_segments(
                new_segments,
                min_duration_sec=1.0,
                min_chars=12,
                max_gap_sec=1.20,
                protect_voice_boundary=True,
                merge_semantic_continuations=False,
            )
        except Exception:
            pass

    split_sources = {
        str(seg.get("auto_split_from"))
        for seg in new_segments
        if seg.get("auto_split_from") not in (None, "") and str(seg.get("auto_split_from")) in before_by_id
    }
    _renumber_segments(new_segments)
    return new_segments, len(split_sources)

def _apply_batch_voice_and_rate(
    segments: list[dict[str, Any]],
    *,
    mode: str,
    speaker_mode: str,
    default_voice_label: str,
    speaker_b_voice_label: str,
    speaker_b_ranges: str | None,
    default_rate: str,
    auto_rate: bool = True,
) -> dict[str, Any]:
    voice_a_label = default_voice_label or EDGE_HOAI_MY_LABEL
    voice_b_label = speaker_b_voice_label or EDGE_NAM_MINH_LABEL

    if mode == "full_auto_fpt":
        voice_a_label = default_voice_label or FPT_BAN_MAI_LABEL
        voice_b_label = speaker_b_voice_label or FPT_BAN_MAI_LABEL
        default_rate = DEFAULT_RATE_VALUE

    voice_a_value = _resolve_voice_value(voice_a_label, EDGE_HOAI_MY_LABEL)
    voice_b_value = _resolve_voice_value(voice_b_label, EDGE_NAM_MINH_LABEL)
    voice_a_label = _resolve_voice_label(voice_a_label)
    voice_b_label = _resolve_voice_label(voice_b_label)
    b_ids = _parse_segment_ranges(speaker_b_ranges)

    # Phase 2.6: always attach rule-based speaker suggestions to preview rows.
    # This is local logic only, not a Gemini/ASR call.
    suggested_segments = suggest_speakers(segments)
    suggested_range_text = suggested_b_ranges(suggested_segments)
    speaker_mode = str(speaker_mode or "single")
    if speaker_mode in {"smart", "smart_speaker", "smart_confirmed"}:
        speaker_mode = "smart_confirm"

    assigned_a = 0
    assigned_b = 0
    kept = 0

    if speaker_mode == "smart_confirm":
        decided = apply_speaker_decisions(
            segments,
            voice_a_label=voice_a_label,
            voice_a_value=voice_a_value,
            voice_b_label=voice_b_label,
            voice_b_value=voice_b_value,
            speaker_b_ranges=speaker_b_ranges,
            use_suggestion_when_ranges_empty=True,
        )
        segments[:] = decided
        for seg in segments:
            if "Speaker B" in str(seg.get("speaker_role") or seg.get("final_speaker") or "") or "Khách" in str(seg.get("speaker_role") or ""):
                assigned_b += 1
            else:
                assigned_a += 1
    else:
        for idx, seg in enumerate(segments, start=1):
            suggestion = suggested_segments[idx - 1] if idx - 1 < len(suggested_segments) else {}
            seg["suggested_speaker"] = suggestion.get("suggested_speaker", "")
            seg["speaker_confidence"] = suggestion.get("speaker_confidence", "")
            seg["speaker_reason"] = suggestion.get("speaker_reason", "")
            seg["final_speaker"] = seg.get("speaker_role") or ""
            seg["speaker_locked"] = False

            seg_id = _segment_id(seg, idx)

            if speaker_mode in {"keep_default", "keep"}:
                # Vẫn chống việc full-auto Edge bị dính FPT mặc định từ JSON cũ.
                old_voice = str(seg.get("voice") or seg.get("tts_voice") or "").strip()
                old_label = str(seg.get("voice_label") or "").strip()
                old_is_fpt = _is_fpt_voice_value(old_voice) or _is_fpt_voice_value(old_label)
                if mode == "full_auto_edge" and old_is_fpt:
                    voice_value = voice_a_value
                    voice_label = voice_a_label
                    seg["voice"] = voice_value
                    seg["tts_voice"] = voice_value
                    seg["voice_label"] = voice_label
                    seg["speaker_role"] = "Batch Edge"
                    seg["final_speaker"] = seg["speaker_role"]
                    assigned_a += 1
                elif not old_voice:
                    voice_value = voice_a_value
                    voice_label = voice_a_label
                    seg["voice"] = voice_value
                    seg["tts_voice"] = voice_value
                    seg["voice_label"] = voice_label
                    seg["speaker_role"] = "Batch default"
                    seg["final_speaker"] = seg["speaker_role"]
                    assigned_a += 1
                else:
                    voice_value = old_voice
                    kept += 1
            elif speaker_mode in {"two_simple", "two", "two_speaker"}:
                # Có nhập range B thì dùng range; nếu để trống thì dùng rule đơn giản chẵn/lẻ.
                is_b = (seg_id in b_ids) if b_ids else (seg_id % 2 == 0)
                seg["speaker_locked"] = bool(b_ids)
                if is_b:
                    voice_value = voice_b_value
                    voice_label = voice_b_label
                    seg["speaker_role"] = ROLE_B
                    seg["final_speaker"] = ROLE_B
                    assigned_b += 1
                else:
                    voice_value = voice_a_value
                    voice_label = voice_a_label
                    seg["speaker_role"] = ROLE_A
                    seg["final_speaker"] = ROLE_A
                    assigned_a += 1
                seg["voice"] = voice_value
                seg["tts_voice"] = voice_value
                seg["voice_label"] = voice_label
                seg["voice_manual"] = True
            else:
                voice_value = voice_a_value
                voice_label = voice_a_label
                seg["voice"] = voice_value
                seg["tts_voice"] = voice_value
                seg["voice_label"] = voice_label
                seg["speaker_role"] = "Một người nói"
                seg["final_speaker"] = "Một người nói"
                seg["voice_manual"] = True
                assigned_a += 1

    for seg in segments:
        # Keep the pipeline's previous rate-fitting behavior unchanged.
        text = _get_segment_text(seg)
        duration = _safe_float(seg.get("duration"), _safe_float(seg.get("end"), 0) - _safe_float(seg.get("start"), 0))
        rate = _auto_rate_for_segment(text, duration, default_rate, str(seg.get("voice") or voice_a_value)) if auto_rate else default_rate
        seg["rate"] = rate
        seg["tts_rate"] = rate
        seg["rate_manual"] = auto_rate
        seg["batch_auto_fit"] = True

    return {
        "speaker_mode": speaker_mode,
        "voice_a_label": voice_a_label,
        "voice_a_value": voice_a_value,
        "voice_b_label": voice_b_label,
        "voice_b_value": voice_b_value,
        "speaker_b_ranges": speaker_b_ranges or "",
        "suggested_speaker_b_ranges": suggested_range_text,
        "assigned_a": assigned_a,
        "assigned_b": assigned_b,
        "kept": kept,
        "default_rate": default_rate,
        "auto_rate": auto_rate,
    }

def _load_bilingual(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Bilingual transcript phải là JSON object: {path}")
    if not isinstance(data.get("segments"), list):
        raise ValueError(f"Không tìm thấy field segments trong bilingual transcript: {path}")
    return data

def _save_bilingual(data: dict[str, Any], path: str | Path) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(data), f, ensure_ascii=False, indent=2)
    return str(out)

def _prepare_bilingual_for_batch(
    bilingual_path: str | Path,
    *,
    mode: str,
    default_voice_label: str,
    speaker_b_voice_label: str,
    speaker_mode: str,
    speaker_b_ranges: str | None,
    default_rate: str,
    auto_split: bool,
    auto_rate: bool,
    max_segment_duration_sec: float,
    max_segment_chars: int,
) -> dict[str, Any]:
    data = _load_bilingual(bilingual_path)
    original_segments = [dict(s) for s in data.get("segments", []) if isinstance(s, dict)]

    if auto_split:
        segments, split_count = _auto_split_segments(
            original_segments,
            max_duration_sec=max_segment_duration_sec,
            max_chars=max_segment_chars,
        )
    else:
        segments, split_count = original_segments, 0
        _renumber_segments(segments)

    voice_report = _apply_batch_voice_and_rate(
        segments,
        mode=mode,
        speaker_mode=speaker_mode,
        default_voice_label=default_voice_label,
        speaker_b_voice_label=speaker_b_voice_label,
        speaker_b_ranges=speaker_b_ranges,
        default_rate=default_rate,
        auto_rate=auto_rate,
    )

    data["segments"] = segments
    data["batch_auto"] = {
        "enabled": True,
        "mode": mode,
        "created_at": _now_iso(),
        "auto_split": auto_split,
        "auto_split_source_segments": split_count,
        "auto_fit_timestamp": True,
        "max_segment_duration_sec": max_segment_duration_sec,
        "max_segment_chars": max_segment_chars,
        **voice_report,
    }

    in_path = Path(bilingual_path)
    out_path = in_path.with_name(f"{in_path.stem}_batch_auto.json")
    _save_bilingual(data, out_path)

    return {
        "edited_bilingual_path": str(out_path),
        "segment_count_before": len(original_segments),
        "segment_count_after": len(segments),
        "auto_split_source_segments": split_count,
        "voice_report": voice_report,
    }

def _preview_text(seg: dict[str, Any], keys: Iterable[str]) -> str:
    for key in keys:
        value = seg.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""

def _collect_segment_preview_rows(
    bilingual_data: dict[str, Any],
    *,
    max_rows: int = 200,
) -> tuple[list[dict[str, Any]], int]:
    segments = bilingual_data.get("segments") or []
    if not isinstance(segments, list):
        return [], 0

    rows: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments, start=1):
        if not isinstance(seg, dict):
            continue
        start = _safe_float(seg.get("start"), 0.0)
        end = _safe_float(seg.get("end"), start)
        duration = max(0.0, end - start)
        rows.append(
            {
                "id": idx,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(duration, 3),
                "speaker_role": _preview_text(seg, ("speaker_role", "final_speaker", "speaker", "role")),
                "suggested_speaker": _preview_text(seg, ("suggested_speaker",)),
                "speaker_confidence": seg.get("speaker_confidence", ""),
                "speaker_reason": _preview_text(seg, ("speaker_reason",)),
                "speaker_locked": bool(seg.get("speaker_locked", False)),
                "voice_label": _preview_text(seg, ("voice_label", "voice", "tts_voice")),
                "rate": _preview_text(seg, ("rate", "tts_rate", "speed")),
                "source_text": _preview_text(seg, ("source_text", "en_text", "original_text", "text")),
                "vi_text": _preview_text(seg, ("vi_text", "final_vi", "final_text", "translation", "target_text")),
            }
        )

    return rows[:max_rows], len(rows)

def _write_segment_preview_files(
    bilingual_path: str | Path,
    output_dir: str | Path,
    *,
    max_rows: int = 200,
) -> dict[str, Any]:
    """Xuất preview nhẹ cho batch: không gọi TTS/render, chỉ đọc bilingual JSON đã auto-edit."""
    src = Path(bilingual_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = _load_bilingual(src)
    rows, total_segments = _collect_segment_preview_rows(data, max_rows=max_rows)

    payload = {
        "source_bilingual_path": str(src),
        "total_segments": total_segments,
        "preview_rows_limit": max_rows,
        "is_truncated": total_segments > len(rows),
        "preview_rows": rows,
    }
    json_path = out_dir / "segment_preview.json"
    csv_path = out_dir / "segment_preview.csv"
    json_path.write_text(json.dumps(_to_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = [
        "id", "start", "end", "duration", "speaker_role", "suggested_speaker",
        "speaker_confidence", "speaker_reason", "speaker_locked", "voice_label", "rate",
        "source_text", "vi_text",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    return {
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "total_segments": total_segments,
        "rows": rows,
    }

@dataclass
class BatchItemResult:
    index: int
    input_path: str
    video_name: str
    mode: str = "full_auto_edge"
    status: str = "pending"
    started_at: str = ""
    finished_at: str = ""
    elapsed_sec: float = 0.0
    error: str = ""
    traceback: str = ""
    output_dir: str = ""
    archive_path: str = ""
    prepare_result: Dict[str, Any] = field(default_factory=dict)
    render_result: Dict[str, Any] = field(default_factory=dict)
    report_path: str = ""
    bilingual_path: str = ""
    edited_bilingual_path: str = ""
    preview_json_path: str = ""
    preview_csv_path: str = ""
    preview_total_segments: int = 0
    preview_rows: List[Dict[str, Any]] = field(default_factory=list)
    suggested_speaker_b_ranges: str = ""
    final_video_path: str = ""
    segment_count_before: int = 0
    segment_count_after: int = 0
    auto_split_source_segments: int = 0
    tts_provider: str = ""
    voice_mode: str = ""

class BatchProcessor:
    """Batch runner cho VideoLocalizationPipeline.

    Giai đoạn 2:
    - prepare_only: chỉ ASR + Gemini, không render, không auto split/fit.
    - prepare_preview: ASR + Gemini + auto split/fit + xuất preview, không render.
    - full_auto_edge: ASR + Gemini + auto split/fit + render bằng Edge mặc định.
    - full_auto_fpt: ASR + Gemini + auto split/fit + render bằng FPT, có cảnh báo ở UI.
    """

    def __init__(
        self,
        project_root: str | Path,
        pipeline_factory: PipelineFactory,
        output_root: str | Path | None = None,
    ) -> None:
        self.project_root = Path(project_root)
        self.pipeline_factory = pipeline_factory
        self.output_root = Path(output_root) if output_root else self.project_root / "data" / "output" / "batch_runs"
        self.output_root.mkdir(parents=True, exist_ok=True)

    def _safe_read_json(self, path: str | Path) -> Dict[str, Any]:
        p = Path(path)
        if not p.exists():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _load_item_report(self, item_dir: str | Path) -> Dict[str, Any]:
        item_dir = Path(item_dir)
        direct = item_dir / "batch_item_report.json"
        if direct.exists():
            return self._safe_read_json(direct)
        candidates = sorted(item_dir.glob("**/batch_item_report.json"))
        return self._safe_read_json(candidates[0]) if candidates else {}

    def _extract_bilingual_path_from_report(self, report: Dict[str, Any]) -> Optional[str]:
        if not isinstance(report, dict):
            return None
        for key in ("bilingual_path", "prepared_bilingual_path", "preview_bilingual_path", "edited_bilingual_path"):
            value = report.get(key)
            if value and Path(str(value)).exists():
                return str(value)
        result = report.get("prepare_result") or report.get("prepare") or {}
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except Exception:
                result = {}
        if isinstance(result, dict):
            for key in ("bilingual_transcript_path", "bilingual_path", "output_bilingual_path", "bilingual_json_path"):
                value = result.get(key)
                if value and Path(str(value)).exists():
                    return str(value)
            artifacts = result.get("artifacts")
            if isinstance(artifacts, dict):
                for key in ("bilingual", "bilingual_path", "edited_bilingual_path"):
                    value = artifacts.get(key)
                    if value and Path(str(value)).exists():
                        return str(value)
        return None

    def _extract_final_video_from_report(self, report: Dict[str, Any]) -> Optional[str]:
        if not isinstance(report, dict):
            return None
        for key in ("final_video_path", "rendered_video_path", "output_video"):
            value = report.get(key)
            if value and Path(str(value)).exists():
                return str(value)
        result = report.get("render_result") or report.get("render") or {}
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except Exception:
                result = {}
        if isinstance(result, dict):
            for key in ("final_video_path", "output_video_path", "dubbed_video_path", "video_path", "rendered_video_path"):
                value = result.get(key)
                if value and Path(str(value)).exists():
                    return str(value)
        return None

    def run(
        self,
        input_paths: Iterable[str | Path],
        run_id: str | None = None,
        stop_on_error: bool = False,
        progress_callback: ProgressCallback | None = None,
        mode: str = "full_auto_edge",
        # Full-auto batch config
        default_voice_label: str = EDGE_HOAI_MY_LABEL,
        speaker_b_voice_label: str = EDGE_NAM_MINH_LABEL,
        speaker_mode: str = "smart_confirm",
        speaker_b_ranges: str | None = None,
        default_rate: str = DEFAULT_FAST_RATE_VALUE,
        auto_split: bool = True,
        auto_rate: bool = True,
        max_segment_duration_sec: float = 15.0,
        max_segment_chars: int = 240,
        use_subtitles: bool = True,
        audio_mode: str = "replace",
        original_volume_db: float = -18.0,
        resume: bool = True,
        force_prepare: bool = False,
        force_render: bool = False,
    ) -> Dict[str, Any]:
        normalized_inputs = [Path(p) for p in input_paths]
        if not normalized_inputs:
            raise ValueError("BatchProcessor.run cần ít nhất 1 video input.")

        mode = str(mode or "full_auto_edge").strip()
        allowed_modes = {"prepare_only", "prepare_preview", "full_auto_edge", "full_auto_fpt", "dry_run", "full_auto_render"}
        if mode not in allowed_modes:
            raise ValueError(f"Mode batch không hợp lệ: {mode}")
        if mode == "full_auto_render":
            # Tương thích với bản cũ, nhưng chuyển mặc định sang Edge để tránh FPT.AI quota.
            mode = "full_auto_edge"

        run_id = run_id or make_batch_run_id()
        run_dir = self.output_root / safe_name(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        results: List[BatchItemResult] = []
        total = len(normalized_inputs)

        for idx, input_path in enumerate(normalized_inputs, start=1):
            item = BatchItemResult(
                index=idx,
                input_path=str(input_path),
                video_name=input_path.name,
                mode=mode,
                started_at=_now_iso(),
                voice_mode=speaker_mode,
                tts_provider="FPT.AI" if mode == "full_auto_fpt" else "Edge" if mode == "full_auto_edge" else "none",
            )
            start_time = time.time()

            try:
                if not input_path.exists():
                    raise FileNotFoundError(f"Không tìm thấy input: {input_path}")
                if not is_video_file(input_path):
                    raise ValueError(f"Input không phải video hợp lệ: {input_path}")

                item_dir = run_dir / f"{idx:03d}_{safe_name(input_path.stem)}"
                item_dir.mkdir(parents=True, exist_ok=True)
                item.output_dir = str(item_dir)

                if mode == "dry_run":
                    item.status = "success"
                    self._write_item_report(item)
                else:
                    pipeline = None
                    cached_report = self._load_item_report(item_dir) if resume and not force_prepare else {}
                    cached_bilingual = self._extract_bilingual_path_from_report(cached_report)
                    if cached_bilingual:
                        prepare_result = cached_report.get("prepare_result") or {"bilingual_path": cached_bilingual, "cache_hit": True}
                        item.prepare_result = _to_jsonable(prepare_result)
                        item.notes.append("resume: reused cached transcript/translation; Gemini was not called again")
                    else:
                        pipeline = self.pipeline_factory()
                        prepare_result = pipeline.prepare_translation(str(input_path))
                        item.prepare_result = _to_jsonable(prepare_result)
                        cached_bilingual = prepare_result.get("bilingual_transcript_path") or prepare_result.get("bilingual_path")
                        if not cached_bilingual:
                            raise RuntimeError("prepare_translation không trả về bilingual_transcript_path/bilingual_path.")
                    item.bilingual_path = str(cached_bilingual)

                    if mode == "prepare_only":
                        self._copy_outputs(item_dir, prepare_result)
                        item.status = "success"
                    else:
                        # Auto split segment dài + auto fit rate + ép voice theo mode trước khi preview/render.
                        # prepare_preview dùng cấu hình Edge vì đây là đường render an toàn mặc định.
                        edit_mode = "full_auto_fpt" if mode == "full_auto_fpt" else "full_auto_edge"
                        prepared = _prepare_bilingual_for_batch(
                            str(cached_bilingual),
                            mode=edit_mode,
                            default_voice_label=default_voice_label,
                            speaker_b_voice_label=speaker_b_voice_label,
                            speaker_mode=speaker_mode,
                            speaker_b_ranges=speaker_b_ranges,
                            default_rate=DEFAULT_RATE_VALUE if mode == "full_auto_fpt" else default_rate,
                            auto_split=auto_split,
                            auto_rate=auto_rate,
                            max_segment_duration_sec=max_segment_duration_sec,
                            max_segment_chars=max_segment_chars,
                        )
                        item.edited_bilingual_path = prepared["edited_bilingual_path"]
                        item.segment_count_before = int(prepared.get("segment_count_before", 0))
                        item.segment_count_after = int(prepared.get("segment_count_after", 0))
                        item.auto_split_source_segments = int(prepared.get("auto_split_source_segments", 0))

                        preview = _write_segment_preview_files(item.edited_bilingual_path, item_dir, max_rows=200)
                        item.preview_json_path = str(preview.get("json_path") or "")
                        item.preview_csv_path = str(preview.get("csv_path") or "")
                        item.preview_total_segments = int(preview.get("total_segments") or 0)
                        item.preview_rows = list(preview.get("rows") or [])
                        item.suggested_speaker_b_ranges = str(prepared.get("voice_config", {}).get("suggested_speaker_b_ranges") or "")

                        self._copy_outputs(item_dir, prepare_result)
                        self._copy_outputs(item_dir, {"edited_bilingual_path": item.edited_bilingual_path})
                        self._copy_outputs(item_dir, {"preview_json_path": item.preview_json_path, "preview_csv_path": item.preview_csv_path})

                        if mode == "prepare_preview":
                            item.status = "success"
                        else:
                            cached_final = None if force_render else self._extract_final_video_from_report(cached_report)
                            if cached_final:
                                item.render_result = cached_report.get("render_result") or {"final_video_path": cached_final, "cache_hit": True}
                                item.final_video_path = cached_final
                                item.notes.append("resume: final video already exists; render was skipped")
                            else:
                                if pipeline is None:
                                    pipeline = self.pipeline_factory()
                                render_result = pipeline.render_from_bilingual(
                                    bilingual_path=str(item.edited_bilingual_path),
                                    clear_tts_cache=True,
                                    audio_mode=audio_mode,
                                    burn_subtitle=use_subtitles,
                                    original_audio_volume_db=original_volume_db,
                                )
                                item.render_result = _to_jsonable(render_result)
                                item.final_video_path = self._require_final_video_path(item.render_result)
                                self._copy_outputs(item_dir, item.render_result)
                            item.status = "success"

                    item.report_path = self._write_item_report(item)
                    item.archive_path = self._make_archive(item_dir)

            except Exception as exc:
                item.status = "failed"
                item.error = str(exc)
                item.traceback = traceback.format_exc()
                if item.output_dir:
                    item.report_path = self._write_item_report(item)
                if stop_on_error:
                    item.finished_at = _now_iso()
                    item.elapsed_sec = round(time.time() - start_time, 2)
                    results.append(item)
                    if progress_callback:
                        progress_callback(idx, total, item)
                    break

            item.finished_at = _now_iso()
            item.elapsed_sec = round(time.time() - start_time, 2)
            results.append(item)

            if progress_callback:
                progress_callback(idx, total, item)

        summary = self._write_summary(run_dir, run_id, mode, results)
        return summary

    def get_run_dir(self, run_id: str) -> Path:
        return self.output_root / safe_name(run_id)

    def load_summary(self, run_id: str) -> Dict[str, Any]:
        return self._safe_read_json(self.get_run_dir(run_id) / "summary.json")

    def apply_diarization_to_prepared_item(
        self,
        item: BatchItemResult,
        *,
        role_voice_map: Dict[str, str],
        config: DiarizationConfig | None = None,
    ) -> Dict[str, Any]:
        """Run Phase 3 diarization on a prepared item and write it back to cache.

        This does not call ASR/Gemini again. It only reads the prepared bilingual
        JSON, listens to the original source video locally, assigns voices, and
        optionally splits mixed-speaker segments.
        """
        if not item.bilingual_json_path:
            raise RuntimeError("Item chưa có bilingual_json_path. Hãy Prepare/Preview trước.")
        bilingual_path = Path(item.bilingual_json_path)
        if not bilingual_path.exists():
            raise FileNotFoundError(f"Không tìm thấy bilingual JSON: {bilingual_path}")
        source_path = Path(item.source_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Không tìm thấy video nguồn: {source_path}")

        data = self._load_bilingual(bilingual_path)
        rows = self._collect_segment_preview_rows(data)
        result = diarize_and_assign_rows(
            source_path,
            rows,
            role_voice_map=role_voice_map,
            voice_value_lookup=_resolve_voice_value,
            config=config or DiarizationConfig(),
        )
        if result.error:
            raise RuntimeError(result.error)

        data = replace_bilingual_segments(data, result.rows)
        meta = data.setdefault("metadata", {}) if isinstance(data, dict) else {}
        if isinstance(meta, dict):
            meta["phase3_diarization"] = {
                "engine_used": result.engine_used,
                "segment_count_before": result.segment_count_before,
                "segment_count_after": result.segment_count_after,
                "split_segments": result.split_segments,
                "speaker_ranges": result.speaker_ranges,
                "warning": result.warning,
            }
        self._save_bilingual(data, bilingual_path)

        preview_rows = self._collect_segment_preview_rows(data)
        preview_path = self._write_json(self.preview_dir / f"{item.item_id}_preview.json", preview_rows)
        item.preview_rows = preview_rows
        item.preview_json_path = str(preview_path)
        item.after_segments = len(preview_rows)
        item.status = "success"
        item.stage = "diarized"
        item.error = None
        item.suggested_speaker_b_ranges = result.speaker_ranges.get("Khách mời / Speaker B", "")
        item.meta["phase3_diarization"] = {
            "engine_used": result.engine_used,
            "segment_count_before": result.segment_count_before,
            "segment_count_after": result.segment_count_after,
            "split_segments": result.split_segments,
            "speaker_ranges": result.speaker_ranges,
            "warning": result.warning,
        }
        self._upsert_item(item)
        self.save_state()
        return item.meta["phase3_diarization"]

    def render_prepared_item(
        self,
        run_id: str,
        item_index: int,
        *,
        default_voice_label: str = EDGE_HOAI_MY_LABEL,
        speaker_b_voice_label: str = EDGE_NAM_MINH_LABEL,
        speaker_mode: str = "smart_confirm",
        speaker_b_ranges: str | None = None,
        default_rate: str = DEFAULT_FAST_RATE_VALUE,
        auto_split: bool = True,
        auto_rate: bool = True,
        max_segment_duration_sec: float = 15.0,
        max_segment_chars: int = 240,
        use_subtitles: bool = True,
        audio_mode: str = "replace",
        original_volume_db: float = -18.0,
        tts_provider: str = "edge",
        force_prepare: bool = False,
        force_render: bool = False,
    ) -> Dict[str, Any]:
        """Render one prepared item from cached transcript/translation.

        Prepare/Preview calls Gemini once. This method only rebuilds the edited bilingual JSON
        from cache with the current per-video UI settings, then renders or retries that item.
        """
        summary = self.load_summary(run_id)
        rows = summary.get("items") if isinstance(summary, dict) else []
        if not rows:
            raise FileNotFoundError(f"No prepared summary found for batch run: {run_id}")
        if item_index < 0 or item_index >= len(rows):
            raise IndexError(f"item_index out of range: {item_index}")

        row = rows[item_index]
        item_dir = Path(row.get("output_dir") or "")
        if not item_dir.exists():
            report_path = row.get("report_path")
            item_dir = Path(report_path).parent if report_path else self.get_run_dir(run_id) / f"{item_index + 1:03d}_{safe_name(row.get('video_name') or 'video')}"
        report = self._load_item_report(item_dir)
        source_video = row.get("source_path") or report.get("source_path") or row.get("input_path") or report.get("input_path")
        if not source_video or not Path(str(source_video)).exists():
            raise FileNotFoundError(f"Cannot find source video for item {item_index + 1}")

        cached_bilingual = None if force_prepare else self._extract_bilingual_path_from_report(report)
        if not cached_bilingual:
            raise FileNotFoundError("No prepared bilingual JSON found. Run Batch Prepare/Preview before rendering this item.")

        edit_mode = "full_auto_fpt" if str(tts_provider).lower().startswith("fpt") else "full_auto_edge"
        prepared = _prepare_bilingual_for_batch(
            str(cached_bilingual),
            mode=edit_mode,
            default_voice_label=default_voice_label,
            speaker_b_voice_label=speaker_b_voice_label,
            speaker_mode=speaker_mode,
            speaker_b_ranges=speaker_b_ranges,
            default_rate=DEFAULT_RATE_VALUE if edit_mode == "full_auto_fpt" else default_rate,
            auto_split=auto_split,
            auto_rate=auto_rate,
            max_segment_duration_sec=max_segment_duration_sec,
            max_segment_chars=max_segment_chars,
        )
        edited_path = prepared["edited_bilingual_path"]
        preview = _write_segment_preview_files(edited_path, item_dir, max_rows=200)

        notes = list(report.get("notes") or []) if isinstance(report.get("notes"), list) else []
        cache_note = "resume: reused cached transcript/translation; Gemini was not called again"
        if cache_note not in notes:
            notes.append(cache_note)

        cached_final = None if force_render else self._extract_final_video_from_report(report)
        if cached_final:
            render_result = report.get("render_result") or {"final_video_path": cached_final, "cache_hit": True}
            final_video = cached_final
            render_note = "resume: final video already exists; render was skipped"
            if render_note not in notes:
                notes.append(render_note)
        else:
            pipeline = self.pipeline_factory()
            render_result = pipeline.render_from_bilingual(
                bilingual_path=str(edited_path),
                clear_tts_cache=True,
                audio_mode=audio_mode,
                burn_subtitle=use_subtitles,
                original_audio_volume_db=original_volume_db,
            )
            render_result = _to_jsonable(render_result)
            final_video = self._require_final_video_path(render_result)

        updated = dict(report)
        updated.update(
            {
                "index": item_index + 1,
                "input_path": str(source_video),
                "source_path": str(source_video),
                "video_name": row.get("video_name") or Path(str(source_video)).name,
                "mode": "render_from_preview",
                "status": "success",
                "stage": "rendered" if final_video else "render_attempted",
                "edited_bilingual_path": str(edited_path),
                "bilingual_path": str(cached_bilingual),
                "preview_json_path": str(preview.get("json_path") or ""),
                "preview_csv_path": str(preview.get("csv_path") or ""),
                "preview_total_segments": int(preview.get("total_segments") or 0),
                "preview_rows": list(preview.get("rows") or []),
                "suggested_speaker_b_ranges": str(prepared.get("voice_config", {}).get("suggested_speaker_b_ranges") or ""),
                "segment_count_before": int(prepared.get("segment_count_before", 0)),
                "segment_count_after": int(prepared.get("segment_count_after", 0)),
                "auto_split_source_segments": int(prepared.get("auto_split_source_segments", 0)),
                "render_result": render_result,
                "final_video_path": final_video,
                "notes": notes,
                "finished_at": _now_iso(),
            }
        )
        report_path = item_dir / "batch_item_report.json"
        updated["report_path"] = str(report_path)
        report_path.write_text(json.dumps(_to_jsonable(updated), ensure_ascii=False, indent=2), encoding="utf-8")
        self._copy_outputs(item_dir, {"edited_bilingual_path": str(edited_path)})
        self._copy_outputs(item_dir, {"preview_json_path": updated["preview_json_path"], "preview_csv_path": updated["preview_csv_path"]})
        if render_result:
            self._copy_outputs(item_dir, render_result)

        rows[item_index].update(updated)
        summary["items"] = rows
        success_n = sum(1 for r in rows if r.get("status") == "success")
        failed_n = sum(1 for r in rows if r.get("status") == "failed")
        summary["success"] = success_n
        summary["failed"] = failed_n
        summary["success_count"] = success_n
        summary["failed_count"] = failed_n
        summary["final_video_count"] = sum(
            1 for r in rows if r.get("final_video_path") and Path(str(r.get("final_video_path"))).is_file()
        )
        summary["finished_at"] = _now_iso()
        run_dir = self.get_run_dir(run_id)
        (run_dir / "summary.json").write_text(json.dumps(_to_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            self._write_summary_csv(run_dir / "summary.csv", [BatchItemResult(**{k: v for k, v in r.items() if k in BatchItemResult.__dataclass_fields__}) for r in rows])
        except Exception:
            pass
        return updated

    def render_prepared_batch(
        self,
        run_id: str,
        *,
        item_settings: Optional[Dict[int, Dict[str, Any]]] = None,
        default_settings: Optional[Dict[str, Any]] = None,
        stop_on_error: bool = False,
    ) -> List[Dict[str, Any]]:
        summary = self.load_summary(run_id)
        rows = summary.get("items") if isinstance(summary, dict) else []
        item_settings = item_settings or {}
        default_settings = default_settings or {}
        outputs: List[Dict[str, Any]] = []
        for idx, _ in enumerate(rows):
            settings = dict(default_settings)
            settings.update(item_settings.get(idx, {}))
            try:
                outputs.append(self.render_prepared_item(run_id, idx, **settings))
            except Exception as exc:
                error = {"status": "failed", "index": idx + 1, "error": str(exc), "finished_at": _now_iso()}
                outputs.append(error)
                try:
                    rows[idx].update(error)
                    success_n = sum(1 for r in rows if r.get("status") == "success")
                    failed_n = sum(1 for r in rows if r.get("status") == "failed")
                    summary["items"] = rows
                    summary["success"] = success_n
                    summary["failed"] = failed_n
                    summary["success_count"] = success_n
                    summary["failed_count"] = failed_n
                    summary["final_video_count"] = sum(
                        1 for r in rows if r.get("final_video_path") and Path(str(r.get("final_video_path"))).is_file()
                    )
                    summary["finished_at"] = _now_iso()
                    run_dir = self.get_run_dir(run_id)
                    (run_dir / "summary.json").write_text(json.dumps(_to_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception:
                    pass
                if stop_on_error:
                    raise
        return outputs

    def _require_final_video_path(self, render_result: Any) -> str:
        final_video = self._extract_final_video_path(_to_jsonable(render_result))
        if final_video and Path(final_video).is_file():
            return final_video

        keys = list(render_result.keys()) if isinstance(render_result, dict) else type(render_result).__name__
        raise RuntimeError(
            "Render chạy xong nhưng không tìm thấy file video final. "
            f"final_video_path={final_video!r}; render_result_keys={keys!r}"
        )

    def _extract_final_video_path(self, render_result: Dict[str, Any] | str | Path | None) -> str:
        if render_result is None:
            return ""
        if isinstance(render_result, (str, Path)):
            value = str(render_result)
            return value if value and Path(value).is_file() else ""
        if not isinstance(render_result, dict):
            return ""
        for key in (
            "final_video_path",
            "output_video_path",
            "dubbed_video_path",
            "video_path",
            "rendered_video_path",
            "output_path",
        ):
            value = render_result.get(key)
            if value and Path(str(value)).is_file():
                return str(value)
        # fallback: tìm file mp4 đầu tiên trong dict lồng nhau
        for value in self._iter_values(render_result):
            try:
                p = Path(str(value))
                if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"} and p.is_file():
                    return str(p)
            except Exception:
                continue
        return ""

    def _iter_values(self, obj: Any) -> Iterable[Any]:
        if isinstance(obj, dict):
            for v in obj.values():
                yield from self._iter_values(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from self._iter_values(v)
        else:
            yield obj

    def _copy_outputs(self, item_dir: Path, result: Dict[str, Any]) -> None:
        copied_dir = item_dir / "outputs"
        copied_dir.mkdir(parents=True, exist_ok=True)

        candidates: list[Path] = []
        for value in self._iter_values(result):
            if not value:
                continue
            try:
                p = Path(str(value))
            except Exception:
                continue
            if p.exists() and p.is_file():
                candidates.append(p)

        seen: set[str] = set()
        for src in candidates:
            key = str(src.resolve())
            if key in seen:
                continue
            seen.add(key)
            dst = copied_dir / src.name
            try:
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
            except Exception:
                # Copy output không được làm fail toàn bộ video.
                pass

    def _write_item_report(self, item: BatchItemResult) -> str:
        item_dir = Path(item.output_dir) if item.output_dir else None
        if not item_dir:
            return ""
        item_dir.mkdir(parents=True, exist_ok=True)
        report_path = item_dir / "batch_item_report.json"
        report = asdict(item)
        report["written_at"] = _now_iso()
        report_path.write_text(json.dumps(_to_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
        return str(report_path)

    def _make_archive(self, item_dir: Path) -> str:
        archive_base = item_dir.with_suffix("")
        archive_path = shutil.make_archive(str(archive_base), "zip", root_dir=item_dir)
        return archive_path

    def _write_summary(
        self,
        run_dir: Path,
        run_id: str,
        mode: str,
        results: Sequence[BatchItemResult],
    ) -> Dict[str, Any]:
        items = [asdict(r) for r in results]
        success = sum(1 for r in results if r.status == "success")
        failed = sum(1 for r in results if r.status == "failed")
        final_video_count = sum(1 for r in results if r.final_video_path and Path(r.final_video_path).is_file())

        summary: Dict[str, Any] = {
            "run_id": run_id,
            "mode": mode,
            "run_dir": str(run_dir),
            "created_at": _now_iso(),
            "total": len(results),
            "success": success,
            "failed": failed,
            "success_count": success,
            "failed_count": failed,
            "final_video_count": final_video_count,
            "items": items,
        }

        json_path = run_dir / "summary.json"
        json_path.write_text(json.dumps(_to_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")

        csv_path = run_dir / "summary.csv"
        fieldnames = [
            "index",
            "status",
            "mode",
            "video_name",
            "input_path",
            "elapsed_sec",
            "segment_count_before",
            "segment_count_after",
            "auto_split_source_segments",
            "preview_total_segments",
            "preview_json_path",
            "preview_csv_path",
            "tts_provider",
            "voice_mode",
            "final_video_path",
            "archive_path",
            "report_path",
            "error",
        ]
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for item in items:
                writer.writerow({k: item.get(k, "") for k in fieldnames})

        summary["summary_json_path"] = str(json_path)
        summary["summary_csv_path"] = str(csv_path)
        return summary