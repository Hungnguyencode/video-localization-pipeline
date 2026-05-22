from __future__ import annotations

import re
from copy import deepcopy
from typing import Any, Dict, List, Sequence

_TEXT_KEYS = ("vi_text", "final_vi", "final_text", "target_text", "text_vi", "translation", "text")
_VOICE_KEYS = (
    "speaker",
    "voice",
    "voice_key",
    "voice_label",
    "voice_provider",
    "provider",
    "rate",
    "volume",
)

_DANGLING_END_RE = re.compile(
    r"(?:\b(?:và|hoặc|nhưng|rằng|là|của|cho|với|từ|để|trong|vào|ở|một|có thể là|bao gồm cả)\b)\s*[.!?…]*$",
    re.IGNORECASE,
)
_VI_LOWER_FIRST_CHARS = "a-zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"

# Không dùng re.IGNORECASE ở đây.
# Nếu dùng IGNORECASE, mọi segment bắt đầu bằng chữ đều bị coi là câu nối tiếp,
# dẫn tới merge toàn bộ video thành 1 segment rất dài.
_CONTINUATION_START_RE = re.compile(
    r"^\s*[\"'“”‘’()\[\]]*"
    rf"(?:[{_VI_LOWER_FIRST_CHARS}]|(?:trong|đến|từ|các|những|một|về|với|cho|của|ở|vào|tuần|tháng|sân bay|thời gian|tác động|hoạt động|hy vọng|lo ngại|khi|nếu|vì vậy|do đó)\b)"
)
_TERMINAL_RE = re.compile(r"[.!?…]+$")


def auto_split_text(text: str, max_chars: int = 220) -> List[str]:
    """Tách text dài theo dấu câu trước, rồi mới tách theo khoảng trắng."""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentence_parts = re.split(r"(?<=[,.!?;:。！？])\s+", text)
    chunks: List[str] = []
    current = ""

    def push_current() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for part in sentence_parts:
        part = part.strip()
        if not part:
            continue

        if len(part) > max_chars:
            push_current()
            words = part.split()
            tmp = ""
            for word in words:
                candidate = f"{tmp} {word}".strip()
                if len(candidate) <= max_chars or not tmp:
                    tmp = candidate
                else:
                    chunks.append(tmp.strip())
                    tmp = word
            if tmp.strip():
                chunks.append(tmp.strip())
            continue

        candidate = f"{current} {part}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            push_current()
            current = part

    push_current()
    return chunks or [text]



def _split_text_suggestion(text: str) -> tuple[str, str]:
    """Split one long text fragment near the middle, preferring sentence/phrase boundaries."""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return "", ""

    mid = len(text) // 2
    candidates = [m.end() for m in re.finditer(r"[.!?;:。！？]\s+", text)]
    if candidates:
        cut = min(candidates, key=lambda pos: abs(pos - mid))
        return text[:cut].strip(), text[cut:].strip()

    left_space = text.rfind(" ", 0, mid)
    right_space = text.find(" ", mid)
    if left_space <= 0 and right_space <= 0:
        cut = mid
    elif left_space <= 0:
        cut = right_space
    elif right_space <= 0:
        cut = left_space
    else:
        cut = left_space if (mid - left_space) <= (right_space - mid) else right_space

    return text[:cut].strip(), text[cut:].strip()




def _split_plain_text_to_count(text: str, count: int) -> List[str]:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if count <= 1:
        return [text]
    if not text:
        return [""] * count

    rough_len = max(35, int(len(text) / count) + 12)
    parts = [p.strip() for p in auto_split_text(text, max_chars=rough_len) if p.strip()]
    if len(parts) == count:
        return parts

    words = text.split()
    if not words:
        return [text] + [""] * (count - 1)
    buckets: List[str] = []
    for idx in range(count):
        start = round(idx * len(words) / count)
        end = round((idx + 1) * len(words) / count)
        buckets.append(" ".join(words[start:end]).strip())
    return buckets


def _get_plain_source_text(seg: Dict[str, Any]) -> str:
    for key in ("source_text", "original_text", "en_text"):
        value = seg.get(key)
        if isinstance(value, str) and value.strip():
            return re.sub(r"\s+", " ", value).strip()
    return ""

def auto_split_segments_for_tts(
    segments: Sequence[Dict[str, Any]],
    *,
    max_duration_sec: float = 12.0,
    max_chars: int = 220,
    max_passes: int = 4,
) -> List[Dict[str, Any]]:
    """Split long bilingual/TTS segments deterministically for both Single and Batch UI.

    This is intentionally the single source of truth for auto-split/fit.  The old app
    had one splitter in the Single tab and another splitter in Batch, so the same video
    could preview as 24 segments in one place and 29 segments in the other.  This helper
    keeps the logic identical and marks child rows with `auto_split_from` so the final
    render step will not merge them back as "semantic continuations".
    """
    try:
        max_duration = max(0.1, float(max_duration_sec))
    except Exception:
        max_duration = 12.0
    try:
        max_chars_int = max(40, int(max_chars))
    except Exception:
        max_chars_int = 220
    try:
        passes = max(1, int(max_passes))
    except Exception:
        passes = 4

    rows: List[Dict[str, Any]] = [deepcopy(dict(seg)) for seg in (segments or [])]

    def _one_pass(source_rows: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], bool]:
        output: List[Dict[str, Any]] = []
        changed_any = False

        for seg in source_rows:
            item = deepcopy(dict(seg))
            text = _get_text(item)
            start = float(item.get("start", 0.0) or 0.0)
            end = float(item.get("end", start) or start)
            duration = max(0.01, end - start)
            text_len = len(text)

            if duration <= max_duration and text_len <= max_chars_int:
                item["start"] = round(start, 3)
                item["end"] = round(end, 3)
                item["duration"] = round(duration, 3)
                output.append(item)
                continue

            duration_parts = int(duration // max_duration) + (1 if duration % max_duration > 0 else 0)
            char_parts = int(text_len // max_chars_int) + (1 if text_len % max_chars_int > 0 else 0)
            target_parts = max(2, duration_parts, char_parts)

            # Give auto_split_text a target around the desired chunk length, but keep it
            # large enough to avoid unnecessary 1-2 word fragments.
            target_len = max(45, min(max_chars_int, int(text_len / target_parts) + 15))
            parts = [p.strip() for p in auto_split_text(text, max_chars=target_len) if p.strip()]

            while len(parts) < target_parts and parts:
                longest_idx = max(range(len(parts)), key=lambda idx: len(parts[idx]))
                left, right = _split_text_suggestion(parts[longest_idx])
                if not left or not right:
                    break
                parts = parts[:longest_idx] + [left, right] + parts[longest_idx + 1:]

            if len(parts) <= 1:
                item["start"] = round(start, 3)
                item["end"] = round(end, 3)
                item["duration"] = round(duration, 3)
                output.append(item)
                continue

            changed_any = True
            original_id = item.get("auto_split_from") or item.get("segment_id") or item.get("id") or len(output) + 1
            source_parts = _split_plain_text_to_count(_get_plain_source_text(item), len(parts))
            total_weight = sum(max(1, len(part)) for part in parts) or len(parts)
            current = start

            for part_index, part in enumerate(parts, start=1):
                if part_index == len(parts):
                    part_end = end
                else:
                    part_duration = duration * (max(1, len(part)) / total_weight)
                    part_end = min(end, current + part_duration)

                child = deepcopy(item)
                child["start"] = round(current, 3)
                child["end"] = round(part_end, 3)
                child["duration"] = round(max(0.01, part_end - current), 3)
                _set_text(child, part)
                if part_index - 1 < len(source_parts):
                    child["source_text"] = source_parts[part_index - 1]
                child["auto_split_from"] = original_id
                child["auto_split_part"] = part_index
                child["auto_split_total"] = len(parts)
                output.append(child)
                current = part_end

        output.sort(key=lambda x: float(x.get("start", 0.0) or 0.0))
        for idx, seg in enumerate(output, start=1):
            seg["id"] = idx
            seg["segment_id"] = idx
            try:
                seg["duration"] = round(max(0.01, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0))), 3)
            except Exception:
                pass
        return output, changed_any

    for _ in range(passes):
        rows, changed = _one_pass(rows)
        if not changed:
            break

    return rows

def _get_text(seg: Dict[str, Any]) -> str:
    for key in _TEXT_KEYS:
        value = seg.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""

def _set_text(seg: Dict[str, Any], text: str) -> None:
    target_key = None
    for key in _TEXT_KEYS:
        if key in seg:
            target_key = key
            break
    if target_key is None:
        target_key = "vi_text"
    seg[target_key] = text.strip()

def _duration(seg: Dict[str, Any]) -> float:
    try:
        return max(0.0, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)))
    except Exception:
        return 0.0

def _gap(left: Dict[str, Any], right: Dict[str, Any]) -> float:
    try:
        return float(right.get("start", 0.0)) - float(left.get("end", 0.0))
    except Exception:
        return 999.0

def _normalize_decimal_punctuation(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"(?<=\d)\s*([,.])\s*(?=\d+\s*%)", r"\1", text)
    text = re.sub(r"(?<=\d)\s*([,.])\s*(?=\d)", r"\1", text)
    return text

def clean_vi_text_for_output(text: str, *, force_terminal: bool = False) -> str:
    """Clean Vietnamese text without forcing fake sentence endings.

    The old behavior usually added a final dot to every segment. That is risky for
    dubbed video because ASR segments can cut a sentence in the middle. A forced
    dot makes FPT/Edge pause hard and can create text like "trong." / "để.".
    """
    text = (text or "").strip()
    if not text:
        return ""

    text = text.replace("\u200b", " ").replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = _normalize_decimal_punctuation(text)
    text = re.sub(r"\s+([,.;:!?…])", r"\1", text)
    text = re.sub(r"([,;:])(?=\S)", r"\1 ", text)
    text = _normalize_decimal_punctuation(text)
    text = re.sub(r"\.\s*\.\s*\.\s*", "… ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = _normalize_decimal_punctuation(text)

    # Remove terminal punctuation from obviously dangling fragments.
    if _DANGLING_END_RE.search(text):
        text = _TERMINAL_RE.sub("", text).strip()

    # Do not force a period for continuation fragments.
    if force_terminal and text and not re.search(r"[.!?…]$", text):
        if not _CONTINUATION_START_RE.search(text) and not _DANGLING_END_RE.search(text):
            text += "."

    return text

def _looks_continuation_start(text: str) -> bool:
    text = clean_vi_text_for_output(text)
    return bool(text and _CONTINUATION_START_RE.search(text))

def _ends_dangling(text: str) -> bool:
    text = clean_vi_text_for_output(text)
    return bool(text and _DANGLING_END_RE.search(text))

def _voice_signature(seg: Dict[str, Any]) -> tuple:
    return tuple(str(seg.get(k, "") or "") for k in _VOICE_KEYS if k in seg)

def _same_voice_or_unset(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    ls = _voice_signature(left)
    rs = _voice_signature(right)
    if not ls or not rs:
        return True
    return ls == rs

def _copy_voice_fields(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    for key in _VOICE_KEYS:
        if key in src and src.get(key) not in (None, ""):
            dst[key] = src.get(key)


def _plain(seg: Dict[str, Any], key: str) -> str:
    value = seg.get(key)
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip()
    return ""

def _join_plain(left_text: str, right_text: str) -> str:
    left_text = re.sub(r"\s+", " ", str(left_text or "")).strip()
    right_text = re.sub(r"\s+", " ", str(right_text or "")).strip()
    if left_text and right_text:
        return f"{left_text} {right_text}".strip()
    return left_text or right_text

def _join_text(left_text: str, right_text: str) -> str:
    left_text = clean_vi_text_for_output(left_text)
    right_text = clean_vi_text_for_output(right_text)
    if not left_text:
        return right_text
    if not right_text:
        return left_text

    # If the next segment starts as a continuation, remove the fake terminal dot.
    if _looks_continuation_start(right_text) or _ends_dangling(left_text):
        left_text = _TERMINAL_RE.sub("", left_text).strip()
    return clean_vi_text_for_output(f"{left_text} {right_text}")

def _merge_pair(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(left)
    merged["start"] = left.get("start", right.get("start", 0.0))
    merged["end"] = right.get("end", left.get("end", 0.0))
    merged["duration"] = _duration(merged)

    # Merge text dùng cho TTS.
    _set_text(merged, _join_text(_get_text(left), _get_text(right)))

    # Cực quan trọng: đã merge vi_text thì phải merge cả source_text/original_text.
    # Nếu source_text vẫn chỉ là nửa trái, bước auto split phía sau sẽ chia timestamp
    # theo cặp source/vi lệch nhau và tạo khoảng trống tiếng nói.
    for key in ("source_text", "original_text", "en_text"):
        if key in left or key in right:
            merged[key] = _join_plain(_plain(left, key), _plain(right, key))

    # Đồng bộ các key text tiếng Việt thường gặp để render/UI không đọc nhầm key cũ.
    for key in ("vi_text", "final_vi", "final_text", "target_text", "text_vi", "translation"):
        if key in left or key in right:
            merged[key] = _join_text(_plain(left, key), _plain(right, key))

    # Keep the voice of the non-tiny/longer part. This prevents a 0.2s repair
    # fragment from accidentally changing the whole merged segment voice.
    if _duration(right) > _duration(left):
        _copy_voice_fields(merged, right)
    else:
        _copy_voice_fields(merged, left)

    merged_ids = []
    for seg in (left, right):
        if "merged_from" in seg and isinstance(seg["merged_from"], list):
            merged_ids.extend(seg["merged_from"])
        elif "id" in seg:
            merged_ids.append(seg.get("id"))
    if merged_ids:
        merged["merged_from"] = merged_ids
    return merged

def _should_merge(
    left: Dict[str, Any],
    right: Dict[str, Any],
    *,
    max_gap_sec: float,
    min_duration_sec: float,
    min_chars: int,
    protect_voice_boundary: bool,
    merge_semantic_continuations: bool,
) -> bool:
    left_text = _get_text(left)
    right_text = _get_text(right)
    gap = _gap(left, right)
    if gap > max_gap_sec:
        return False

    left_tiny = _duration(left) < min_duration_sec or len(left_text) < min_chars
    right_tiny = _duration(right) < min_duration_sec or len(right_text) < min_chars
    same_auto_split_group = bool(
        left.get("auto_split_from")
        and right.get("auto_split_from")
        and str(left.get("auto_split_from")) == str(right.get("auto_split_from"))
    )
    semantic_continuation = (
        merge_semantic_continuations
        and not same_auto_split_group
        and (_looks_continuation_start(right_text) or _ends_dangling(left_text))
    )

    if protect_voice_boundary and not _same_voice_or_unset(left, right):
        # Still allow merging truly tiny pieces, otherwise TTS providers can fail.
        return left_tiny or right_tiny

    return left_tiny or right_tiny or semantic_continuation

def repair_tiny_tts_segments(
    segments: Sequence[Dict[str, Any]],
    *,
    min_duration_sec: float = 0.65,
    min_chars: int = 5,
    max_gap_sec: float = 1.20,
    protect_voice_boundary: bool = True,
    merge_semantic_continuations: bool = True,
) -> List[Dict[str, Any]]:
    """Repair subtitle/TTS segments before synthesis.

    Fixes two demo-killing cases:
    1. near-zero/tiny segments such as 0.22s that make Edge/FPT fail or go silent;
    2. semantic continuations split across subtitles, for example:
       "... Istanbul và Munich." + "các sân bay."

    The function returns a new list and renumbers `id` from 1..N.
    """
    rows: List[Dict[str, Any]] = []
    for seg in segments or []:
        item = deepcopy(dict(seg))
        _set_text(item, clean_vi_text_for_output(_get_text(item)))
        try:
            item["start"] = float(item.get("start", 0.0))
            item["end"] = float(item.get("end", item.get("start", 0.0)))
        except Exception:
            pass
        rows.append(item)

    rows.sort(key=lambda x: float(x.get("start", 0.0) or 0.0))

    changed = True
    while changed and len(rows) > 1:
        changed = False
        out: List[Dict[str, Any]] = []
        i = 0
        while i < len(rows):
            if i < len(rows) - 1 and _should_merge(
                rows[i],
                rows[i + 1],
                max_gap_sec=max_gap_sec,
                min_duration_sec=min_duration_sec,
                min_chars=min_chars,
                protect_voice_boundary=protect_voice_boundary,
                merge_semantic_continuations=merge_semantic_continuations,
            ):
                out.append(_merge_pair(rows[i], rows[i + 1]))
                i += 2
                changed = True
            else:
                out.append(rows[i])
                i += 1
        rows = out

    for idx, seg in enumerate(rows, start=1):
        seg["id"] = idx
        seg["duration"] = _duration(seg)
        _set_text(seg, clean_vi_text_for_output(_get_text(seg)))
    return rows