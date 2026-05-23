from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

ROLE_SINGLE = "Một người nói"
ROLE_A = "Người dẫn / Speaker A"
ROLE_B = "Khách mời / Speaker B"

_QUESTION_WORDS = (
    "what", "why", "how", "when", "where", "who", "which", "whether",
    "liệu", "tại sao", "như thế nào", "khi nào", "ở đâu", "ai", "có phải",
)

_HOST_CUES = (
    "thanks very much", "thank you", "just tell us", "tell us", "what does that mean",
    "how is this going", "what do you", "what are", "joining us", "with me",
    "xin chào", "cảm ơn", "hãy cho", "cho chúng tôi biết", "điều đó có nghĩa",
)

_GUEST_START_CUES = (
    "well", "yes", "yeah", "no", "of course", "i think", "i mean", "there have",
    "there has", "and as", "as you", "it is", "it's", "they", "airlines", "some airlines",
    "around", "we've", "we have", "from my experience", "the important", "the key",
    "vâng", "đúng", "không", "tôi nghĩ", "ý tôi", "thực ra", "tất nhiên", "các hãng",
)

_SINGLE_SPEAKER_DOMAIN_CUES = (
    "add", "mix", "cook", "bake", "stir", "pour", "egg", "flour", "sugar", "butter",
    "pan", "lid", "subscribe", "thanks for watching", "let's", "now let's",
    "thêm", "trộn", "nấu", "nướng", "khuấy", "đổ", "trứng", "bột", "đường", "bơ",
    "chảo", "nắp", "đăng ký", "cảm ơn đã xem",
)

_STRONG_DIALOGUE_CUES = _HOST_CUES + _GUEST_START_CUES


def _text_of(seg: dict[str, Any]) -> str:
    return " ".join(
        str(seg.get(key) or "")
        for key in ("source_text", "text", "original_text", "en_text", "vi_text", "target_text")
    ).strip()


def _clean(text: str) -> str:
    text = str(text or "").lower()
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _starts_with_any(text: str, cues: Iterable[str]) -> str | None:
    text = _clean(text)
    for cue in cues:
        cue_clean = _clean(cue)
        if text.startswith(cue_clean + " ") or text == cue_clean or text.startswith(cue_clean + ","):
            return cue
    return None


def _contains_any(text: str, cues: Iterable[str]) -> str | None:
    text = _clean(text)
    for cue in cues:
        cue_clean = _clean(cue)
        if cue_clean and cue_clean in text:
            return cue
    return None


def _is_question_like(text: str) -> bool:
    normalized = _clean(text)
    if "?" in text:
        return True
    return any(re.search(rf"\b{re.escape(w)}\b", normalized) for w in _QUESTION_WORDS)


def _dialogue_score(segments: Sequence[dict[str, Any]]) -> int:
    score = 0
    for seg in segments:
        txt = _text_of(seg)
        norm = _clean(txt)
        if "?" in txt:
            score += 2
        if _contains_any(norm, _STRONG_DIALOGUE_CUES):
            score += 1
    return score


def _single_speaker_score(segments: Sequence[dict[str, Any]]) -> int:
    score = 0
    for seg in segments:
        norm = _clean(_text_of(seg))
        if _contains_any(norm, _SINGLE_SPEAKER_DOMAIN_CUES):
            score += 1
    return score


def parse_range_string(range_text: str | None) -> set[int]:
    result: set[int] = set()
    for part in str(range_text or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            start, end = int(a.strip()), int(b.strip())
            if start > end:
                start, end = end, start
            result.update(range(start, end + 1))
        else:
            result.add(int(part))
    return {i for i in result if i > 0}


def build_range_string(indices: Iterable[int]) -> str:
    values = sorted({int(i) for i in indices if int(i) > 0})
    if not values:
        return ""
    ranges: list[str] = []
    start = prev = values[0]
    for value in values[1:]:
        if value == prev + 1:
            prev = value
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = value
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def suggest_speakers(
    segments: Sequence[dict[str, Any]],
    *,
    content_domain: str | None = None,
    prefer_single_when_unclear: bool = True,
) -> list[dict[str, Any]]:
    """Return semi-automatic A/B speaker suggestions without any API call.

    The function is intentionally conservative: if a clip does not look like an
    interview/dialogue, every segment stays Speaker A so cooking/tutorial videos
    do not get random A/B voices.
    """
    items = [dict(seg) for seg in segments]
    if not items:
        return []

    dialogue = _dialogue_score(items)
    single_score = _single_speaker_score(items)
    domain = _clean(content_domain or "")
    likely_single = prefer_single_when_unclear and dialogue < 3 and single_score >= 2
    if likely_single or (prefer_single_when_unclear and dialogue == 0):
        out: list[dict[str, Any]] = []
        for idx, seg in enumerate(items, start=1):
            row = dict(seg)
            row.update(
                {
                    "suggested_speaker": ROLE_SINGLE,
                    "speaker_confidence": 0.86 if likely_single else 0.72,
                    "speaker_reason": "Không thấy dấu hiệu hội thoại rõ, giữ một giọng để tránh phân vai sai.",
                    "final_speaker": row.get("speaker_role") or ROLE_SINGLE,
                }
            )
            out.append(row)
        return out

    out = []
    in_guest_answer = False
    guest_streak = 0
    for idx, seg in enumerate(items, start=1):
        row = dict(seg)
        text = _text_of(row)
        norm = _clean(text)
        duration = float(row.get("duration") or max(0.0, float(row.get("end", 0) or 0) - float(row.get("start", 0) or 0)) or 0.0)

        role = ROLE_A
        confidence = 0.58
        reason = "Mặc định giữ Speaker A vì chưa có dấu hiệu đổi người nói."

        host_cue = _contains_any(norm, _HOST_CUES)
        guest_start = _starts_with_any(norm, _GUEST_START_CUES)
        question_like = _is_question_like(text)

        # Intro/anchor lines in news are commonly Speaker A.
        if idx <= 2 and not guest_start:
            role = ROLE_A
            confidence = 0.78
            reason = "Đầu video/news thường là dẫn chương trình hoặc lời mở đầu."
            in_guest_answer = False
            guest_streak = 0
        elif host_cue or question_like:
            role = ROLE_A
            confidence = 0.82 if host_cue else 0.72
            reason = "Có dấu hiệu câu hỏi/lời dẫn nên gợi ý Speaker A."
            # A question usually hands the following segment to the guest.
            in_guest_answer = True
            guest_streak = 0
        elif guest_start:
            role = ROLE_B
            confidence = 0.84
            reason = f"Bắt đầu bằng cue trả lời ('{guest_start}') nên gợi ý Speaker B."
            in_guest_answer = True
            guest_streak += 1
        elif in_guest_answer:
            role = ROLE_B
            confidence = 0.70 if guest_streak < 8 else 0.62
            reason = "Đang nằm trong mạch trả lời sau câu hỏi, giữ Speaker B."
            guest_streak += 1
        elif idx > 2 and duration >= 7 and dialogue >= 3 and _contains_any(norm, ("airline", "flight", "fuel", "price", "route", "cancel")):
            role = ROLE_B
            confidence = 0.60
            reason = "Đoạn phân tích dài trong ngữ cảnh phỏng vấn/news, nghiêng về Speaker B."
            in_guest_answer = True
            guest_streak += 1

        row.update(
            {
                "suggested_speaker": role,
                "speaker_confidence": round(float(confidence), 2),
                "speaker_reason": reason,
                "final_speaker": row.get("speaker_role") or role,
            }
        )
        out.append(row)
    return out


def suggested_b_ranges(segments: Sequence[dict[str, Any]]) -> str:
    b_ids: list[int] = []
    for idx, seg in enumerate(segments, start=1):
        role = str(seg.get("suggested_speaker") or seg.get("final_speaker") or "")
        if "Speaker B" in role or "Khách" in role:
            b_ids.append(int(seg.get("id") or seg.get("segment_id") or idx))
    return build_range_string(b_ids)


def apply_speaker_decisions(
    segments: Sequence[dict[str, Any]],
    *,
    voice_a_label: str,
    voice_a_value: str,
    voice_b_label: str,
    voice_b_value: str,
    speaker_b_ranges: str | None = None,
    use_suggestion_when_ranges_empty: bool = True,
    content_domain: str | None = None,
) -> list[dict[str, Any]]:
    """Attach suggestion metadata and final Speaker A/B voice choices to segments."""
    suggested = suggest_speakers(segments, content_domain=content_domain)
    explicit_b = parse_range_string(speaker_b_ranges)
    use_explicit = bool(explicit_b)
    out: list[dict[str, Any]] = []
    for idx, seg in enumerate(suggested, start=1):
        sid = int(seg.get("id") or seg.get("segment_id") or idx)
        suggested_role = str(seg.get("suggested_speaker") or ROLE_A)
        if use_explicit:
            final_role = ROLE_B if sid in explicit_b else ROLE_A
            locked = True
            reason = f"User xác nhận bằng range Speaker B: {speaker_b_ranges}."
        elif use_suggestion_when_ranges_empty:
            final_role = ROLE_B if ("Speaker B" in suggested_role or "Khách" in suggested_role) else ROLE_A
            locked = False
            reason = str(seg.get("speaker_reason") or "Dùng gợi ý speaker tự động.")
        else:
            final_role = ROLE_A
            locked = False
            reason = "Chưa bật áp dụng gợi ý, giữ Speaker A."

        row = dict(seg)
        row["speaker_role"] = final_role
        row["final_speaker"] = final_role
        row["speaker_locked"] = locked
        row["speaker_reason"] = reason if locked else row.get("speaker_reason", reason)
        if final_role == ROLE_B:
            row["speaker"] = "Speaker B"
            row["voice_label"] = voice_b_label
            row["voice"] = voice_b_value
            row["voice_manual"] = True
        else:
            row["speaker"] = "Speaker A" if final_role == ROLE_A else ROLE_SINGLE
            row["voice_label"] = voice_a_label
            row["voice"] = voice_a_value
            row["voice_manual"] = True
        out.append(row)
    return out
