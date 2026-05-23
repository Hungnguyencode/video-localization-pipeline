from __future__ import annotations

import functools
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROLE_A = "Người dẫn / Speaker A"
ROLE_B = "Khách mời / Speaker B"
ROLE_C = "Speaker C"
ROLE_ORDER = [ROLE_A, ROLE_B, ROLE_C]


@dataclass
class DiarizationConfig:
    """Small, local-first diarization configuration.

    engine="auto" tries pyannote when it is installed and a HuggingFace token is
    available, then falls back to a lightweight acoustic clustering demo. The
    fallback is intentionally dependency-light so the app still runs on demo
    laptops; it is not as accurate as pyannote.
    """

    engine: str = "auto"  # auto | pyannote | acoustic_fallback
    max_speakers: int = 2
    min_turn_duration: float = 0.45
    min_split_duration: float = 0.75
    min_overlap_ratio: float = 0.18
    split_mixed_segments: bool = True
    device: str = "auto"  # auto | cpu | cuda
    hf_token: Optional[str] = None
    pyannote_model: str = "pyannote/speaker-diarization-3.1"
    sample_rate: int = 16000
    cache_dir: Optional[str | Path] = None


@dataclass
class DiarizationRunResult:
    rows: List[Dict[str, Any]]
    turns: List[Dict[str, Any]]
    engine_used: str
    speaker_ranges: Dict[str, str]
    segment_count_before: int
    segment_count_after: int
    split_segments: int
    warning: str = ""
    error: str = ""




def _wrap_hf_download_token_compat(fn: Any) -> Any:
    """Accept old `use_auth_token=` calls with newer huggingface_hub.

    Some pyannote.audio builds still forward `use_auth_token` to
    huggingface_hub.hf_hub_download(), while newer huggingface_hub versions
    renamed that argument to `token`. This wrapper keeps both combinations
    working without forcing users to downgrade/upgrade packages.
    """
    if not callable(fn) or getattr(fn, "_vlp_token_compat", False):
        return fn
    try:
        params = inspect.signature(fn).parameters
        if "use_auth_token" in params:
            return fn
    except Exception:
        pass

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if "use_auth_token" in kwargs:
            old_token = kwargs.pop("use_auth_token")
            kwargs.setdefault("token", old_token)
        return fn(*args, **kwargs)

    setattr(_wrapped, "_vlp_token_compat", True)
    return _wrapped


def _install_hf_token_compat_patch() -> None:
    """Patch token kwarg compatibility for pyannote + huggingface_hub.

    Why this exists:
    - Some pyannote builds still call `hf_hub_download(..., use_auth_token=...)`.
    - Newer huggingface_hub expects `token=...` instead.
    - On Windows this can surface as:
      `hf_hub_download() got an unexpected keyword argument 'use_auth_token'`.

    The patch is intentionally local and safe: it only wraps download functions so
    old `use_auth_token` calls are translated to new `token` calls.
    """
    try:
        import huggingface_hub  # type: ignore

        # Patch the public module first, so future `from huggingface_hub import
        # hf_hub_download` imports receive the compatible wrapper.
        if hasattr(huggingface_hub, "hf_hub_download"):
            huggingface_hub.hf_hub_download = _wrap_hf_download_token_compat(  # type: ignore[attr-defined]
                huggingface_hub.hf_hub_download
            )
        if hasattr(huggingface_hub, "snapshot_download"):
            huggingface_hub.snapshot_download = _wrap_hf_download_token_compat(  # type: ignore[attr-defined]
                huggingface_hub.snapshot_download
            )
    except Exception:
        pass

    # Patch all already-loaded huggingface_hub / pyannote modules too. This is
    # important because pyannote may import `hf_hub_download` directly into a
    # module-level variable before we run Pipeline.from_pretrained().
    for name, module in list(sys.modules.items()):
        if module is None or not (name.startswith("huggingface_hub") or name.startswith("pyannote")):
            continue
        try:
            if hasattr(module, "hf_hub_download"):
                setattr(module, "hf_hub_download", _wrap_hf_download_token_compat(getattr(module, "hf_hub_download")))
            if hasattr(module, "snapshot_download"):
                setattr(module, "snapshot_download", _wrap_hf_download_token_compat(getattr(module, "snapshot_download")))
        except Exception:
            continue


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except Exception:
        return default


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if isinstance(value, float) and math.isnan(value):
            return ""
    except Exception:
        pass
    return str(value)


def _segment_id(row: Mapping[str, Any], fallback: int) -> int:
    for key in ("segment_id", "id", "index"):
        try:
            value = int(row.get(key))
            if value > 0:
                return value
        except Exception:
            pass
    return fallback


def _row_start(row: Mapping[str, Any]) -> float:
    return _as_float(row.get("start"), 0.0)


def _row_end(row: Mapping[str, Any]) -> float:
    start = _row_start(row)
    end = _as_float(row.get("end"), start)
    return max(start, end)


def _row_duration(row: Mapping[str, Any]) -> float:
    duration = _as_float(row.get("duration"), 0.0)
    if duration > 0:
        return duration
    return max(0.0, _row_end(row) - _row_start(row))


def _clean_role(role: str) -> str:
    role = _as_text(role).strip()
    if role in ROLE_ORDER:
        return role
    if role.upper() in {"A", "SPEAKER_A", "SPEAKER 1", "SPEAKER_00"}:
        return ROLE_A
    if role.upper() in {"B", "SPEAKER_B", "SPEAKER 2", "SPEAKER_01"}:
        return ROLE_B
    if role.upper() in {"C", "SPEAKER_C", "SPEAKER 3", "SPEAKER_02"}:
        return ROLE_C
    return ROLE_A


def _role_to_speaker_label(role: str) -> str:
    role = _clean_role(role)
    if role == ROLE_B:
        return "Speaker B"
    if role == ROLE_C:
        return "Speaker C"
    return "Speaker A"


def _get_role_voice(role_voice_map: Mapping[str, str], role: str) -> str:
    role = _clean_role(role)
    return (
        role_voice_map.get(role)
        or role_voice_map.get("Speaker A")
        or role_voice_map.get(ROLE_A)
        or next(iter(role_voice_map.values()), "")
    )


def _voice_value(voice_label: str, voice_value_lookup: Optional[Callable[[str], str]]) -> str:
    if voice_value_lookup:
        try:
            return voice_value_lookup(voice_label)
        except Exception:
            pass
    return voice_label


def _safe_slug(path: str | Path) -> str:
    p = Path(path)
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", p.stem).strip("_") or "video"
    digest = hashlib.sha1(str(p).encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"{base}_{digest}"


def extract_audio_16k(video_path: str | Path, cache_dir: str | Path | None = None, sample_rate: int = 16000) -> Path:
    video_path = Path(video_path)
    if cache_dir is None:
        cache_dir = Path("data") / "diarization_cache"
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    wav_path = cache_dir / f"{_safe_slug(video_path)}_{sample_rate}hz_mono.wav"
    if wav_path.exists() and wav_path.stat().st_size > 44:
        return wav_path
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s16",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True)
    return wav_path


def _load_wav_mono(path: str | Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sample_width != 2:
        raise RuntimeError(f"Unsupported WAV sample width: {sample_width}; expected PCM16.")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sr


def _slice_audio(audio: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    i0 = max(0, int(round(start * sr)))
    i1 = min(len(audio), int(round(end * sr)))
    if i1 <= i0:
        return np.zeros(1, dtype=np.float32)
    return audio[i0:i1]


def _basic_audio_features(samples: np.ndarray, sr: int) -> np.ndarray:
    if samples.size < max(128, sr // 20):
        samples = np.pad(samples, (0, max(128, sr // 20) - samples.size))
    samples = samples.astype(np.float32)
    rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
    log_rms = math.log10(rms + 1e-6)
    zcr = float(np.mean(np.abs(np.diff(np.signbit(samples))).astype(np.float32))) if samples.size > 1 else 0.0
    # Low-cost spectral hints; enough to separate many male/female interview demos.
    n = int(2 ** math.ceil(math.log2(min(max(samples.size, 256), 4096))))
    window = samples[:n]
    if window.size < n:
        window = np.pad(window, (0, n - window.size))
    spec = np.abs(np.fft.rfft(window * np.hanning(n))) + 1e-9
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    centroid = float(np.sum(freqs * spec) / np.sum(spec)) / max(1.0, sr / 2)
    cumsum = np.cumsum(spec)
    rolloff_idx = int(np.searchsorted(cumsum, 0.85 * cumsum[-1]))
    rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)]) / max(1.0, sr / 2)
    duration = samples.size / float(sr)
    return np.array([log_rms, zcr, centroid, rolloff, min(duration, 30.0) / 30.0], dtype=np.float32)


def _kmeans_2(features: np.ndarray, k: int, rounds: int = 30) -> np.ndarray:
    n = features.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    k = max(1, min(k, n))
    if k == 1:
        return np.zeros(n, dtype=np.int32)
    mean = features.mean(axis=0)
    std = features.std(axis=0) + 1e-6
    x = (features - mean) / std
    # Deterministic init: first point and farthest points from current centroids.
    centroids = [x[0]]
    while len(centroids) < k:
        d = np.min(np.stack([np.sum((x - c) ** 2, axis=1) for c in centroids], axis=1), axis=1)
        centroids.append(x[int(np.argmax(d))])
    centroids = np.stack(centroids, axis=0)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(rounds):
        dist = np.stack([np.sum((x - c) ** 2, axis=1) for c in centroids], axis=1)
        new_labels = np.argmin(dist, axis=1).astype(np.int32)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if mask.any():
                centroids[j] = x[mask].mean(axis=0)
    return labels


def _run_pyannote(wav_path: Path, config: DiarizationConfig) -> List[Dict[str, Any]]:
    token = config.hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("PYANNOTE_AUTH_TOKEN")
    if not token:
        raise RuntimeError("Thiếu HuggingFace token. Đặt HF_TOKEN trong .env hoặc nhập token ở UI.")
    _install_hf_token_compat_patch()
    try:
        from pyannote.audio import Pipeline  # type: ignore
    except Exception as exc:
        raise RuntimeError("Chưa cài pyannote.audio. Cài gói tùy chọn rồi chạy lại Phase 3.") from exc
    _install_hf_token_compat_patch()

    # Pick the auth kwarg supported by this installed pyannote version. Do not
    # blindly retry with `use_auth_token` after any TypeError, because an
    # internal huggingface_hub error also contains the word "token" and that was
    # the source of the repeated UI error.
    try:
        sig = inspect.signature(Pipeline.from_pretrained)
        params = sig.parameters
    except Exception:
        params = {}

    kwargs: Dict[str, Any]
    if "token" in params:
        kwargs = {"token": token}
    elif "use_auth_token" in params:
        kwargs = {"use_auth_token": token}
    else:
        # Modern pyannote normally lands here only if signature inspection is not
        # available. Prefer the new kwarg and let the clear error bubble up.
        kwargs = {"token": token}

    try:
        pipeline = Pipeline.from_pretrained(config.pyannote_model, **kwargs)
    except TypeError as exc:
        msg = str(exc)
        if "unexpected keyword argument 'token'" in msg or 'unexpected keyword argument "token"' in msg:
            # Very old pyannote only. The compatibility patch keeps its later
            # huggingface_hub calls safe.
            pipeline = Pipeline.from_pretrained(config.pyannote_model, use_auth_token=token)
        else:
            raise

    try:
        import torch  # type: ignore

        device = config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
        else:
            pipeline.to(torch.device("cpu"))
    except Exception:
        pass

    kwargs: Dict[str, Any] = {}
    if config.max_speakers > 0:
        kwargs["num_speakers"] = int(config.max_speakers)
    diarization = pipeline(str(wav_path), **kwargs)
    turns: List[Dict[str, Any]] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        start = float(turn.start)
        end = float(turn.end)
        if end - start >= config.min_turn_duration:
            turns.append({"start": start, "end": end, "speaker": str(speaker), "engine": "pyannote"})
    turns.sort(key=lambda x: (x["start"], x["end"]))
    return turns


def _run_acoustic_fallback(wav_path: Path, rows: Sequence[Mapping[str, Any]], config: DiarizationConfig) -> List[Dict[str, Any]]:
    audio, sr = _load_wav_mono(wav_path)
    usable_rows = [r for r in rows if _row_end(r) > _row_start(r)]
    if not usable_rows:
        return []
    feats = []
    for r in usable_rows:
        chunk = _slice_audio(audio, sr, _row_start(r), _row_end(r))
        feats.append(_basic_audio_features(chunk, sr))
    labels = _kmeans_2(np.stack(feats, axis=0), max(1, min(config.max_speakers, 3)))

    # Keep first appearing cluster as Speaker A. Other clusters become B/C.
    cluster_to_speaker: Dict[int, str] = {}
    for lab in labels:
        li = int(lab)
        if li not in cluster_to_speaker:
            cluster_to_speaker[li] = f"SPEAKER_{len(cluster_to_speaker):02d}"
    turns: List[Dict[str, Any]] = []
    for r, lab in zip(usable_rows, labels):
        start = _row_start(r)
        end = _row_end(r)
        if end - start >= config.min_turn_duration:
            turns.append({"start": start, "end": end, "speaker": cluster_to_speaker[int(lab)], "engine": "acoustic_fallback"})
    return turns


def run_diarization(video_path: str | Path, rows: Sequence[Mapping[str, Any]], config: DiarizationConfig) -> Tuple[List[Dict[str, Any]], str, str]:
    cache_dir = config.cache_dir or (Path("data") / "diarization_cache")
    wav_path = extract_audio_16k(video_path, cache_dir=cache_dir, sample_rate=config.sample_rate)
    engine = (config.engine or "auto").strip().lower()
    warning = ""
    if engine in {"auto", "pyannote"}:
        try:
            return _run_pyannote(wav_path, config), "pyannote", warning
        except Exception as exc:
            if engine == "pyannote":
                raise
            warning = f"Pyannote chưa chạy được nên đã fallback sang acoustic demo: {exc}"
    turns = _run_acoustic_fallback(wav_path, rows, config)
    return turns, "acoustic_fallback", warning


def _speaker_to_role_map(turns: Sequence[Mapping[str, Any]], max_speakers: int = 3) -> Dict[str, str]:
    first_seen: Dict[str, float] = {}
    for t in turns:
        spk = _as_text(t.get("speaker")) or "SPEAKER_00"
        first_seen.setdefault(spk, _as_float(t.get("start"), 0.0))
    ordered = [spk for spk, _ in sorted(first_seen.items(), key=lambda kv: kv[1])]
    role_map: Dict[str, str] = {}
    for idx, spk in enumerate(ordered[: max(1, min(max_speakers, len(ROLE_ORDER)))]):
        role_map[spk] = ROLE_ORDER[idx]
    return role_map


def _overlaps(row: Mapping[str, Any], turns: Sequence[Mapping[str, Any]], role_map: Mapping[str, str]) -> List[Dict[str, Any]]:
    s = _row_start(row)
    e = _row_end(row)
    out: List[Dict[str, Any]] = []
    for t in turns:
        ts = _as_float(t.get("start"), 0.0)
        te = _as_float(t.get("end"), ts)
        ov = max(0.0, min(e, te) - max(s, ts))
        if ov <= 0:
            continue
        role = role_map.get(_as_text(t.get("speaker")), ROLE_A)
        out.append({"start": max(s, ts), "end": min(e, te), "duration": ov, "speaker": t.get("speaker"), "role": role})
    out.sort(key=lambda x: (x["start"], x["end"]))
    # Merge adjacent overlaps with same role.
    merged: List[Dict[str, Any]] = []
    for part in out:
        if merged and merged[-1]["role"] == part["role"] and part["start"] - merged[-1]["end"] <= 0.25:
            merged[-1]["end"] = max(merged[-1]["end"], part["end"])
            merged[-1]["duration"] = merged[-1]["end"] - merged[-1]["start"]
        else:
            merged.append(dict(part))
    return merged


def _choose_majority_role(row: Mapping[str, Any], turns: Sequence[Mapping[str, Any]], role_map: Mapping[str, str]) -> Tuple[str, float]:
    by_role: Dict[str, float] = {}
    for ov in _overlaps(row, turns, role_map):
        by_role[ov["role"]] = by_role.get(ov["role"], 0.0) + float(ov["duration"])
    if not by_role:
        return ROLE_A, 0.0
    total = max(0.001, _row_duration(row))
    role, dur = max(by_role.items(), key=lambda kv: kv[1])
    return role, min(1.0, dur / total)


def _split_text_by_ratios(text: str, ratios: Sequence[float]) -> List[str]:
    text = _as_text(text).strip()
    n = len(ratios)
    if n <= 1:
        return [text]
    if not text:
        return ["" for _ in range(n)]
    total = sum(max(0.01, float(r)) for r in ratios)
    targets: List[int] = []
    acc = 0.0
    for r in ratios[:-1]:
        acc += max(0.01, float(r)) / total
        targets.append(int(round(acc * len(text))))

    boundaries: List[int] = []
    last = 0
    preferred = ".!?;:、。！？,， "
    for target in targets:
        target = min(max(target, last + 1), len(text) - 1)
        search = max(8, int(len(text) * 0.12))
        lo = max(last + 1, target - search)
        hi = min(len(text) - 1, target + search)
        best = target
        best_score = 10**9
        for i in range(lo, hi + 1):
            ch = text[i - 1]
            if ch in preferred:
                score = abs(i - target) - (20 if ch in ".!?。！？" else 8 if ch in ",，;:" else 0)
                if score < best_score:
                    best_score = score
                    best = i
        boundaries.append(best)
        last = best
    parts = []
    last = 0
    for b in boundaries + [len(text)]:
        parts.append(text[last:b].strip())
        last = b
    return parts


def _assign_role_to_row(
    row: Mapping[str, Any],
    role: str,
    confidence: float,
    role_voice_map: Mapping[str, str],
    voice_value_lookup: Optional[Callable[[str], str]],
) -> Dict[str, Any]:
    new = dict(row)
    role = _clean_role(role)
    voice_label = _get_role_voice(role_voice_map, role)
    new["speaker_role"] = role
    new["suggested_speaker"] = _role_to_speaker_label(role)
    new["speaker_confidence"] = round(float(confidence), 3)
    new["speaker_reason"] = "Phase 3 diarization theo overlap audio" if confidence > 0 else "Phase 3 không có overlap rõ, giữ Speaker A"
    new["speaker_source"] = "phase3_diarization"
    new["speaker_locked"] = True
    new["voice_label"] = voice_label
    new["voice"] = _voice_value(voice_label, voice_value_lookup)
    new["voice_manual"] = True
    start = _row_start(new)
    end = _row_end(new)
    new["start"] = round(start, 3)
    new["end"] = round(end, 3)
    new["duration"] = round(max(0.0, end - start), 3)
    return new


def assign_diarization_to_rows(
    rows: Sequence[Mapping[str, Any]],
    turns: Sequence[Mapping[str, Any]],
    role_voice_map: Mapping[str, str],
    voice_value_lookup: Optional[Callable[[str], str]] = None,
    config: Optional[DiarizationConfig] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, str], int]:
    config = config or DiarizationConfig()
    role_map = _speaker_to_role_map(turns, max_speakers=config.max_speakers)
    out: List[Dict[str, Any]] = []
    split_count = 0

    for idx, row in enumerate(rows, start=1):
        start = _row_start(row)
        end = _row_end(row)
        duration = max(0.001, end - start)
        parts = _overlaps(row, turns, role_map)
        useful = [p for p in parts if p["duration"] >= config.min_split_duration and p["duration"] / duration >= config.min_overlap_ratio]
        roles = {p["role"] for p in useful}
        if config.split_mixed_segments and len(useful) >= 2 and len(roles) >= 2:
            ratios = [float(p["duration"]) for p in useful]
            source_parts = _split_text_by_ratios(row.get("source_text", row.get("text", "")), ratios)
            target_parts = _split_text_by_ratios(row.get("target_text", row.get("translation", row.get("vi_text", ""))), ratios)
            for p_idx, part in enumerate(useful):
                new = dict(row)
                new["start"] = round(float(part["start"]), 3)
                new["end"] = round(float(part["end"]), 3)
                new["duration"] = round(max(0.0, float(part["end"]) - float(part["start"])), 3)
                if source_parts:
                    val = source_parts[min(p_idx, len(source_parts) - 1)]
                    for key in ("source_text", "text"):
                        if key in new:
                            new[key] = val
                if target_parts:
                    val = target_parts[min(p_idx, len(target_parts) - 1)]
                    for key in ("target_text", "translation", "vi_text"):
                        if key in new:
                            new[key] = val
                new = _assign_role_to_row(new, str(part["role"]), min(1.0, float(part["duration"]) / duration), role_voice_map, voice_value_lookup)
                new["speaker_reason"] = "Phase 3 tách segment vì phát hiện đổi người nói trong cùng timestamp"
                out.append(new)
            split_count += 1
        else:
            role, conf = _choose_majority_role(row, turns, role_map)
            out.append(_assign_role_to_row(row, role, conf, role_voice_map, voice_value_lookup))

    # Re-number after optional split. Keep both common fields in sync.
    for i, row in enumerate(out, start=1):
        if "segment_id" in row:
            row["segment_id"] = i
        if "id" in row:
            row["id"] = i
        if "index" in row:
            row["index"] = i
    ranges = ranges_by_role(out)
    return out, ranges, split_count


def diarize_and_assign_rows(
    video_path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    role_voice_map: Mapping[str, str],
    voice_value_lookup: Optional[Callable[[str], str]] = None,
    config: Optional[DiarizationConfig] = None,
) -> DiarizationRunResult:
    config = config or DiarizationConfig()
    input_rows = [dict(r) for r in rows]
    try:
        turns, engine_used, warning = run_diarization(video_path, input_rows, config)
        assigned, ranges, split_count = assign_diarization_to_rows(
            input_rows,
            turns,
            role_voice_map=role_voice_map,
            voice_value_lookup=voice_value_lookup,
            config=config,
        )
        return DiarizationRunResult(
            rows=assigned,
            turns=turns,
            engine_used=engine_used,
            speaker_ranges=ranges,
            segment_count_before=len(input_rows),
            segment_count_after=len(assigned),
            split_segments=split_count,
            warning=warning,
        )
    except Exception as exc:
        return DiarizationRunResult(
            rows=input_rows,
            turns=[],
            engine_used="none",
            speaker_ranges={},
            segment_count_before=len(input_rows),
            segment_count_after=len(input_rows),
            split_segments=0,
            error=str(exc),
        )


def _ids_to_range_text(ids: Sequence[int]) -> str:
    ids = sorted({int(x) for x in ids if int(x) > 0})
    if not ids:
        return ""
    parts: List[str] = []
    start = prev = ids[0]
    for x in ids[1:]:
        if x == prev + 1:
            prev = x
        else:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            start = prev = x
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(parts)


def ranges_by_role(rows: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    buckets: Dict[str, List[int]] = {ROLE_A: [], ROLE_B: [], ROLE_C: []}
    for fallback, row in enumerate(rows, start=1):
        role = _clean_role(_as_text(row.get("speaker_role") or row.get("suggested_speaker")))
        buckets.setdefault(role, []).append(_segment_id(row, fallback))
    return {role: _ids_to_range_text(ids) for role, ids in buckets.items() if ids}


def replace_bilingual_segments(data: Any, rows: Sequence[Mapping[str, Any]]) -> Any:
    """Replace the main segment list in common bilingual JSON shapes."""
    new_rows = [dict(r) for r in rows]
    if isinstance(data, list):
        return new_rows
    if isinstance(data, dict):
        for key in ("segments", "items", "rows", "entries", "bilingual_segments"):
            if isinstance(data.get(key), list):
                data[key] = new_rows
                if key != "segments":
                    data["segments"] = new_rows
                data.setdefault("metadata", {})
                if isinstance(data["metadata"], dict):
                    data["metadata"]["phase3_diarization"] = True
                    data["metadata"]["segment_count_after_diarization"] = len(new_rows)
                return data
        data["segments"] = new_rows
        data.setdefault("metadata", {})
        if isinstance(data["metadata"], dict):
            data["metadata"]["phase3_diarization"] = True
            data["metadata"]["segment_count_after_diarization"] = len(new_rows)
        return data
    return data
