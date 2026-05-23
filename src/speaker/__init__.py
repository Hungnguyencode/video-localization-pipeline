"""Speaker suggestion helpers for semi-automatic A/B voice assignment."""

from .speaker_suggestion import (
    ROLE_A,
    ROLE_B,
    ROLE_SINGLE,
    apply_speaker_decisions,
    build_range_string,
    parse_range_string,
    suggest_speakers,
    suggested_b_ranges,
)

__all__ = [
    "ROLE_A",
    "ROLE_B",
    "ROLE_SINGLE",
    "apply_speaker_decisions",
    "build_range_string",
    "parse_range_string",
    "suggest_speakers",
    "suggested_b_ranges",
]
