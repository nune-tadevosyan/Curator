# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Join the chunk rows of a long recording back into one recording-level row.

Long-form chunking cuts a recording into chunks that go through ASR and the text stages one by
one. This module puts the chunk texts back together in time order and reports, for the whole
recording, what a per-chunk view cannot:

  - whether the transcript is complete (no chunk was dropped by a filter),
  - the character rate of the whole recording.

Filters that depend on how much text there is per second must look at the recording, not at one
chunk: a chunk in which the speaker only listens ("Mhm. Yeah." in 50 s) has a very low character
rate and is still a correct transcript. Over the whole recording the rate is normal.

A chunk row needs ``offset`` and ``duration`` (seconds in the recording) and the text field. Rows
written by ``VADSegmentationStage(sentence_max_duration_sec=...)`` also carry ``speech_duration``
(seconds of VAD speech in the chunk), which gives a rate that does not depend on the silences.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

DEFAULT_RECORDING_KEYS = ("original_audio_filepath", "original_file", "audio_filepath")
# Flags of the repeated-words check on a sparse chunk are back-channels, not hallucinations.
DEFAULT_RECOVER_REASONS = ("repeated_ngrams",)


def char_count(text: str) -> int:
    """Characters of the words of a text (spaces not counted), as the hallucination stage counts them."""
    return sum(len(word) for word in text.split())


def recording_id(row: dict[str, Any], recording_keys: tuple[str, ...] = DEFAULT_RECORDING_KEYS) -> str:
    """The recording a chunk row belongs to: the first of ``recording_keys`` the row has."""
    for key in recording_keys:
        value = row.get(key)
        if value:
            return str(value)
    msg = f"chunk row has none of {recording_keys}"
    raise KeyError(msg)


def flag_reasons(row: dict[str, Any], notes_key: str = "additional_notes") -> set[str]:
    """Reasons the hallucination stages gave for a row, e.g. ``{"repeated_ngrams"}``."""
    reasons: set[str] = set()
    notes = row.get(notes_key)
    if not isinstance(notes, dict):
        return reasons
    for value in notes.values():
        if isinstance(value, str) and value.startswith("hallucination (") and value.endswith(")"):
            reasons.update(part.strip() for part in value[len("hallucination (") : -1].split(","))
    return reasons


def join_recording(  # noqa: PLR0913
    chunks: list[dict[str, Any]],
    text_key: str,
    recover_text_key: str | None = None,
    recover_reasons: tuple[str, ...] = DEFAULT_RECOVER_REASONS,
    recover_max_word_rate: float = 1.0,
    skip_me_key: str = "_skipme",
    min_char_rate: float | None = None,
) -> dict[str, Any]:
    """One recording-level row from the chunk rows of one recording.

    Args:
        chunks: Chunk rows of one recording, in any order.
        text_key: Field with the chunk text to join.
        recover_text_key: Field with the ASR text before filtering (e.g.
            ``primary_model_prediction``). When set, a flagged chunk gets this text if every reason
            for its flag is in ``recover_reasons`` and the text has fewer than
            ``recover_max_word_rate`` words per second of chunk. ``None``: flagged chunks stay out.
        recover_reasons: Flag reasons that may be recovered.
        recover_max_word_rate: Only sparse chunks are recovered; a dense repetition is a real loop.
        skip_me_key: Field that marks a dropped chunk when it is not empty.
        min_char_rate: When set, ``low_char_rate`` is true for a recording below this many
            characters per second. The recording is marked, not dropped.

    Returns:
        ``text`` (chunk texts joined by a space, in time order), ``num_chunks``,
        ``num_recovered_chunks``, ``missing_spans`` (``[start, end, reason]`` for every chunk
        that has speech but no text in the join), ``complete`` (no missing span), ``duration``
        (sum of the chunk durations), ``speech_duration`` (sum over the chunks, ``None`` when a
        chunk does not have it), ``char_rate`` (characters per second of ``speech_duration``, or
        of ``duration`` without it) and ``char_rate_basis`` (``speech`` or ``duration``).
    """
    ordered = sorted(chunks, key=lambda row: float(row.get("offset") or 0.0))
    texts: list[str] = []
    missing: list[list[Any]] = []
    recovered = 0
    for row in ordered:
        start = float(row.get("offset") or 0.0)
        duration = float(row.get("duration") or 0.0)
        flag = str(row.get(skip_me_key) or "")
        text = str(row.get(text_key) or "").strip()
        if flag:
            text = ""
            candidate = str(row.get(recover_text_key) or "").strip() if recover_text_key else ""
            reasons = flag_reasons(row)
            sparse = duration > 0 and len(candidate.split()) / duration < recover_max_word_rate
            if candidate and reasons and reasons <= set(recover_reasons) and sparse:
                text = candidate
                recovered += 1
        if text:
            texts.append(text)
        else:
            missing.append([round(start, 3), round(start + duration, 3), flag or "empty text"])
    joined = " ".join(texts)
    duration = sum(float(row.get("duration") or 0.0) for row in ordered)
    has_speech = bool(ordered) and all(row.get("speech_duration") is not None for row in ordered)
    speech = sum(float(row["speech_duration"]) for row in ordered) if has_speech else None
    basis = speech if speech else duration
    rate = char_count(joined) / basis if basis > 0 else 0.0
    out: dict[str, Any] = {
        "text": joined,
        "num_chunks": len(ordered),
        "num_recovered_chunks": recovered,
        "missing_spans": missing,
        "complete": not missing,
        "duration": round(duration, 3),
        "speech_duration": round(speech, 3) if speech is not None else None,
        "char_rate": round(rate, 2),
        "char_rate_basis": "speech" if speech else "duration",
    }
    if min_char_rate is not None:
        out["low_char_rate"] = rate < min_char_rate
    return out


def join_chunks(
    rows: list[dict[str, Any]],
    text_key: str,
    recording_keys: tuple[str, ...] = DEFAULT_RECORDING_KEYS,
    **kwargs: Any,  # noqa: ANN401
) -> list[dict[str, Any]]:
    """Recording-level rows for chunk rows of many recordings; see :func:`join_recording`."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[recording_id(row, recording_keys)].append(row)
    return [{"recording": name, **join_recording(chunks, text_key, **kwargs)} for name, chunks in sorted(groups.items())]
