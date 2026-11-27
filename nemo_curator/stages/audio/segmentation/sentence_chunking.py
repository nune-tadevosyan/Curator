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

"""Group VAD speech segments into chunks that end where a sentence ends.

Inputs, for one recording:
  - VAD speech segments: every gap between two segments is a silence a chunk may end in;
  - words with times and punctuation from an ASR pass over the whole recording
    (``WordTimestampsStage``): they tell which silences follow the end of a sentence.

A chunk is at most ``max_duration`` seconds long. It may end in any silence the VAD found,
and also, where the speaker goes on without such a pause, between the last word of a sentence
and the first word of the next one. Among all such cuts, the ones chosen minimise a cost
(dynamic programming over the whole recording, not a greedy left-to-right fill):

    in a VAD silence, after a sentence end
        (word ends with . ? ! and the next word is not lowercase)            0
    between two words with no VAD silence, after a sentence end              Costs.in_speech  3
        (only where the ASR leaves ``min_word_gap`` between the words)
    in a VAD silence, after a clause end (word ends with , ; : or a dash)    Costs.clause     5
    in a VAD silence, between two words of a phrase                          Costs.phrase    20
    in a VAD silence that the ASR times a word across                        Costs.word      40
    + up to Costs.short_pause (0.5) more, the shorter the pause is below 1 s
    + Costs.chunk (1) per chunk, so sentences are packed up to the maximum duration

So a cut inside a sentence is made only when the sentence is longer than the maximum duration,
and a cut without a VAD silence only when no sentence ends in a silence where one is needed.
A negative ``Costs.in_speech`` turns the cuts without a VAD silence off.

This module has no third-party imports.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

KIND_SENTENCE = "sentence"
KIND_IN_SPEECH = "sentence_in_speech"  # a sentence end with no VAD silence, cut between two words
KIND_CLAUSE = "clause"
KIND_PHRASE = "phrase"
KIND_WORD = "word"
KIND_END = "end"  # the last chunk of a recording: nothing is cut

_SENTENCE_END = ".?!…。？！"
_CLAUSE_END = ",;:—–-،、，；："
# Closing quotes and brackets that may follow the punctuation mark ("... he said.")
_CLOSERS = "\"'”’»)]}›"
_OPENERS = "\"'“‘«([{‹¿¡"
# Parakeet TDT word times are on an 80 ms frame grid; a word must overlap the silence on both
# sides by more than this to count as spoken across it.
_WORD_ACROSS_TOLERANCE_SEC = 0.08
_LONG_PAUSE_SEC = 1.0


@dataclass(frozen=True)
class Costs:
    in_speech: float = 3.0
    clause: float = 5.0
    phrase: float = 20.0
    word: float = 40.0
    short_pause: float = 0.5
    chunk: float = 1.0

    def cut(self, kind: str, pause: float) -> float:
        base = {
            KIND_SENTENCE: 0.0,
            KIND_IN_SPEECH: self.in_speech,
            KIND_CLAUSE: self.clause,
            KIND_PHRASE: self.phrase,
            KIND_WORD: self.word,
        }[kind]
        return base + self.short_pause * max(0.0, 1.0 - pause / _LONG_PAUSE_SEC)


def word_ending(word: str) -> str:
    """``sentence``, ``clause`` or ``phrase``, from the punctuation the word ends with."""
    stripped = word.rstrip(_CLOSERS)
    if stripped and stripped[-1] in _SENTENCE_END:
        return KIND_SENTENCE
    if stripped and stripped[-1] in _CLAUSE_END:
        return KIND_CLAUSE
    return KIND_PHRASE


def starts_lowercase(word: str) -> bool:
    """True when the first letter of the word is lowercase (digits and symbols are not)."""
    for char in word.lstrip(_OPENERS):
        if char.isalpha():
            return char.islower()
        if char.isdigit():
            return False
    return False


def classify_gaps(segments: list[tuple[float, float]], words: list[tuple[str, float, float]]) -> list[str]:
    """How a cut in each gap between consecutive segments would end the text before it.

    The word before a gap is the last one whose midpoint lies before the middle of the gap;
    the word after it is the next one. With no word before the gap nothing is cut.
    """
    midpoints = [(start + end) / 2 for _, start, end in words]
    kinds: list[str] = []
    for (_, gap_start), (gap_end, _) in zip(segments, segments[1:]):
        after = bisect.bisect_left(midpoints, (gap_start + gap_end) / 2)
        if after == 0 or after == len(words):
            kinds.append(KIND_SENTENCE)
            continue
        before_word, next_word = words[after - 1], words[after]
        across = any(
            start < gap_start - _WORD_ACROSS_TOLERANCE_SEC and end > gap_end + _WORD_ACROSS_TOLERANCE_SEC
            for _, start, end in (before_word, next_word)
        )
        ending = word_ending(before_word[0])
        if across:
            kinds.append(KIND_WORD)
        elif ending == KIND_SENTENCE and starts_lowercase(next_word[0]):
            # "e.g. the", "Dr. smith", or a full stop the ASR put inside a sentence.
            kinds.append(KIND_CLAUSE)
        else:
            kinds.append(ending)
    return kinds


def split_at_sentence_ends(
    segments: list[tuple[float, float]], words: list[tuple[str, float, float]], min_word_gap: float
) -> tuple[list[tuple[float, float]], dict[float, float]]:
    """Split VAD segments between the last word of a sentence and the first word of the next.

    Only where the ASR leaves at least ``min_word_gap`` seconds between the two words; the
    split is in the middle of that gap. Returns the pieces and, for each split time, the gap.
    """
    splits: dict[float, float] = {}
    for (word, _, end), (next_word, next_start, _) in zip(words, words[1:]):
        gap = next_start - end
        if gap >= min_word_gap and word_ending(word) == KIND_SENTENCE and not starts_lowercase(next_word):
            splits[round((end + next_start) / 2, 3)] = next_start - end
    times = sorted(splits)
    pieces: list[tuple[float, float]] = []
    used: dict[float, float] = {}
    for start, end in segments:
        # Both words must lie in this segment; a sentence end at a segment edge is a VAD silence.
        inside = [
            time for time in times[bisect.bisect_right(times, start) : bisect.bisect_left(times, end)]
            if start < time - splits[time] / 2 and time + splits[time] / 2 < end
        ]
        for time in inside:
            pieces.append((start, time))
            used[time] = splits[time]
            start = time
        pieces.append((start, end))
    return pieces, used


def plan_chunks(
    segments: list[tuple[float, float]],
    kinds: list[str],
    pauses: list[float],
    max_duration: float,
    costs: Costs = Costs(),
) -> list[dict]:
    """Group consecutive segments into chunks of at most ``max_duration`` at the lowest total cost.

    ``kinds[k]`` and ``pauses[k]`` describe the gap after segment ``k``. A single segment longer
    than ``max_duration`` is kept as one chunk. Returns chunks with ``start``, ``end``, ``kind``
    and ``pause``.
    """
    count = len(segments)
    if not count:
        return []
    # best[j]: lowest cost of chunking segments[:j]; a chunk covers segments[first[j]:j].
    best = [0.0] + [float("inf")] * count
    first = [0] * (count + 1)
    for end in range(1, count + 1):
        cut_cost = costs.cut(kinds[end - 1], pauses[end - 1]) if end < count else 0.0
        start = end - 1
        while start >= 0 and (start == end - 1 or segments[end - 1][1] - segments[start][0] <= max_duration):
            cost = best[start] + costs.chunk + cut_cost
            if cost < best[end]:
                best[end], first[end] = cost, start
            start -= 1
    chunks: list[dict] = []
    end = count
    while end > 0:
        start = first[end]
        last = end == count
        chunks.append(
            {
                "start": segments[start][0],
                "end": segments[end - 1][1],
                "kind": KIND_END if last else kinds[end - 1],
                "pause": None if last else round(pauses[end - 1], 3),
            }
        )
        end = start
    chunks.reverse()
    return chunks


def chunk_texts(chunks: list[dict], words: list[tuple[str, float, float]]) -> list[str]:
    """The ASR words per chunk; a word in a silence between chunks goes to the nearer side of its middle."""
    borders = [(chunk["end"] + following["start"]) / 2 for chunk, following in zip(chunks, chunks[1:])]
    texts: list[list[str]] = [[] for _ in chunks]
    for word, start, end in words:
        texts[bisect.bisect_right(borders, (start + end) / 2)].append(word)
    return [" ".join(part) for part in texts]


def plan_sentence_chunks(
    segments: list[dict[str, float]],
    words: list,
    max_duration: float,
    pause_padding: float = 0.0,
    costs: Costs = Costs(),
    min_word_gap: float = 0.16,
) -> list[dict]:
    """Chunks for one recording from its VAD segments and its timed words.

    Args:
        segments: VAD speech segments as dicts with ``start`` and ``end`` in seconds, in order.
        words: ``[word, start, end]`` triples for the whole recording. With no words the
            segments are grouped by pause length only.
        max_duration: Longest chunk in seconds.
        pause_padding: Padding the VAD added around speech (twice ``speech_pad_ms``), so that
            pauses are real silence.
        costs: Cut costs.
        min_word_gap: Smallest gap in seconds between two words for a cut without a VAD silence.

    Returns:
        Chunks in order, each with ``start``, ``end``, ``cut_kind`` (how the chunk ends:
        ``sentence`` / ``sentence_in_speech`` / ``clause`` / ``phrase`` / ``word``, or ``end``
        for the last chunk), ``cut_pause`` (silence after the chunk in seconds, ``None`` for
        the last chunk) and ``text`` (the words of the chunk).
    """
    pieces = [(float(segment["start"]), float(segment["end"])) for segment in segments]
    timed = sorted(((str(w), float(s), float(e)) for w, s, e in words), key=lambda word: word[1] + word[2])
    splits: dict[float, float] = {}
    if timed and costs.in_speech >= 0:
        pieces, splits = split_at_sentence_ends(pieces, timed, min_word_gap)
    kinds = classify_gaps(pieces, timed) if timed else [KIND_PHRASE] * (len(pieces) - 1)
    pauses = []
    for index, ((_, gap_start), (gap_end, _)) in enumerate(zip(pieces, pieces[1:])):
        if gap_start == gap_end and gap_start in splits:
            kinds[index] = KIND_IN_SPEECH
            pauses.append(splits[gap_start])
        else:
            pauses.append(gap_end - gap_start + pause_padding)
    chunks = plan_chunks(pieces, kinds, pauses, max_duration, costs)
    return [
        {"start": chunk["start"], "end": chunk["end"], "cut_kind": chunk["kind"], "cut_pause": chunk["pause"], "text": text}
        for chunk, text in zip(chunks, chunk_texts(chunks, timed))
    ]
