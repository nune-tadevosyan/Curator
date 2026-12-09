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
        (word ends with . ? ! and the next word is not lowercase;
         not after an abbreviation such as "Dr.")                             0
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

With a speaker diarization of the recording (``diarization``), a VAD silence is also looked at
through its speakers, ``speaker_window`` seconds on each side:

    a different speaker after the silence than before it, no word timed across it
        (a turn ends where the next speaker starts)                           Costs.speaker_change  0
        used where it is cheaper than what the punctuation says; reported as ``speaker_change``
    otherwise, a speaker is active in the middle of the silence
        (the diarizer hears speech where the VAD heard none)                + Costs.speaker_active  3

Speaker segments shorter than ``speaker_min_turn`` ("Mhm" while the other one talks) are not
counted as a change of speaker. A negative ``Costs.speaker_change`` turns the speaker change off.

This module has no third-party imports.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

KIND_SENTENCE = "sentence"
KIND_IN_SPEECH = "sentence_in_speech"  # a sentence end with no VAD silence, cut between two words
KIND_SPEAKER = "speaker_change"  # a VAD silence between two different speakers (needs a diarization)
KIND_CLAUSE = "clause"
KIND_PHRASE = "phrase"
KIND_WORD = "word"
KIND_END = "end"  # the last chunk of a recording: nothing is cut

# Marks that end a sentence or a clause, for every language at once: one mark never means two
# different things across scripts, with the exceptions listed in the per-language tables below.
_SENTENCE_END = (
    ".?!\u2026\u203c\u203d\u2047\u2048\u2049"  # . ? ! ellipsis and the double/mixed ?! marks
    "\u3002\uff0e\uff61\uff1f\uff01"  # Chinese, Japanese: ideographic and full-width . ? !
    "\u0964\u0965"  # Devanagari, Bengali and other Indic scripts: danda, double danda
    "\u061f\u06d4"  # Arabic question mark, Urdu full stop
    "\u0589"  # Armenian full stop
    "\u037e"  # Greek question mark (the dedicated code point; see "el" below for ";")
    "\u17d4\u17d5"  # Khmer khan, bariyoosan
    "\u104b"  # Burmese section mark (full stop)
    "\u0f0e"  # Tibetan double shad
    "\u1362\u1367\u1368"  # Ethiopic full stop, question mark, paragraph separator
)
_CLAUSE_END = (
    ",;:\u2014\u2013-"  # , ; : and dashes
    "\u060c\u061b"  # Arabic comma, semicolon
    "\u3001\uff0c\uff1b\uff1a\uff64"  # Chinese, Japanese commas, semicolon, colon
    "\u055d"  # Armenian comma
    "\u00b7\u0387"  # Greek ano teleia
    "\u104a"  # Burmese comma
    "\u0f0d"  # Tibetan shad: ends clauses as well as sentences
    "\u1361\u1363\u1364\u1365\u1366"  # Ethiopic word space, comma, semicolon, colons
    "\u17d6"  # Khmer colon
)
# Marks that end a sentence in one language only. Greek writes its question mark as ";";
# Armenian text often has ":" in place of its full stop (U+0589).
_SENTENCE_END_BY_LANGUAGE = {"el": ";", "hy": ":"}
# Marks inside a word that make it the last word of a sentence: the Armenian question and
# exclamation marks sit on the stressed vowel, not at the end of the sentence.
_SENTENCE_MARK_IN_WORD_BY_LANGUAGE = {"hy": "\u055e\u055c"}
# Abbreviations written with a full stop that do not end a sentence: the word after them belongs
# to the same sentence ("Dr. Smith", "bzw. Berlin"). Compared without the final full stop, in
# lowercase. Only titles and forms that are followed by more text, and that are not also an
# ordinary word of the language: "no.", "etc.", "usw.", Russian "г." do end sentences. Languages
# that do not write abbreviations with a full stop (Chinese, Japanese, Korean, Hindi, ...) have none.
_NOT_SENTENCE_END = frozenset(
    "dr mr mrs ms mme mlle st vs e.g i.e".split()
)
_NOT_SENTENCE_END_BY_LANGUAGE = {
    code: frozenset(forms.split())
    for code, forms in {
        "en": "prof lt sgt capt gen gov sen rev",
        "de": "prof nr bzw ca hr fr dipl ing sog ggf evtl inkl vgl bspw z z.b d.h u.a",
        "fr": "m mm mgr p.ex",
        "es": "prof sr sra srta dra ud uds dña p.ej",
        "pt": "prof sr sra srta dra exmo p.ex",
        "it": "prof sig sig.ra sigg dott dott.ssa prof.ssa ing avv geom rag",
        "nl": "prof dhr mevr mw drs ir ing bijv o.a d.w.z",
        "sv": "t.ex bl.a d.v.s s.k fr.o.m t.o.m ca nr kl",
        "da": "f.eks bl.a d.v.s ca nr kl hr",
        "no": "f.eks bl.a d.v.s ca nr kl",
        "fi": "esim ns nk",
        "et": "nt s.t nr pr hr",
        "lv": "piem t.i",
        "lt": "prof pvz t.y doc",
        "pl": "prof np tzw tj mgr inż ul św nr godz",
        "cs": "prof např tzv tj ing mgr sv ul",
        "sk": "prof napr tzv t.j ing mgr sv ul",
        "hu": "prof pl ún kb ifj özv",
        "ro": "prof dl dna nr str",
        "hr": "prof npr tzv tj gosp gđa ul br",
        "sl": "prof npr tj oz t.i",
        "bg": "напр т.е т.нар ул бул проф",
        "ru": "т.е т.н ул проф напр св",
        "uk": "напр т.зв вул проф св",
        "el": "κ κα κκ π.χ δηλ δρ αρ",
        "tr": "prof örn bkz sn doç yrd",
        "id": "prof yth jl bpk sdr tn ny hlm",
        "vi": "tp ths ts pgs gs bs",
        "fil": "gng bb",
        "ar": "د أ",
    }.items()
}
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
    speaker_change: float = 0.0
    speaker_active: float = 3.0

    def base(self, kind: str) -> float:
        return {
            KIND_SENTENCE: 0.0,
            KIND_IN_SPEECH: self.in_speech,
            KIND_SPEAKER: self.speaker_change,
            KIND_CLAUSE: self.clause,
            KIND_PHRASE: self.phrase,
            KIND_WORD: self.word,
        }[kind]

    def cut(self, kind: str, pause: float) -> float:
        return self.base(kind) + self.short_pause * max(0.0, 1.0 - pause / _LONG_PAUSE_SEC)


def _base_language(language: str | None) -> str:
    return (language or "").strip().lower().replace("_", "-").split("-")[0]


def is_abbreviation(word: str, language: str | None = None) -> bool:
    """True for an abbreviation such as ``Dr.`` whose full stop does not end a sentence."""
    core = word.lstrip(_OPENERS).rstrip(".").lower()
    return core in _NOT_SENTENCE_END or core in _NOT_SENTENCE_END_BY_LANGUAGE.get(_base_language(language), ())


def word_ending(word: str, language: str | None = None) -> str:
    """``sentence``, ``clause`` or ``phrase``, from the punctuation the word ends with.

    ``language`` (a code such as ``el`` or ``el-GR``) adds the marks that end a sentence in that
    language only; without it only the marks shared by all languages are used.
    """
    lang = _base_language(language)
    stripped = word.rstrip(_CLOSERS)
    if stripped.endswith(".") and is_abbreviation(stripped, lang):
        return KIND_PHRASE
    if stripped and stripped[-1] in _SENTENCE_END + _SENTENCE_END_BY_LANGUAGE.get(lang, ""):
        return KIND_SENTENCE
    if any(char in word for char in _SENTENCE_MARK_IN_WORD_BY_LANGUAGE.get(lang, "")):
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


def classify_gaps(
    segments: list[tuple[float, float]], words: list[tuple[str, float, float]], language: str | None = None
) -> list[str]:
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
        ending = word_ending(before_word[0], language)
        if across:
            kinds.append(KIND_WORD)
        elif ending == KIND_SENTENCE and starts_lowercase(next_word[0]):
            # "e.g. the", "Dr. smith", or a full stop the ASR put inside a sentence.
            kinds.append(KIND_CLAUSE)
        else:
            kinds.append(ending)
    return kinds


def split_at_sentence_ends(
    segments: list[tuple[float, float]],
    words: list[tuple[str, float, float]],
    min_word_gap: float,
    language: str | None = None,
) -> tuple[list[tuple[float, float]], dict[float, float]]:
    """Split VAD segments between the last word of a sentence and the first word of the next.

    Only where the ASR leaves at least ``min_word_gap`` seconds between the two words; the
    split is in the middle of that gap. Returns the pieces and, for each split time, the gap.
    """
    splits: dict[float, float] = {}
    for (word, _, end), (next_word, next_start, _) in zip(words, words[1:]):
        gap = next_start - end
        if gap >= min_word_gap and word_ending(word, language) == KIND_SENTENCE and not starts_lowercase(next_word):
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


def speakers_at_gap(
    diarization: list[tuple[float, float, str]], gap_start: float, gap_end: float, window: float
) -> tuple[bool, bool]:
    """``(speaker_change, active)`` for the silence ``[gap_start, gap_end]``.

    ``speaker_change``: somebody speaks in the ``window`` seconds before the silence, somebody in
    the ``window`` seconds after it, and nobody in both. ``active``: a speaker segment covers the
    middle of the silence. ``diarization`` is ``(start, end, speaker)`` triples.
    """
    before = {speaker for start, end, speaker in diarization if start < gap_start + 0.05 and end > gap_start - window}
    after = {speaker for start, end, speaker in diarization if start < gap_end + window and end > gap_end - 0.05}
    middle = (gap_start + gap_end) / 2
    active = any(start <= middle <= end for start, end, _ in diarization)
    return bool(before) and bool(after) and before.isdisjoint(after), active


def _segments_near(segments: list[tuple[float, float, str]], reach: float):  # noqa: ANN202
    """A function giving the segments within ``reach`` seconds of a silence, for silences asked in time order."""
    live: list[tuple[float, float, str]] = []
    following = 0

    def near(gap_start: float, gap_end: float) -> list[tuple[float, float, str]]:
        nonlocal live, following
        while following < len(segments) and segments[following][0] < gap_end + reach:
            live.append(segments[following])
            following += 1
        live = [segment for segment in live if segment[1] > gap_start - reach]
        return live

    return near


def plan_chunks(  # noqa: PLR0913
    segments: list[tuple[float, float]],
    kinds: list[str],
    pauses: list[float],
    max_duration: float,
    costs: Costs = Costs(),
    extra: list[float] | None = None,
) -> list[dict]:
    """Group consecutive segments into chunks of at most ``max_duration`` at the lowest total cost.

    ``kinds[k]`` and ``pauses[k]`` describe the gap after segment ``k``; ``extra[k]`` is added to
    the cost of a cut there. A single segment longer than ``max_duration`` is kept as one chunk.
    Returns chunks with ``start``, ``end``, ``kind`` and ``pause``.
    """
    count = len(segments)
    if not count:
        return []
    # best[j]: lowest cost of chunking segments[:j]; a chunk covers segments[first[j]:j].
    best = [0.0] + [float("inf")] * count
    first = [0] * (count + 1)
    for end in range(1, count + 1):
        cut_cost = costs.cut(kinds[end - 1], pauses[end - 1]) + (extra[end - 1] if extra else 0.0) if end < count else 0.0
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


def plan_sentence_chunks(  # noqa: PLR0913
    segments: list[dict[str, float]],
    words: list,
    max_duration: float,
    pause_padding: float = 0.0,
    costs: Costs = Costs(),
    min_word_gap: float = 0.16,
    language: str | None = None,
    diarization: list | None = None,
    speaker_window: float = 0.5,
    speaker_min_turn: float = 0.0,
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
        language: Language code of the recording, for sentence-end marks that are specific to
            one language (Greek ``;``, Armenian ``:``). ``None``: shared marks only.
        diarization: ``(start, end, speaker)`` triples for the whole recording. ``None`` or
            empty: the speakers are not used.
        speaker_window: Seconds on each side of a VAD silence in which the speakers are read.
        speaker_min_turn: Speaker segments shorter than this many seconds do not count as a
            change of speaker.

    Returns:
        Chunks in order, each with ``start``, ``end``, ``cut_kind`` (how the chunk ends:
        ``sentence`` / ``sentence_in_speech`` / ``speaker_change`` / ``clause`` / ``phrase`` /
        ``word``, or ``end`` for the last chunk), ``cut_pause`` (silence after the chunk in seconds, ``None`` for
        the last chunk), ``speech`` (seconds of VAD speech inside the chunk; the rest of the
        chunk is silence) and ``text`` (the words of the chunk).
    """
    pieces = [(float(segment["start"]), float(segment["end"])) for segment in segments]
    timed = sorted(((str(w), float(s), float(e)) for w, s, e in words), key=lambda word: word[1] + word[2])
    splits: dict[float, float] = {}
    if timed and costs.in_speech >= 0:
        pieces, splits = split_at_sentence_ends(pieces, timed, min_word_gap, language)
    kinds = classify_gaps(pieces, timed, language) if timed else [KIND_PHRASE] * (len(pieces) - 1)
    speakers = sorted((float(start), float(end), str(speaker)) for start, end, speaker in diarization or ())
    reach = max(speaker_window, 0.05)
    near = _segments_near(speakers, reach)
    near_turns = _segments_near([s for s in speakers if s[1] - s[0] >= speaker_min_turn], reach)
    pauses = []
    extra = [0.0] * len(kinds)
    for index, ((_, gap_start), (gap_end, _)) in enumerate(zip(pieces, pieces[1:])):
        if gap_start == gap_end and gap_start in splits:
            kinds[index] = KIND_IN_SPEECH
            pauses.append(splits[gap_start])
            continue
        pauses.append(gap_end - gap_start + pause_padding)
        if speakers:
            speaker_change, _ = speakers_at_gap(near_turns(gap_start, gap_end), gap_start, gap_end, speaker_window)
            _, active = speakers_at_gap(near(gap_start, gap_end), gap_start, gap_end, speaker_window)
            if speaker_change and kinds[index] != KIND_WORD and costs.speaker_change >= 0:
                # Only where it is cheaper: a sentence end in a silence already costs nothing.
                if costs.speaker_change < costs.base(kinds[index]):
                    kinds[index] = KIND_SPEAKER
            elif active:
                extra[index] = costs.speaker_active
    chunks = plan_chunks(pieces, kinds, pauses, max_duration, costs, extra)
    return [
        {
            "start": chunk["start"],
            "end": chunk["end"],
            "cut_kind": chunk["kind"],
            "cut_pause": chunk["pause"],
            "speech": round(sum(end - start for start, end in pieces if chunk["start"] <= start and end <= chunk["end"]), 3),
            "text": text,
        }
        for chunk, text in zip(chunks, chunk_texts(chunks, timed))
    ]
