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

import random
import unittest

from nemo_curator.stages.audio.segmentation import sentence_chunking as cs


class TestSentenceChunking(unittest.TestCase):
    """Cuts go to the silences that follow a sentence end."""

    # Segments are 9.8 s of speech with 0.2 s gaps; one word sits at the end of each segment.
    SEGMENTS = [(10.0 * k, 10.0 * k + 9.8) for k in range(6)]

    @staticmethod
    def words(*texts: str) -> list[tuple[str, float, float]]:
        return [(text, 10.0 * k + 9.0, 10.0 * k + 9.7) for k, text in enumerate(texts)]

    def plan(self, kinds: list[str], max_duration: float = 30.0) -> list[tuple[float, float, str]]:
        chunks = cs.plan_chunks(self.SEGMENTS, kinds, [0.4] * 5, max_duration)
        return [(chunk["start"], chunk["end"], chunk["kind"]) for chunk in chunks]

    def test_gap_kinds_follow_the_punctuation_before_the_gap(self) -> None:
        words = self.words("one,", "two.", "Etc.", "four", "five.\"", "Six.")
        words[3] = ("the", 30.1, 39.7)  # lowercase after "Etc.": not a sentence end
        self.assertEqual(cs.classify_gaps(self.SEGMENTS, words), ["clause", "sentence", "clause", "phrase", "sentence"])

    def test_sentence_ends_of_other_scripts_are_recognised(self) -> None:
        for word in (
            "\u0939\u0948\u0964",  # Hindi, danda
            "\u0986\u099b\u09c7\u0965",  # Bengali, double danda
            "\u0647\u0644\u061f",  # Arabic question mark
            "\u06c1\u06d2\u06d4",  # Urdu full stop
            "\u0567\u0589",  # Armenian full stop
            "\u03c4\u03b9\u037e",  # Greek question mark (U+037E)
            "\u179f\u17bd\u179f\u17d4",  # Khmer khan
            "\u1015\u102b\u104b",  # Burmese full stop
            "\u0f56\u0f0e",  # Tibetan double shad
            "\u1290\u12cd\u1362",  # Ethiopic full stop
            "\u3067\u3059\u3002",  # Japanese
            "\u5417\uff1f\u201d",  # Chinese question mark inside a closing quote
        ):
            self.assertEqual(cs.word_ending(word), "sentence", word)
        for word in ("\u0646\u0639\u0645\u060c", "\u1015\u102b\u104a", "\u0f56\u0f0d", "\u0570\u0561\u055d"):
            self.assertEqual(cs.word_ending(word), "clause", word)

    def test_abbreviations_do_not_end_a_sentence(self) -> None:
        for word in ("Dr.", "dr.", "Prof.", "Mrs.", "(Mr.", "e.g.", "St."):
            self.assertEqual(cs.word_ending(word, "en"), "phrase", word)
        for word in ("no.", "etc.", "door.", "U.S.", "3."):
            self.assertEqual(cs.word_ending(word, "en"), "sentence", word)
        self.assertEqual(cs.word_ending("bzw.", "de"), "phrase")
        self.assertEqual(cs.word_ending("z.B.", "de-DE"), "phrase")
        self.assertEqual(cs.word_ending("ca.", "vi"), "sentence")
        self.assertEqual(cs.word_ending("Sra.", "es"), "phrase")
        self.assertEqual(cs.word_ending("prof.", "fr"), "sentence")  # an ordinary word in French
        for word, language in (("Sig.", "it"), ("np.", "pl"), ("t.ex.", "sv"), ("\u043d\u0430\u043f\u0440.", "ru"), ("\u03ba.", "el"), ("TP.", "vi")):
            self.assertEqual(cs.word_ending(word, language), "phrase", word)
            self.assertEqual(cs.word_ending(word, "en"), "sentence", word)
        segments = [(0.0, 5.0), (5.5, 10.0)]
        words = [("Ask", 0.5, 1.0), ("Dr.", 4.0, 4.9), ("Smith.", 5.6, 6.0)]
        self.assertEqual(cs.classify_gaps(segments, words, "en"), ["phrase"])

    def test_marks_that_end_a_sentence_in_one_language_only(self) -> None:
        greek, armenian, question = "\u03c4\u03b9;", "\u0567:", "\u056b\u055e\u0576\u0579"
        self.assertEqual(cs.word_ending(greek), "clause")
        self.assertEqual(cs.word_ending(greek, "el"), "sentence")
        self.assertEqual(cs.word_ending(greek, "el-GR"), "sentence")
        self.assertEqual(cs.word_ending("so;", "en"), "clause")
        self.assertEqual(cs.word_ending(armenian), "clause")
        self.assertEqual(cs.word_ending(armenian, "hy"), "sentence")
        self.assertEqual(cs.word_ending(question), "phrase")
        self.assertEqual(cs.word_ending(question, "hy"), "sentence")
        segments = [{"start": 0.0, "end": 5.0}, {"start": 5.5, "end": 10.0}, {"start": 10.5, "end": 15.0}]
        words = [[greek, 4.0, 4.9], ["\u039d\u03b1\u03b9", 5.6, 6.0], ["\u03bd\u03b1\u03b9", 9.0, 9.9], ["\u03ba\u03b1\u03b9", 10.6, 11.0]]
        kinds = [c["cut_kind"] for c in cs.plan_sentence_chunks(segments, words, 6.0, language="el")]
        self.assertEqual(kinds, ["sentence", "phrase", "end"])

    def test_word_timed_across_a_gap_is_the_worst_cut(self) -> None:
        segments = [(0.0, 5.0), (5.3, 10.0)]
        self.assertEqual(cs.classify_gaps(segments, [("end.", 4.0, 4.9), ("Next", 5.4, 6.0)]), ["sentence"])
        self.assertEqual(cs.classify_gaps(segments, [("long.", 4.0, 5.6), ("Next", 5.7, 6.0)]), ["word"])

    def test_gap_with_no_word_on_one_side_cuts_nothing(self) -> None:
        self.assertEqual(cs.classify_gaps(self.SEGMENTS[:3], [("mid", 12.0, 12.5)]), ["sentence", "sentence"])

    def test_cuts_wait_for_the_sentence_end_instead_of_filling_the_chunk(self) -> None:
        # Filling to 30 s would cut inside a phrase, after the third segment.
        self.assertEqual(
            self.plan(["phrase", "sentence", "phrase", "phrase", "sentence"]),
            [(0.0, 19.8, "sentence"), (20.0, 49.8, "sentence"), (50.0, 59.8, "end")],
        )

    def test_unavoidable_phrase_cut_does_not_add_chunks(self) -> None:
        # 40 s without a sentence end must be cut once; cutting at the sentence end too would not help.
        self.assertEqual(
            self.plan(["phrase", "sentence", "phrase", "phrase", "phrase"]),
            [(0.0, 29.8, "phrase"), (30.0, 59.8, "end")],
        )

    def test_sentences_are_packed_up_to_the_maximum(self) -> None:
        self.assertEqual(self.plan(["sentence"] * 5), [(0.0, 29.8, "sentence"), (30.0, 59.8, "end")])

    def test_clause_is_preferred_to_a_cut_inside_a_phrase(self) -> None:
        self.assertEqual(
            self.plan(["phrase", "clause", "phrase", "phrase", "phrase"], max_duration=40.0),
            [(0.0, 19.8, "clause"), (20.0, 59.8, "end")],
        )

    def test_segment_longer_than_the_maximum_stays_whole(self) -> None:
        chunks = cs.plan_chunks([(0.0, 50.0), (51.0, 60.0)], ["phrase"], [1.2], 30.0)
        self.assertEqual([(c["start"], c["end"]) for c in chunks], [(0.0, 50.0), (51.0, 60.0)])
        self.assertEqual(chunks[0]["pause"], 1.2)

    def test_longer_pause_wins_between_equal_cuts(self) -> None:
        segments = [(0.0, 10.0), (10.2, 20.0), (21.5, 31.0)]
        chunks = cs.plan_chunks(segments, ["sentence", "sentence"], [0.4, 1.7], 30.0)
        self.assertEqual([(c["start"], c["end"]) for c in chunks], [(0.0, 20.0), (21.5, 31.0)])

    def test_every_segment_is_in_exactly_one_chunk(self) -> None:
        rng = random.Random(0)
        for _ in range(50):
            segments, time = [], 0.0
            for _ in range(rng.randint(1, 60)):
                start = time + rng.choice([0.05, 0.3, 1.5])
                time = start + rng.uniform(0.3, 35.0)
                segments.append((start, time))
            kinds = [rng.choice(["sentence", "clause", "phrase", "word"]) for _ in segments[1:]]
            kinds = [rng.choice(["sentence", "sentence_in_speech", "clause", "phrase", "word"]) for _ in segments[1:]]
            chunks = cs.plan_chunks(segments, kinds, [rng.uniform(0.0, 2.0) for _ in kinds], 30.0)
            starts = {start for start, _ in segments}
            covered = [seg for chunk in chunks for seg in segments if chunk["start"] <= seg[0] and seg[1] <= chunk["end"]]
            self.assertEqual(covered, segments)
            self.assertTrue(all(chunk["start"] in starts for chunk in chunks))
            for chunk in chunks:
                inside = [seg for seg in segments if chunk["start"] <= seg[0] and seg[1] <= chunk["end"]]
                self.assertTrue(len(inside) == 1 or chunk["end"] - chunk["start"] <= 30.0)

    def test_segment_is_split_between_sentences_only_where_words_leave_a_gap(self) -> None:
        words = [("One.", 1.0, 2.0), ("Two.", 2.3, 3.0), ("Three", 3.05, 4.0), ("four.", 4.1, 5.0), ("and", 5.4, 6.0),
                 ("five.", 6.1, 9.9), ("Six", 10.3, 11.0)]
        pieces, splits = cs.split_at_sentence_ends([(0.5, 10.0), (10.2, 12.0)], words, min_word_gap=0.16)
        # "Two."->"Three" is too close, "four."->"and" is not a sentence end, "five."->"Six" is a VAD silence.
        self.assertEqual(pieces, [(0.5, 2.15), (2.15, 10.0), (10.2, 12.0)])
        self.assertEqual({time: round(gap, 2) for time, gap in splits.items()}, {2.15: 0.3})

    def test_cut_without_a_silence_is_used_only_when_no_sentence_ends_in_one(self) -> None:
        segments = [(0.0, 12.0), (12.0, 24.0), (24.3, 36.0), (36.0, 48.0)]
        pauses = [0.2, 0.5, 0.2]
        chunks = cs.plan_chunks(segments, ["sentence_in_speech", "sentence", "sentence_in_speech"], pauses, 30.0)
        self.assertEqual([(c["start"], c["end"], c["kind"]) for c in chunks], [(0.0, 24.0, "sentence"), (24.3, 48.0, "end")])
        chunks = cs.plan_chunks(segments, ["sentence_in_speech", "phrase", "sentence_in_speech"], pauses, 30.0)
        self.assertEqual([c["kind"] for c in chunks], ["sentence_in_speech", "sentence_in_speech", "end"])

    def test_words_are_assigned_to_chunks_once(self) -> None:
        chunks = [{"start": 0.0, "end": 9.8}, {"start": 10.0, "end": 19.8}]
        words = [("a", 1.0, 1.2), ("b.", 9.7, 9.85), ("C", 9.95, 10.2), ("d", 25.0, 25.5)]
        self.assertEqual(cs.chunk_texts(chunks, words), ["a b.", "C d"])

    def test_plan_sentence_chunks_from_vad_segments_and_words(self) -> None:
        segments = [{"start": 0.5, "end": 9.0}, {"start": 9.4, "end": 22.0}, {"start": 23.4, "end": 30.0},
                    {"start": 30.3, "end": 51.0}, {"start": 52.5, "end": 70.0}]
        words = [[text, end - 0.6, end - 0.1] for text, end in
                 zip(["so", "done.", "Then,", "over.", "Bye."], [9.0, 22.0, 30.0, 51.0, 70.0])]
        chunks = cs.plan_sentence_chunks(segments, words, 30.0, pause_padding=0.2)
        # Filling to 30 s would cut after "Then," (0.5-30.0).
        self.assertEqual([(c["start"], c["end"]) for c in chunks], [(0.5, 22.0), (23.4, 51.0), (52.5, 70.0)])
        self.assertEqual([c["cut_kind"] for c in chunks], ["sentence", "sentence", "end"])
        self.assertEqual([c["cut_pause"] for c in chunks], [1.6, 1.7, None])
        self.assertEqual([c["text"] for c in chunks], ["so done.", "Then, over.", "Bye."])

    def test_plan_sentence_chunks_cuts_between_sentences_when_there_is_no_silence(self) -> None:
        segments = [{"start": 0.0, "end": 29.0}, {"start": 29.0, "end": 50.0}]  # Silero's forced split at 29 s
        words = [["One.", 1.0, 19.8], ["Two", 20.2, 35.0], ["three.", 35.1, 49.0]]
        chunks = cs.plan_sentence_chunks(segments, words, 30.0, pause_padding=0.2)
        self.assertEqual([(c["start"], c["end"], c["cut_kind"]) for c in chunks],
                         [(0.0, 20.0, "sentence_in_speech"), (20.0, 50.0, "end")])
        self.assertAlmostEqual(chunks[0]["cut_pause"], 0.4)
        only_silences = cs.plan_sentence_chunks(segments, words, 30.0, 0.2, costs=cs.Costs(in_speech=-1))
        self.assertEqual([(c["start"], c["end"], c["cut_kind"]) for c in only_silences],
                         [(0.0, 29.0, "word"), (29.0, 50.0, "end")])

    def test_plan_sentence_chunks_without_words_groups_by_pause(self) -> None:
        segments = [{"start": 0.0, "end": 10.0}, {"start": 10.1, "end": 20.0}, {"start": 22.0, "end": 31.0}]
        chunks = cs.plan_sentence_chunks(segments, [], 30.0, pause_padding=0.2)
        self.assertEqual([(c["start"], c["end"], c["text"]) for c in chunks], [(0.0, 20.0, ""), (22.0, 31.0, "")])
        self.assertEqual(cs.plan_sentence_chunks([], [], 30.0), [])

    def test_speech_time_excludes_the_silence_inside_a_chunk(self) -> None:
        # A listening stretch: 1 s of speech, 20 s of silence, 9 s of speech, all in one chunk.
        segments = [{"start": 0.0, "end": 9.8}, {"start": 30.0, "end": 31.0}, {"start": 40.0, "end": 49.0}]
        words = [("Hi.", 9.0, 9.7), ("Mhm.", 30.2, 30.8), ("Ok.", 48.0, 48.9)]
        chunks = cs.plan_sentence_chunks(segments, words, 60.0, 0.2)
        self.assertEqual(len(chunks), 1)
        self.assertEqual((chunks[0]["start"], chunks[0]["end"]), (0.0, 49.0))
        self.assertAlmostEqual(chunks[0]["speech"], 19.8)

    # Four segments of 9.8 s with 0.2 s gaps; the words say nothing about where a sentence ends.
    FOUR = [{"start": 10.0 * k, "end": 10.0 * k + 9.8} for k in range(4)]

    def test_silence_between_two_speakers_is_a_free_cut(self) -> None:
        words = [(text, 10.0 * k + 9.0, 10.0 * k + 9.7) for k, text in enumerate(["so", "and", "then", "end."])]
        diarization = [(0.0, 19.8, "A"), (20.0, 39.8, "B")]
        chunks = cs.plan_sentence_chunks(self.FOUR, words, 30.0, 0.2, diarization=diarization)
        self.assertEqual(
            [(c["start"], c["end"], c["cut_kind"]) for c in chunks],
            [(0.0, 19.8, "speaker_change"), (20.0, 39.8, "end")],
        )
        # Without the speakers every silence is inside a phrase.
        plain = cs.plan_sentence_chunks(self.FOUR, words, 30.0, 0.2)
        self.assertEqual(plain[0]["cut_kind"], "phrase")
        # A sentence end between two speakers keeps its kind.
        words[1:3] = [("and.", 19.0, 19.7), ("Then", 29.0, 29.7)]
        chunks = cs.plan_sentence_chunks(self.FOUR, words, 30.0, 0.2, diarization=diarization)
        self.assertEqual([c["cut_kind"] for c in chunks], ["sentence", "end"])

    def test_silence_where_a_speaker_is_active_costs_more(self) -> None:
        segments = self.FOUR[:3]
        words = [(text, 10.0 * k + 9.0, 10.0 * k + 9.7) for k, text in enumerate(["a,", "b,", "c."])]
        # One cut is needed; both silences follow a clause end. The diarizer hears speech in one of them.
        through_first = [(0.0, 15.0, "A"), (20.0, 29.8, "A")]
        chunks = cs.plan_sentence_chunks(segments, words, 25.0, 0.2, diarization=through_first)
        self.assertEqual([(c["start"], c["end"]) for c in chunks], [(0.0, 19.8), (20.0, 29.8)])
        through_second = [(0.0, 9.8, "A"), (10.0, 25.0, "A")]
        chunks = cs.plan_sentence_chunks(segments, words, 25.0, 0.2, diarization=through_second)
        self.assertEqual([(c["start"], c["end"]) for c in chunks], [(0.0, 9.8), (10.0, 29.8)])

    def test_speaker_change_does_not_cut_a_word(self) -> None:
        segments = self.FOUR[:2]
        words = [("a", 1.0, 2.0), ("long", 9.0, 10.9), ("end.", 19.0, 19.7)]
        chunks = cs.plan_sentence_chunks(segments, words, 15.0, 0.2, diarization=[(0.0, 9.8, "A"), (10.0, 19.8, "B")])
        self.assertEqual([c["cut_kind"] for c in chunks], ["word", "end"])

    def test_empty_diarization_changes_nothing(self) -> None:
        words = [(text, 10.0 * k + 9.0, 10.0 * k + 9.7) for k, text in enumerate(["so,", "and.", "Then", "end."])]
        self.assertEqual(
            cs.plan_sentence_chunks(self.FOUR, words, 30.0, 0.2, diarization=[]),
            cs.plan_sentence_chunks(self.FOUR, words, 30.0, 0.2),
        )

    def test_short_speaker_segment_is_not_a_change_of_speaker(self) -> None:
        words = [(text, 10.0 * k + 9.0, 10.0 * k + 9.7) for k, text in enumerate(["so", "and", "then", "end."])]
        # B only says "Mhm" after the second segment; A goes on.
        diarization = [(0.0, 19.8, "A"), (20.0, 20.4, "B"), (20.6, 39.8, "A")]
        chunks = cs.plan_sentence_chunks(self.FOUR, words, 30.0, 0.2, diarization=diarization)
        self.assertEqual(chunks[0]["cut_kind"], "speaker_change")
        chunks = cs.plan_sentence_chunks(self.FOUR, words, 30.0, 0.2, diarization=diarization, speaker_min_turn=1.0)
        self.assertEqual(chunks[0]["cut_kind"], "phrase")

    def test_speaker_change_cost_is_used_only_where_it_is_cheaper(self) -> None:
        words = [(text, 10.0 * k + 9.0, 10.0 * k + 9.7) for k, text in enumerate(["so", "and,", "then", "end."])]
        diarization = [(0.0, 19.8, "A"), (20.0, 39.8, "B")]

        def first_kind(cost: float) -> str:
            costs = cs.Costs(speaker_change=cost)
            return cs.plan_sentence_chunks(self.FOUR, words, 30.0, 0.2, costs, diarization=diarization)[0]["cut_kind"]

        self.assertEqual(first_kind(3.0), "speaker_change")  # below the clause cost
        self.assertEqual(first_kind(8.0), "clause")
        self.assertEqual(first_kind(-1.0), "clause")  # off
