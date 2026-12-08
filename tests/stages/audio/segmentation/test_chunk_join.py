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

import unittest

from nemo_curator.stages.audio.segmentation import chunk_join as cj


def chunk(offset: float, duration: float, text: str, **extra: object) -> dict:
    return {"original_audio_filepath": "rec.flac", "offset": offset, "duration": duration, "text": text, **extra}


class TestChunkJoin(unittest.TestCase):
    """Chunk rows of a recording are joined in time order and judged as one recording."""

    def test_joined_in_time_order(self) -> None:
        rows = [chunk(60.0, 10.0, "Second."), chunk(0.0, 10.0, "First.")]
        out = cj.join_recording(rows, "text")
        self.assertEqual(out["text"], "First. Second.")
        self.assertTrue(out["complete"])
        self.assertEqual(out["num_chunks"], 2)

    def test_flagged_chunk_is_a_missing_span(self) -> None:
        rows = [chunk(0.0, 10.0, "First."), chunk(10.0, 50.0, "", _skipme="Hallucination:X"), chunk(60.0, 5.0, "Last.")]
        out = cj.join_recording(rows, "text")
        self.assertEqual(out["text"], "First. Last.")
        self.assertFalse(out["complete"])
        self.assertEqual(out["missing_spans"], [[10.0, 60.0, "Hallucination:X"]])

    def test_sparse_backchannels_are_recovered(self) -> None:
        notes = {"WhisperHallucination_asr": "hallucination (repeated_ngrams)"}
        flagged = chunk(10.0, 50.0, "", _skipme="Hallucination:X", raw="Mhm. Yeah. Mhm. Mhm. Yeah.", additional_notes=notes)
        out = cj.join_recording([chunk(0.0, 10.0, "First."), flagged], "text", recover_text_key="raw")
        self.assertEqual(out["text"], "First. Mhm. Yeah. Mhm. Mhm. Yeah.")
        self.assertTrue(out["complete"])
        self.assertEqual(out["num_recovered_chunks"], 1)

    def test_dense_repetition_and_other_reasons_are_not_recovered(self) -> None:
        loop = chunk(0.0, 2.0, "", _skipme="Hallucination:X", raw="yes yes yes yes yes yes",
                     additional_notes={"s": "hallucination (repeated_ngrams)"})
        phrase = chunk(2.0, 30.0, "", _skipme="Hallucination:X", raw="Thank you.",
                       additional_notes={"s": "hallucination (phrase_match)"})
        out = cj.join_recording([loop, phrase], "text", recover_text_key="raw")
        self.assertEqual(out["text"], "")
        self.assertEqual(out["num_recovered_chunks"], 0)
        self.assertEqual(len(out["missing_spans"]), 2)

    def test_char_rate_is_over_the_recording(self) -> None:
        # One talking chunk and one listening chunk: the listening chunk alone is far below 2 chars/s.
        talk = chunk(0.0, 10.0, "a" * 100, speech_duration=9.0)
        listen = chunk(10.0, 50.0, "Mhm.", speech_duration=1.0)
        self.assertLess(cj.char_count("Mhm.") / 50.0, 2.0)
        out = cj.join_recording([talk, listen], "text", min_char_rate=2.0)
        self.assertEqual(out["char_rate_basis"], "speech")
        self.assertAlmostEqual(out["char_rate"], 104 / 10.0)
        self.assertFalse(out["low_char_rate"])
        no_speech = cj.join_recording([chunk(0.0, 10.0, "a" * 100), chunk(10.0, 50.0, "Mhm.")], "text", min_char_rate=2.0)
        self.assertEqual(no_speech["char_rate_basis"], "duration")
        self.assertAlmostEqual(no_speech["char_rate"], round(104 / 60.0, 2))
        self.assertTrue(no_speech["low_char_rate"])

    def test_recordings_are_kept_apart(self) -> None:
        rows = [chunk(0.0, 5.0, "A."), {"audio_filepath": "other.flac", "offset": 0.0, "duration": 5.0, "text": "B."}]
        out = cj.join_chunks(rows, "text")
        self.assertEqual([(r["recording"], r["text"]) for r in out], [("other.flac", "B."), ("rec.flac", "A.")])


if __name__ == "__main__":
    unittest.main()
