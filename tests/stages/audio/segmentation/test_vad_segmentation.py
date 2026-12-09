# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pickle
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from nemo_curator.backends.utils import RayStageSpecKeys
from nemo_curator.stages.audio.segmentation.silero_tensorrt import TensorRTSileroModel
from nemo_curator.stages.audio.segmentation.vad_segmentation import VADSegmentationStage, merge_speech_segments
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask


@pytest.mark.gpu
class TestVADSegmentationStage:
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_onnx_backend_loads_official_silero_model(self, mock_load_vad: MagicMock) -> None:
        mock_model = MagicMock()
        mock_load_vad.return_value = mock_model

        stage = VADSegmentationStage(backend="onnx")
        stage.setup()

        mock_load_vad.assert_called_once_with(onnx=True, opset_version=16)
        assert stage._device == torch.device("cpu")
        mock_model.to.assert_not_called()

    def test_rejects_unknown_backend(self) -> None:
        with pytest.raises(ValueError, match="Unsupported Silero backend"):
            VADSegmentationStage(backend="openvino")  # type: ignore[arg-type]

    def test_tensorrt_backend_requires_engine_path(self) -> None:
        with pytest.raises(ValueError, match="tensorrt_engine_path is required"):
            VADSegmentationStage(backend="tensorrt")

    @patch("nemo_curator.stages.audio.segmentation.silero_tensorrt.TensorRTSileroModel")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.torch.cuda.is_available", return_value=True)
    def test_tensorrt_backend_loads_persistent_gpu_model(
        self,
        mock_cuda: MagicMock,
        mock_trt_model: MagicMock,
    ) -> None:
        assert mock_cuda.return_value is True
        model = MagicMock()
        mock_trt_model.return_value = model
        stage = VADSegmentationStage(
            backend="tensorrt",
            tensorrt_engine_path="/models/silero.plan",
            resources=Resources(cpus=1, gpus=1),
        )

        stage.setup()

        mock_trt_model.assert_called_once_with("/models/silero.plan")
        assert stage._vad_model is model
        assert stage._device == torch.device("cuda")

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_process_returns_segments(self, mock_load_vad: MagicMock, mock_get_ts: MagicMock) -> None:
        mock_model = MagicMock()
        mock_load_vad.return_value = mock_model

        sr = 48000
        mock_get_ts.return_value = [
            {"start": 0, "end": sr * 3},
            {"start": sr * 5, "end": sr * 8},
        ]

        waveform = torch.randn(1, sr * 10)
        task = AudioTask(
            data={"waveform": waveform, "sample_rate": sr},
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage(min_duration_sec=1.0, max_duration_sec=30.0)
        stage.setup()
        result = stage.process(task)

        assert isinstance(result, list)
        assert len(result) == 2
        for seg in result:
            assert isinstance(seg, AudioTask)
            assert "waveform" in seg.data
            assert "start_ms" in seg.data
            assert "end_ms" in seg.data
            assert "segment_num" in seg.data
            assert "duration_sec" in seg.data

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_process_output_keys(self, mock_load_vad: MagicMock, mock_get_ts: MagicMock) -> None:
        mock_load_vad.return_value = MagicMock()

        sr = 48000
        mock_get_ts.return_value = [{"start": 0, "end": sr * 5}]

        waveform = torch.randn(1, sr * 10)
        task = AudioTask(
            data={"waveform": waveform, "sample_rate": sr},
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage(min_duration_sec=1.0)
        stage.setup()
        result = stage.process(task)

        assert result[0].data["start_ms"] == 0
        assert result[0].data["segment_num"] == 0
        assert result[0].data["duration_sec"] > 0
        assert result[0].data["sample_rate"] == sr

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_empty_speech_returns_empty(self, mock_load_vad: MagicMock, mock_get_ts: MagicMock) -> None:
        mock_load_vad.return_value = MagicMock()
        mock_get_ts.return_value = []

        waveform = torch.randn(1, 48000 * 5)
        task = AudioTask(
            data={"waveform": waveform, "sample_rate": 48000},
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage()
        stage.setup()
        result = stage.process(task)

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0].data.get("vad_empty") is True
        # Full-file waveform must be dropped so downstream GPU stages skip it (avoids OOM).
        assert result[0].data.get("waveform") is None
        assert result[0].data.get("duration_sec") == pytest.approx(5.0, abs=0.1)

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_read_error_passthrough(self, mock_load_vad: MagicMock, mock_get_ts: MagicMock) -> None:
        mock_load_vad.return_value = MagicMock()

        task = AudioTask(
            data={
                "read_error": True,
                "audio_filepath": "s3://bucket/broken.m4a",
                "original_file": "s3://bucket/broken.m4a",
            },
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage()
        stage.setup()
        result = stage.process(task)

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0].data.get("read_error") is True
        assert result[0].data.get("waveform") is None
        mock_get_ts.assert_not_called()

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_vad_exception_emits_read_error_placeholder(
        self, mock_load_vad: MagicMock, mock_get_ts: MagicMock
    ) -> None:
        mock_load_vad.return_value = MagicMock()
        # A crash during segmentation must not silently drop the recording, or its
        # shard would never reach shard_total and .jsonl.done would never be written.
        mock_get_ts.side_effect = RuntimeError("boom")

        waveform = torch.randn(1, 48000 * 5)
        task = AudioTask(
            data={
                "waveform": waveform,
                "sample_rate": 48000,
                "audio_filepath": "s3://bucket/x.wav",
                "original_file": "s3://bucket/x.wav",
            },
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage(min_duration_sec=1.0)
        stage.setup()
        result = stage.process(task)

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0].data.get("read_error") is True
        assert result[0].data.get("waveform") is None

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_segment_numbering(self, mock_load_vad: MagicMock, mock_get_ts: MagicMock) -> None:
        mock_load_vad.return_value = MagicMock()

        sr = 48000
        mock_get_ts.return_value = [
            {"start": 0, "end": sr * 2},
            {"start": sr * 3, "end": sr * 5},
            {"start": sr * 6, "end": sr * 8},
        ]

        waveform = torch.randn(1, sr * 10)
        task = AudioTask(
            data={"waveform": waveform, "sample_rate": sr},
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage(min_duration_sec=0.5)
        stage.setup()
        result = stage.process(task)

        assert len(result) == 3
        for i, seg in enumerate(result):
            assert seg.data["segment_num"] == i

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_merge_max_duration_packs_segments_into_chunks(
        self, mock_load_vad: MagicMock, mock_get_ts: MagicMock
    ) -> None:
        mock_load_vad.return_value = MagicMock()

        sr = 16000
        mock_get_ts.return_value = [
            {"start": 0, "end": sr * 10},
            {"start": sr * 12, "end": sr * 20},
            {"start": sr * 22, "end": sr * 35},
            {"start": sr * 37, "end": sr * 40},
        ]

        task = AudioTask(
            data={"waveform": torch.randn(1, sr * 45), "sample_rate": sr},
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage(min_duration_sec=0.5, merge_max_duration_sec=30.0)
        stage.setup()
        result = stage.process(task)

        assert [(seg.data["start_ms"], seg.data["end_ms"]) for seg in result] == [(0, 20000), (22000, 40000)]
        assert [seg.data["segment_num"] for seg in result] == [0, 1]
        # A chunk keeps the pause between the segments it merged.
        assert result[0].data["waveform"].shape[-1] == sr * 20

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_sentence_max_duration_ends_chunks_at_sentence_ends(
        self, mock_load_vad: MagicMock, mock_get_ts: MagicMock
    ) -> None:
        mock_load_vad.return_value = MagicMock()

        sr = 16000
        mock_get_ts.return_value = [
            {"start": 0, "end": sr * 10},
            {"start": sr * 12, "end": sr * 20},
            {"start": sr * 22, "end": sr * 28},
            {"start": sr * 29, "end": sr * 40},
        ]
        # Filling to 30 s would cut after "and" (28 s); the sentence ends at 20 s.
        words = [["so", 9.0, 9.8], ["done.", 19.0, 19.8], ["And", 27.0, 27.8], ["over.", 39.0, 39.8]]
        task = AudioTask(
            data={"waveform": torch.randn(1, sr * 45), "sample_rate": sr, "word_timestamps": words},
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage(
            min_duration_sec=0.5, speech_pad_ms=100, sentence_max_duration_sec=30.0, resources=Resources(cpus=1.0)
        )
        stage.setup()
        result = stage.process(task)

        assert [(seg.data["start_ms"], seg.data["end_ms"]) for seg in result] == [(0, 20000), (22000, 40000)]
        assert [seg.data["cut_kind"] for seg in result] == ["sentence", "end"]
        assert [seg.data["cut_pause"] for seg in result] == [2.2, None]
        assert [seg.data["chunk_asr_text"] for seg in result] == ["so done.", "And over."]
        assert all("word_timestamps" not in seg.data for seg in result)

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_sentence_max_duration_without_words_fails_the_run(
        self, mock_load_vad: MagicMock, mock_get_ts: MagicMock
    ) -> None:
        mock_load_vad.return_value = MagicMock()
        mock_get_ts.return_value = [{"start": 0, "end": 16000}]
        task = AudioTask(data={"waveform": torch.randn(1, 32000), "sample_rate": 16000}, task_id="t", dataset_name="t")
        stage = VADSegmentationStage(sentence_max_duration_sec=30.0, resources=Resources(cpus=1.0))
        stage.setup()
        with pytest.raises(ValueError, match="run WordTimestampsStage before"):
            stage.process(task)

    def test_rejects_sentence_and_merge_chunking_together(self) -> None:
        with pytest.raises(ValueError, match="two chunking rules"):
            VADSegmentationStage(sentence_max_duration_sec=30.0, merge_max_duration_sec=30.0)

    @staticmethod
    def _planner_task(seconds: int, pauses: list[tuple[float, float]], diar: list[dict] | None) -> tuple:
        """A fake Silero model that hears speech everywhere except in ``pauses``, and a task for it."""
        sr = 16000
        probabilities = torch.full((1, seconds * sr // 512), 0.9)
        for start, end in pauses:
            probabilities[0, int(start / 0.032) : int(end / 0.032)] = 0.01
        model = MagicMock()
        model.audio_forward.return_value = probabilities
        data = {"waveform": torch.randn(1, seconds * sr), "sample_rate": sr}
        if diar is not None:
            data["diar_segments"] = diar
        return model, AudioTask(data=data, task_id="test", dataset_name="test")

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_planner_cuts_in_pauses_and_keeps_chunks_under_the_limit(self, mock_load_vad: MagicMock) -> None:
        diar = [
            {"start": 0.0, "end": 30.0, "speaker": "A"},
            {"start": 31.0, "end": 62.0, "speaker": "B"},
            {"start": 63.5, "end": 100.0, "speaker": "A"},
        ]
        mock_load_vad.return_value, task = self._planner_task(100, [(30.0, 31.0), (62.0, 63.5)], diar)

        stage = VADSegmentationStage(planner_max_duration_sec=40.0, resources=Resources(cpus=1.0))
        stage.setup()
        result = stage.process(task)

        spans = [(seg.data["start_ms"] / 1000, seg.data["end_ms"] / 1000) for seg in result]
        assert len(spans) == 3
        assert all(end - start <= 40.0 for start, end in spans)
        # The chunks tile the recording and both cuts lie inside a pause.
        assert spans[0][0] == 0.0
        assert spans[-1][1] == 100.0
        assert spans[0][1] == spans[1][0]
        assert spans[1][1] == spans[2][0]
        assert 30.0 <= spans[0][1] <= 31.0
        assert 62.0 <= spans[1][1] <= 63.5
        # Each chunk holds one speaker turn: the cuts fall between the turns.
        assert [seg.data["num_speakers"] for seg in result] == [1, 1, 1]

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_planner_leaves_long_silence_out(self, mock_load_vad: MagicMock) -> None:
        diar = [{"start": 0.0, "end": 20.0, "speaker": "A"}, {"start": 45.0, "end": 70.0, "speaker": "A"}]
        mock_load_vad.return_value, task = self._planner_task(70, [(20.0, 45.0)], diar)

        stage = VADSegmentationStage(planner_max_duration_sec=40.0, resources=Resources(cpus=1.0))
        stage.setup()
        result = stage.process(task)

        spans = [(seg.data["start_ms"] / 1000, seg.data["end_ms"] / 1000) for seg in result]
        assert len(spans) == 2
        assert spans[0][0] == 0.0
        assert 20.0 <= spans[0][1] <= 21.0
        assert 44.0 <= spans[1][0] <= 45.0
        assert spans[1][1] == 70.0

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_planner_without_speech_marks_the_recording_empty(self, mock_load_vad: MagicMock) -> None:
        mock_load_vad.return_value, task = self._planner_task(60, [(0.0, 60.0)], [])

        stage = VADSegmentationStage(planner_max_duration_sec=40.0, resources=Resources(cpus=1.0))
        stage.setup()
        result = stage.process(task)

        assert len(result) == 1
        assert result[0].data["vad_empty"] is True

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_planner_without_diarization_fails_the_run(self, mock_load_vad: MagicMock) -> None:
        mock_load_vad.return_value, task = self._planner_task(30, [], None)
        stage = VADSegmentationStage(planner_max_duration_sec=40.0, resources=Resources(cpus=1.0))
        stage.setup()
        with pytest.raises(ValueError, match="run InferenceSortformerStage before"):
            stage.process(task)

    def test_rejects_planner_with_another_chunking_rule(self) -> None:
        with pytest.raises(ValueError, match="three chunking rules"):
            VADSegmentationStage(planner_max_duration_sec=40.0, sentence_max_duration_sec=40.0)
        with pytest.raises(ValueError, match="three chunking rules"):
            VADSegmentationStage(planner_max_duration_sec=40.0, merge_max_duration_sec=40.0)
        with pytest.raises(ValueError, match="TensorRT"):
            VADSegmentationStage(planner_max_duration_sec=40.0, backend="tensorrt", tensorrt_engine_path="x.plan")

    @staticmethod
    def _activity(seconds: int, pauses: list[tuple[float, float]]) -> np.ndarray:
        """Speech probability per 10 ms frame, as the activity head of a diarization model gives it."""
        activity = np.full(seconds * 100, 0.95, dtype=np.float32)
        for start, end in pauses:
            activity[int(start * 100) : int(end * 100)] = 0.01
        return activity

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_stored_probabilities_and_speakers_drive_the_sentence_rule(self, mock_load_vad: MagicMock) -> None:
        sr = 16000
        # No word ends a sentence before the last one; the speaker changes in the silence at 20-22 s.
        words = [["so", 9.0, 9.8], ["done", 19.0, 19.8], ["And", 27.0, 27.8], ["over.", 39.0, 39.8]]
        task = AudioTask(
            data={
                "waveform": torch.randn(1, sr * 45),
                "sample_rate": sr,
                "word_timestamps": words,
                "diar_segments": [
                    {"start": 0.0, "end": 20.0, "speaker": "A"},
                    {"start": 22.0, "end": 40.0, "speaker": "B"},
                ],
                "speech_activity": self._activity(45, [(10.0, 12.0), (20.0, 22.0), (28.0, 29.0), (40.0, 45.0)]),
            },
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage(
            min_interval_ms=300,
            min_duration_sec=0.25,
            speech_pad_ms=100,
            sentence_max_duration_sec=30.0,
            sentence_speakers=True,
            speech_probability_key="speech_activity",
            resources=Resources(cpus=1.0),
        )
        stage.setup()
        result = stage.process(task)

        mock_load_vad.assert_not_called()
        assert [seg.data["cut_kind"] for seg in result] == ["speaker_change", "end"]
        spans = [(seg.data["start_ms"] / 1000, seg.data["end_ms"] / 1000) for seg in result]
        assert spans[0] == pytest.approx((0.0, 20.1), abs=0.15)
        assert spans[1] == pytest.approx((21.9, 40.1), abs=0.15)
        assert [seg.data["num_speakers"] for seg in result] == [1, 1]
        assert all("speech_activity" not in seg.data for seg in result)

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_stored_probabilities_drive_the_planner(self, mock_load_vad: MagicMock) -> None:
        sr = 16000
        task = AudioTask(
            data={
                "waveform": torch.randn(1, sr * 100),
                "sample_rate": sr,
                "diar_segments": [
                    {"start": 0.0, "end": 30.0, "speaker": "A"},
                    {"start": 31.0, "end": 62.0, "speaker": "B"},
                    {"start": 63.5, "end": 100.0, "speaker": "A"},
                ],
                "speech_activity": self._activity(100, [(30.0, 31.0), (62.0, 63.5)]),
            },
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage(
            planner_max_duration_sec=40.0,
            planner_min_pause_sec=0.3,
            speech_probability_key="speech_activity",
            resources=Resources(cpus=1.0),
        )
        stage.setup()
        result = stage.process(task)

        mock_load_vad.assert_not_called()
        spans = [(seg.data["start_ms"] / 1000, seg.data["end_ms"] / 1000) for seg in result]
        assert len(spans) == 3
        assert spans[0][0] == 0.0
        assert spans[-1][1] == 100.0
        assert 30.0 <= spans[0][1] <= 31.0
        assert 62.0 <= spans[1][1] <= 63.5
        assert all("speech_activity" not in seg.data for seg in result)

    def test_missing_stored_probabilities_fail_the_run(self) -> None:
        task = AudioTask(data={"waveform": torch.randn(1, 32000), "sample_rate": 16000}, task_id="t", dataset_name="t")
        stage = VADSegmentationStage(speech_probability_key="speech_activity", resources=Resources(cpus=1.0))
        stage.setup()
        with pytest.raises(ValueError, match="store_activity=True"):
            stage.process(task)

    def test_rejects_speaker_and_stored_probability_options_it_cannot_use(self) -> None:
        with pytest.raises(ValueError, match="requires sentence_max_duration_sec"):
            VADSegmentationStage(sentence_speakers=True)
        with pytest.raises(ValueError, match="TensorRT"):
            VADSegmentationStage(
                speech_probability_key="speech_activity", backend="tensorrt", tensorrt_engine_path="x"
            )

    def test_rejects_invalid_merge_pause_tiers(self) -> None:
        with pytest.raises(ValueError, match="requires merge_max_duration_sec"):
            VADSegmentationStage(merge_pause_tiers_sec=(1.5,))
        with pytest.raises(ValueError, match="longest first"):
            VADSegmentationStage(merge_max_duration_sec=30.0, merge_pause_tiers_sec=(1.0, 1.5))

    def test_rejects_non_positive_merge_max_duration(self) -> None:
        with pytest.raises(ValueError, match="merge_max_duration_sec must be positive"):
            VADSegmentationStage(merge_max_duration_sec=0)

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_missing_waveform_and_filepath_skipped(self, mock_load_vad: MagicMock, mock_get_ts: MagicMock) -> None:
        mock_load_vad.return_value = MagicMock()

        task = AudioTask(
            data={"some_key": "value"},
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage()
        stage.setup()
        result = stage.process(task)

        assert isinstance(result, list)
        assert len(result) == 0

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_nested_mode_returns_single_task(self, mock_load_vad: MagicMock, mock_get_ts: MagicMock) -> None:
        mock_load_vad.return_value = MagicMock()

        sr = 48000
        mock_get_ts.return_value = [
            {"start": 0, "end": sr * 3},
            {"start": sr * 5, "end": sr * 8},
        ]

        waveform = torch.randn(1, sr * 10)
        task = AudioTask(
            data={"waveform": waveform, "sample_rate": sr},
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage(min_duration_sec=1.0, nested=True)
        stage.setup()
        result = stage.process(task)

        assert isinstance(result, AudioTask)
        assert "segments" in result.data
        assert len(result.data["segments"]) == 2
        for seg in result.data["segments"]:
            assert "waveform" in seg
            assert "start_ms" in seg
            assert "end_ms" in seg
            assert "segment_num" in seg
            assert "duration_sec" in seg
            assert "original_file" in seg

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_nested_mode_no_speech_returns_task_with_empty_segments(
        self, mock_load_vad: MagicMock, mock_get_ts: MagicMock
    ) -> None:
        mock_load_vad.return_value = MagicMock()
        mock_get_ts.return_value = []

        waveform = torch.randn(1, 48000 * 5)
        task = AudioTask(
            data={"waveform": waveform, "sample_rate": 48000},
            task_id="test",
            dataset_name="test",
        )

        stage = VADSegmentationStage(nested=True)
        stage.setup()
        result = stage.process(task)

        assert isinstance(result, AudioTask)
        assert result.data["segments"] == []

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_nested_mode_ray_stage_spec_no_fanout(self, mock_load_vad: MagicMock, mock_get_ts: MagicMock) -> None:
        stage = VADSegmentationStage(nested=True)
        spec = stage.ray_stage_spec()
        assert spec == {}

    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.get_speech_timestamps")
    @patch("nemo_curator.stages.audio.segmentation.vad_segmentation.load_silero_vad")
    def test_non_nested_mode_ray_stage_spec_has_fanout(self, mock_load_vad: MagicMock, mock_get_ts: MagicMock) -> None:
        stage = VADSegmentationStage(nested=False)
        spec = stage.ray_stage_spec()
        assert spec[RayStageSpecKeys.IS_FANOUT_STAGE] is True

    def test_pickling(self) -> None:
        stage = VADSegmentationStage(min_duration_sec=2.0, threshold=0.6, backend="onnx")
        pickled = pickle.dumps(stage)
        restored = pickle.loads(pickled)  # noqa: S301
        assert restored.min_duration_sec == 2.0
        assert restored.threshold == 0.6
        assert restored.backend == "onnx"
        assert restored._vad_model is None


class _FakeSession:
    device = torch.device("cpu")

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def infer(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        state = inputs["state"]
        self.batch_sizes.append(state.shape[0])
        return {"output": state[:, 0, :1] + 0.25, "stateN": state + 1}


def test_tensorrt_scheduler_compacts_finished_recordings() -> None:
    model = TensorRTSileroModel.__new__(TensorRTSileroModel)
    model.session = _FakeSession()

    probabilities = model.infer_probabilities([torch.zeros(512), torch.zeros(1024), torch.zeros(1536)])

    assert model.session.batch_sizes == [3, 2, 1]
    torch.testing.assert_close(probabilities[0], torch.tensor([0.25]))
    torch.testing.assert_close(probabilities[1], torch.tensor([0.25, 1.25]))
    torch.testing.assert_close(probabilities[2], torch.tensor([0.25, 1.25, 2.25]))


class _FakeBatchedModel:
    def infer_probabilities(self, waveforms: list[torch.Tensor]) -> list[torch.Tensor]:
        return [torch.tensor([0.0, 0.9, 0.9, 0.0]) for _ in waveforms]


def test_tensorrt_stage_batches_recordings_and_preserves_order() -> None:
    stage = VADSegmentationStage(
        backend="tensorrt",
        tensorrt_engine_path="silero.plan",
        min_duration_sec=0.01,
        min_interval_ms=1,
        speech_pad_ms=0,
        nested=True,
        resources=Resources(cpus=1, gpus=1),
    )
    stage._vad_model = _FakeBatchedModel()
    stage._device = torch.device("cpu")
    tasks = [
        AudioTask(
            data={"waveform": torch.zeros(1, 4 * 512), "sample_rate": 16000},
            task_id=f"task-{index}",
            dataset_name="test",
        )
        for index in range(3)
    ]

    results = stage.process_batch(tasks)

    assert [task.task_id for task in results] == ["task-0", "task-1", "task-2"]
    assert all(len(task.data["segments"]) == 1 for task in results)


def test_vad_backend_defaults_are_preserved() -> None:
    stage = VADSegmentationStage()
    assert stage.backend == "torch"
    assert stage.batch_size == 8
    assert stage.resources.gpu_memory_gb == 4.0


def test_merge_speech_segments_fills_chunks_up_to_the_limit() -> None:
    segments = [
        {"start": 0.0, "end": 10.0},
        {"start": 12.0, "end": 20.0},
        {"start": 22.0, "end": 35.0},
        {"start": 37.0, "end": 40.0},
    ]
    assert merge_speech_segments(segments, 30.0) == [{"start": 0.0, "end": 20.0}, {"start": 22.0, "end": 40.0}]


def test_merge_speech_segments_keeps_boundaries_and_oversized_segments() -> None:
    segments = [{"start": 1.0, "end": 16.0}, {"start": 18.0, "end": 60.0}, {"start": 62.0, "end": 70.0}]
    merged = merge_speech_segments(segments, 30.0)
    # 15 s of speech followed by a pause is its own chunk; the 42 s segment is not split.
    assert merged == [{"start": 1.0, "end": 16.0}, {"start": 18.0, "end": 60.0}, {"start": 62.0, "end": 70.0}]
    assert segments[0] == {"start": 1.0, "end": 16.0}


def test_merge_speech_segments_prefers_the_longest_pause_tier() -> None:
    # Gaps: 0.5 s after 10 s, 2.0 s after 18.5 s, 0.5 s after 26 s; the 4th segment would overflow 30 s.
    segments = [
        {"start": 0.0, "end": 10.0},
        {"start": 10.5, "end": 18.5},
        {"start": 20.5, "end": 26.0},
        {"start": 26.5, "end": 34.0},
    ]
    assert merge_speech_segments(segments, 30.0)[0] == {"start": 0.0, "end": 26.0}
    # The 2 s pause meets the 1.5 s tier, so the chunk ends there rather than at the limit.
    assert merge_speech_segments(segments, 30.0, pause_tiers_sec=(3.0, 1.5)) == [
        {"start": 0.0, "end": 18.5},
        {"start": 20.5, "end": 34.0},
    ]
    # No pause meets any tier: fall back to filling the chunk.
    assert merge_speech_segments(segments, 30.0, pause_tiers_sec=(3.0,))[0] == {"start": 0.0, "end": 26.0}
    # VAD padding counts towards the pause: 2.0 s gap + 1.0 s padding reaches the 3 s tier.
    assert merge_speech_segments(segments, 30.0, pause_tiers_sec=(3.0,), pause_padding_sec=1.0)[0] == {
        "start": 0.0,
        "end": 18.5,
    }
    # A tier may not produce a chunk shorter than the minimum.
    assert merge_speech_segments(segments, 30.0, pause_tiers_sec=(1.5,), min_duration_sec=20.0)[0] == {
        "start": 0.0,
        "end": 26.0,
    }


def test_merge_speech_segments_empty_input() -> None:
    assert merge_speech_segments([], 30.0) == []
