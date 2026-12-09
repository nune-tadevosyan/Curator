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

"""
VAD (Voice Activity Detection) segmentation stage.

Segments audio into speech chunks using the Silero VAD Torch, ONNX, or TensorRT model,
filtering out silence and creating manageable segments for further processing.

Supports both CPU and GPU execution. GPU is used when available and requested
via _resources configuration.

Example:
    from nemo_curator.pipeline import Pipeline
    from nemo_curator.stages.audio.segmentation import VADSegmentationStage
    from nemo_curator.stages.resources import Resources

    # Default execution (CPU-only)
    pipeline.add_stage(VADSegmentationStage(min_duration_sec=2.0, threshold=0.5))

    # TensorRT execution with a shareable single-GPU memory request
    pipeline.add_stage(
        VADSegmentationStage(
            min_duration_sec=2.0,
            backend="tensorrt",
            tensorrt_engine_path="silero.plan",
        ).with_(resources=Resources(gpu_memory_gb=2.0), batch_size=64)
    )
"""

import dataclasses
import math
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torchaudio
from loguru import logger
from silero_vad import get_speech_timestamps, load_silero_vad

from nemo_curator.backends.base import WorkerMetadata
from nemo_curator.stages.audio.common import ensure_waveform_2d, load_audio_file
from nemo_curator.stages.audio.segmentation.longform_cuts import SPEECH, LongformCutConfig, plan_longform_cuts
from nemo_curator.stages.audio.segmentation.sentence_chunking import Costs, plan_sentence_chunks
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask

try:
    from nemo_curator.backends.utils import RayStageSpecKeys
except ImportError:
    from nemo_curator.backends.experimental.utils import RayStageSpecKeys

SILERO_SUPPORTED_RATES = {8000, 16000, 32000, 48000, 64000, 96000}
SILERO_TARGET_RATE = 16000
_SILERO_FRAME_SEC = 0.032  # Silero scores 512 samples at 16 kHz (256 at 8 kHz) per frame
# With an empty diarization, the share of frames the VAD must call speech to keep every stretch.
_NO_DIARIZATION_SPEECH_FRACTION = 0.05


class _PrecomputedProbabilityModel:
    def __init__(self, probabilities: torch.Tensor) -> None:
        self.probabilities = probabilities
        self.index = 0

    def reset_states(self) -> None:
        self.index = 0

    def __call__(self, _audio: torch.Tensor, _sampling_rate: int) -> torch.Tensor:
        probability = self.probabilities[self.index]
        self.index += 1
        return probability.reshape(1, 1)


def merge_speech_segments(
    segments: list[dict[str, float]],
    max_duration_sec: float,
    pause_tiers_sec: Sequence[float] = (),
    min_duration_sec: float = 0.0,
    pause_padding_sec: float = 0.0,
) -> list[dict[str, float]]:
    """Merge consecutive speech segments into chunks of at most ``max_duration_sec``.

    Each chunk starts at a segment start and takes as many following segments as fit in
    ``max_duration_sec`` (first start to last end, pauses included). Boundaries are never
    moved, so chunks are only ever cut in the silences the VAD already found. A single
    segment longer than ``max_duration_sec`` is kept as is.

    ``pause_tiers_sec`` makes the cut prefer long pauses: for each threshold in order, the
    chunk ends at the last pause of at least that length that still leaves the chunk
    ``min_duration_sec`` or longer; the first threshold with such a pause wins. With no
    threshold met (or no tiers) the chunk is simply filled up to the limit.

    A pause is the gap between two segments plus ``pause_padding_sec``: pass the padding
    the VAD added around speech (twice ``speech_pad_ms``) so the tiers are real silence.
    """
    merged: list[dict[str, float]] = []
    first, count = 0, len(segments)
    while first < count:
        start = segments[first]["start"]
        last = first
        while last + 1 < count and segments[last + 1]["end"] - start <= max_duration_sec:
            last += 1
        cut = last
        if last < count - 1:
            for threshold in pause_tiers_sec:
                candidates = (
                    index
                    for index in range(last, first - 1, -1)
                    if segments[index]["end"] - start >= min_duration_sec
                    and segments[index + 1]["start"] - segments[index]["end"] + pause_padding_sec >= threshold
                )
                picked = next(candidates, None)
                if picked is not None:
                    cut = picked
                    break
        merged.append({"start": start, "end": segments[cut]["end"]})
        first = cut + 1
    return merged


@dataclass
class VADSegmentationStage(ProcessingStage[AudioTask, AudioTask]):
    """
    Stage to segment audio using Voice Activity Detection (VAD).

    This stage takes a single AudioTask and segments it into speech chunks based on VAD,
    filtering out silence and creating manageable segments for further processing.
    Uses the model bundled by the official ``silero-vad`` package.

    Returns a list[AudioTask] with one AudioTask per detected speech segment (fan-out).

    Args:
        min_interval_ms: Minimum silence interval between speech segments in milliseconds.
        min_duration_sec: Minimum segment duration in seconds.
        max_duration_sec: Maximum segment duration in seconds.
        threshold: Voice activity detection threshold (0.0-1.0).
        speech_pad_ms: Padding in ms to add before/after speech segments.
        merge_max_duration_sec: When set, consecutive speech segments are merged into
            chunks of at most this many seconds (see ``merge_speech_segments``). Use it
            to get long chunks that are cut only at silences of ``min_interval_ms`` or
            more. ``None`` (default) keeps one output per detected segment.
        merge_pause_tiers_sec: Silence lengths in seconds, longest first, that a merged
            chunk should preferably end at (e.g. ``(3, 2, 1.5, 1)``). Needs a small
            ``min_interval_ms`` so the VAD reports the short pauses to choose from.
        merge_min_duration_sec: Shortest chunk a pause tier may produce.
        sentence_max_duration_sec: When set, speech segments are grouped into chunks of at
            most this many seconds that end where a sentence ends (see
            ``sentence_chunking``). Needs the timed words of the whole recording in
            ``task.data[words_key]``: run ``WordTimestampsStage`` before this stage. Use a
            small ``min_interval_ms`` (e.g. 200) so every pause is a possible cut. Each
            output gets ``cut_kind``, ``cut_pause``, ``speech_duration`` and ``chunk_asr_text``. Cannot be
            combined with ``merge_max_duration_sec``.
        sentence_min_word_gap_sec: Smallest gap between two words for a cut after a
            sentence end where the VAD found no silence.
        sentence_in_speech_cost: Cost of such a cut; negative: cut only in VAD silences.
        sentence_language: Language code of the recordings, for sentence-end marks specific
            to one language (Greek ``;``, Armenian ``:``). ``None``: shared marks only.
        sentence_speakers: With ``sentence_max_duration_sec``: also use the speaker diarization
            of the recording. A silence between two different speakers is a free cut, and a
            silence in which the diarizer still hears a speaker costs more (see
            ``sentence_chunking``). Needs ``task.data[diar_segments_key]``: run
            ``InferenceSortformerStage`` before this stage.
        sentence_speaker_window_sec: Seconds on each side of a silence in which the speakers
            are read.
        sentence_speaker_active_cost: Cost added to a cut in a silence where a speaker is active.
        sentence_speaker_change_cost: Cost of a cut in a silence between two different speakers,
            used where it is below the cost the punctuation gives. Negative: not used.
        sentence_speaker_min_turn_sec: Speaker segments shorter than this do not count as a
            change of speaker.
        words_key: Task data key holding ``[word, start, end]`` triples.
        planner_max_duration_sec: When set, chunks are planned from the Silero frame
            probabilities and the speaker diarization of the whole recording (see
            ``longform_cuts``), for recordings whose language has no word-timestamp model:
            cuts go into pauses where the diarizer hears nobody, chunks are at most this
            many seconds, and stretches of 10 s or more without speech are left out. The
            chunks tile the rest of the recording, so they keep the pauses between
            utterances. Needs ``task.data[diar_segments_key]``: run
            ``InferenceSortformerStage`` before this stage. ``min_interval_ms``,
            ``min_duration_sec``, ``max_duration_sec`` and ``speech_pad_ms`` are not used.
            Cannot be combined with the other two chunking rules or the TensorRT backend.
        planner_target_duration_sec: Chunk length the planner aims for; default 0.8 of
            ``planner_max_duration_sec``.
        planner_min_duration_sec: Shortest chunk where the audio allows; default 0.4 of
            ``planner_max_duration_sec``.
        planner_min_pause_sec: Shortest pause the planner may cut in; default 0.15 s.
        speech_probability_key: Task data key holding the speech probability of every frame of
            the whole recording (equal frames from the first sample to the last). When set,
            these probabilities take the place of Silero for every chunking rule and Silero is
            not loaded. ``InferenceSortformerStage(store_activity=True)`` writes the activity
            head of a Sortformer model that has one to ``"speech_activity"``. Not supported
            with the TensorRT backend.
        diar_segments_key: Task data key holding the diarization segments (dicts with
            ``start``, ``end``, ``speaker``).
        backend: Silero inference backend. ``"torch"`` uses TorchScript,
            ``"onnx"`` uses Silero's official ONNX Runtime wrapper, and
            ``"tensorrt"`` uses a persistent TensorRT engine on CUDA.
        tensorrt_engine_path: Serialized Silero TensorRT engine. Required when
            ``backend="tensorrt"``.
        waveform_key: Key to get waveform data.
        sample_rate_key: Key to get sample rate.
        filepath_key: Key for the audio file path used as fallback when
            waveform is not in memory. Defaults to ``"audio_filepath"``.
            Set to ``"resampled_audio_filepath"`` to read pre-resampled WAVs.
        num_workers_override: Optional fixed worker count for the executor.

    Note:
        Default resources: cpus=1.0, gpus=0.0 (CPU). Silero VAD is lightweight.
        TensorRT requires a GPU resource declaration. For single-GPU pipelines,
        prefer ``Resources(gpu_memory_gb=X)`` so the stage can share the device.
    """

    min_interval_ms: int = 500
    min_duration_sec: float = 2.0
    max_duration_sec: float = 60.0
    threshold: float = 0.5
    speech_pad_ms: int = 300
    merge_max_duration_sec: float | None = None
    merge_pause_tiers_sec: tuple[float, ...] = ()
    merge_min_duration_sec: float = 0.0
    sentence_max_duration_sec: float | None = None
    sentence_min_word_gap_sec: float = 0.16
    sentence_in_speech_cost: float = Costs.in_speech
    sentence_language: str | None = None
    sentence_speakers: bool = False
    sentence_speaker_window_sec: float = 0.5
    sentence_speaker_active_cost: float = Costs.speaker_active
    sentence_speaker_change_cost: float = Costs.speaker_change
    sentence_speaker_min_turn_sec: float = 0.0
    words_key: str = "word_timestamps"
    planner_max_duration_sec: float | None = None
    planner_target_duration_sec: float | None = None
    planner_min_duration_sec: float | None = None
    planner_min_pause_sec: float | None = None
    speech_probability_key: str | None = None
    diar_segments_key: str = "diar_segments"
    backend: Literal["torch", "onnx", "tensorrt"] = "torch"
    tensorrt_engine_path: str | None = None
    waveform_key: str = "waveform"
    sample_rate_key: str = "sample_rate"
    filepath_key: str = "audio_filepath"
    nested: bool = False

    name: str = "VADSegmentation"
    batch_size: int = 8
    num_workers_override: int | None = None
    resources: Resources = field(default_factory=lambda: Resources(gpu_memory_gb=4.0))

    def num_workers(self) -> int | None:
        return self.num_workers_override

    def __post_init__(self):
        super().__init__()
        if self.backend not in {"torch", "onnx", "tensorrt"}:
            msg = f"Unsupported Silero backend: {self.backend!r}. Expected 'torch', 'onnx', or 'tensorrt'."
            raise ValueError(msg)
        if self.backend == "tensorrt" and not self.tensorrt_engine_path:
            msg = "tensorrt_engine_path is required for the Silero TensorRT backend"
            raise ValueError(msg)
        if self.merge_max_duration_sec is not None and self.merge_max_duration_sec <= 0:
            msg = f"merge_max_duration_sec must be positive, got {self.merge_max_duration_sec}"
            raise ValueError(msg)
        self.merge_pause_tiers_sec = tuple(self.merge_pause_tiers_sec or ())
        if self.merge_pause_tiers_sec and self.merge_max_duration_sec is None:
            msg = "merge_pause_tiers_sec requires merge_max_duration_sec"
            raise ValueError(msg)
        if list(self.merge_pause_tiers_sec) != sorted(self.merge_pause_tiers_sec, reverse=True):
            msg = f"merge_pause_tiers_sec must be ordered longest first, got {self.merge_pause_tiers_sec}"
            raise ValueError(msg)
        if self.sentence_max_duration_sec is not None:
            if self.sentence_max_duration_sec <= 0:
                msg = f"sentence_max_duration_sec must be positive, got {self.sentence_max_duration_sec}"
                raise ValueError(msg)
            if self.merge_max_duration_sec is not None:
                msg = "sentence_max_duration_sec and merge_max_duration_sec are two chunking rules; set one"
                raise ValueError(msg)
        elif self.sentence_speakers:
            msg = "sentence_speakers requires sentence_max_duration_sec"
            raise ValueError(msg)
        if self.speech_probability_key is not None and self.backend == "tensorrt":
            msg = "speech_probability_key is not supported with the Silero TensorRT backend"
            raise ValueError(msg)
        self._planner_config = None
        if self.planner_max_duration_sec is not None:
            if self.merge_max_duration_sec is not None or self.sentence_max_duration_sec is not None:
                msg = (
                    "planner_max_duration_sec, sentence_max_duration_sec and merge_max_duration_sec "
                    "are three chunking rules; set one"
                )
                raise ValueError(msg)
            if self.backend == "tensorrt":
                msg = "planner_max_duration_sec is not supported with the Silero TensorRT backend"
                raise ValueError(msg)
            longest = self.planner_max_duration_sec
            self._planner_config = LongformCutConfig(
                target_sec=self.planner_target_duration_sec or 0.8 * longest,
                min_sec=self.planner_min_duration_sec or 0.4 * longest,
                max_sec=longest,
                merge_below_sec=0.0,
            )
            if self.planner_min_pause_sec is not None:
                self._planner_config = dataclasses.replace(
                    self._planner_config, min_pause_sec=self.planner_min_pause_sec
                )
            self._planner_config.validate()
        self._vad_model = None
        self._device = None

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], ["waveform", "sample_rate", "start_ms", "end_ms", "segment_num", "duration_sec"]

    def ray_stage_spec(self) -> dict[str, Any]:
        if self.nested:
            return {}
        return {RayStageSpecKeys.IS_FANOUT_STAGE: True}

    def setup(self, _: WorkerMetadata | None = None) -> None:
        self._initialize_model()

    def teardown(self) -> None:
        if self._vad_model is not None:
            if hasattr(self._vad_model, "close"):
                self._vad_model.close()
            del self._vad_model
            self._vad_model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _check_gpu_availability(gpus: float) -> None:
        if gpus > 0 and not torch.cuda.is_available():
            msg = (
                "Resources request GPU (gpus > 0) but CUDA is not available. "
                "Either set resources=Resources(gpus=0) for CPU-only or install CUDA."
            )
            raise RuntimeError(msg)

    def _initialize_model(self) -> None:
        if self._vad_model is not None or self.speech_probability_key is not None:
            return
        self._check_gpu_availability(self._resources.gpus)
        if self.backend == "tensorrt" and self._resources.gpus <= 0:
            msg = "The Silero TensorRT backend requires a non-zero GPU resource declaration"
            raise RuntimeError(msg)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Sampling rate is a multiple of 16000")
                if self.backend == "tensorrt":
                    from nemo_curator.stages.audio.segmentation.silero_tensorrt import TensorRTSileroModel

                    model = TensorRTSileroModel(self.tensorrt_engine_path)
                elif self.backend == "onnx":
                    model = load_silero_vad(onnx=True, opset_version=16)
                else:
                    model = load_silero_vad()

            use_gpu = self.backend in {"torch", "tensorrt"} and self._resources.gpus > 0 and torch.cuda.is_available()

            if self.backend == "tensorrt":
                self._device = torch.device("cuda")
                logger.info(f"Silero VAD TensorRT engine loaded on GPU: {self._device}")
            elif use_gpu:
                self._device = torch.device("cuda")
                model = model.to(self._device)
                logger.info(f"Silero VAD model loaded on GPU: {self._device}")
            else:
                self._device = torch.device("cpu")
                logger.info(f"Silero VAD model loaded on CPU ({self.backend} backend)")

            self._vad_model = model
        except Exception as e:
            logger.error(f"Failed to load VAD model: {e}")
            raise

    def _build_segment_item(
        self,
        item: dict[str, Any],
        waveform: torch.Tensor,
        sample_rate: int,
        segment: dict[str, float],
        segment_num: int,
    ) -> dict[str, Any]:
        """Build a single segment item dict from a VAD result."""
        start_ms = int(segment["start"] * 1000)
        end_ms = int(segment["end"] * 1000)
        start_sample = int(segment["start"] * sample_rate)
        end_sample = int(segment["end"] * sample_rate)

        if waveform.dim() == 1:
            segment_waveform = waveform[start_sample:end_sample].unsqueeze(0).clone()
        else:
            segment_waveform = waveform[:, start_sample:end_sample].clone()

        segment_data: dict[str, Any] = {
            k: v
            for k, v in item.items()
            if k
            not in (
                self.waveform_key,
                self.sample_rate_key,
                self.words_key,
                self.speech_probability_key,
                "start_ms",
                "end_ms",
                "segment_num",
                "duration_sec",
                "duration",
                "num_samples",
            )
        }
        segment_data.update(
            {
                "waveform": segment_waveform,
                "sample_rate": sample_rate,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "segment_num": segment_num,
                "duration_sec": (end_ms - start_ms) / 1000.0,
                "original_file": item.get("original_file", item.get("audio_filepath", "unknown")),
            }
        )

        if "cut_kind" in segment:
            segment_data["cut_kind"] = segment["cut_kind"]
            segment_data["cut_pause"] = segment["cut_pause"]
            segment_data["chunk_asr_text"] = segment["text"]
            segment_data["speech_duration"] = segment["speech"]

        diar_segments = item.get("diar_segments")
        if diar_segments is not None:
            seg_start = segment["start"]
            seg_end = segment["end"]
            speakers = {s["speaker"] for s in diar_segments if s["end"] > seg_start and s["start"] < seg_end}
            segment_data["num_speakers"] = len(speakers)

        return segment_data

    def _resolve_audio(self, item: dict[str, Any]) -> tuple[torch.Tensor, int] | None:
        """Resolve waveform and sample_rate from task data. Returns None on failure."""
        waveform = item.get(self.waveform_key)
        sample_rate = item.get(self.sample_rate_key)

        if waveform is None:
            audio_filepath = item.get(self.filepath_key)
            if audio_filepath and os.path.exists(audio_filepath):
                try:
                    waveform, sample_rate = load_audio_file(audio_filepath)
                    item[self.waveform_key] = waveform
                    item[self.sample_rate_key] = sample_rate
                except Exception as e:  # noqa: BLE001
                    logger.error(f"Failed to load audio file {audio_filepath}: {e}")
                    return None
            else:
                logger.error(f"Missing waveform and no valid '{self.filepath_key}' provided")
                return None
        elif sample_rate is None:
            logger.warning("Waveform present but sample_rate missing - task skipped")
            return None

        return ensure_waveform_2d(waveform), sample_rate

    def _as_read_error(self, task: AudioTask) -> AudioTask:
        """Turn a task into a read_error placeholder and drop its waveform.

        Read errors flow straight to the writer for the manifest audit trail; dropping
        the waveform keeps downstream GPU stages (SED/LangID) from touching them.
        """
        task.data["read_error"] = True
        task.data.pop(self.waveform_key, None)
        task.data.pop(self.words_key, None)
        if self.speech_probability_key is not None:
            task.data.pop(self.speech_probability_key, None)
        return task

    def _require_words(self, task: AudioTask) -> None:
        """Fail the run, rather than mark the recording unreadable, when the word stage was left out."""
        if self.sentence_max_duration_sec is not None and self.words_key not in task.data:
            msg = (
                f"sentence_max_duration_sec is set but task {task.task_id} has no '{self.words_key}': "
                "run WordTimestampsStage before VADSegmentationStage"
            )
            raise ValueError(msg)

    def _require_diarization(self, task: AudioTask) -> None:
        """Fail the run, rather than mark the recording unreadable, when the diarization stage was left out."""
        rule = "planner_max_duration_sec" if self._planner_config is not None else "sentence_speakers"
        if (self._planner_config is not None or self.sentence_speakers) and task.data.get(
            self.diar_segments_key
        ) is None:
            msg = (
                f"{rule} is set but task {task.task_id} has no '{self.diar_segments_key}': "
                "run InferenceSortformerStage before VADSegmentationStage"
            )
            raise ValueError(msg)
        if self.speech_probability_key is not None and task.data.get(self.speech_probability_key) is None:
            msg = (
                f"speech_probability_key is set but task {task.task_id} has no '{self.speech_probability_key}': "
                "run InferenceSortformerStage(store_activity=True) before VADSegmentationStage"
            )
            raise ValueError(msg)

    def _diarization(self, task: AudioTask) -> list[tuple[float, float, str]]:
        return [
            (float(segment["start"]), float(segment["end"]), str(segment.get("speaker", "")))
            for segment in task.data[self.diar_segments_key]
        ]

    def _stored_probabilities(self, task: AudioTask) -> np.ndarray:
        """The speech probabilities another stage stored for the whole recording."""
        return np.asarray(task.data[self.speech_probability_key], dtype=np.float32).reshape(-1)

    def _frame_probabilities(self, vad_waveform: torch.Tensor, vad_sample_rate: int) -> np.ndarray:
        """Silero speech probability per 32 ms frame of one mono recording."""
        model = self._vad_model
        with torch.inference_mode():
            model.reset_states()
            if hasattr(model, "audio_forward"):
                probabilities = model.audio_forward(vad_waveform.unsqueeze(0), vad_sample_rate).squeeze(0)
            else:
                window = int(vad_sample_rate * _SILERO_FRAME_SEC)
                frames = vad_waveform[: vad_waveform.shape[-1] // window * window].view(-1, window)
                probabilities = torch.tensor([float(model(frame, vad_sample_rate)) for frame in frames])
            model.reset_states()
        return probabilities.float().cpu().numpy()

    def _plan_with_diarization(
        self, task: AudioTask, waveform: torch.Tensor, sample_rate: int
    ) -> list[dict[str, float]]:
        """Speech chunks of one recording from its frame probabilities and its diarization."""
        duration = waveform.shape[-1] / sample_rate
        if self.speech_probability_key is not None:
            probabilities = self._stored_probabilities(task)
            frame_sec = duration / max(1, len(probabilities))
        else:
            vad_waveform, vad_sample_rate = self._prepare_vad_waveform(waveform, sample_rate)
            probabilities = self._frame_probabilities(vad_waveform, vad_sample_rate)
            frame_sec = _SILERO_FRAME_SEC
        diarization = self._diarization(task)
        config = self._planner_config
        heard = float(np.mean(probabilities >= config.vad_onset)) if len(probabilities) else 0.0
        if not diarization and heard > _NO_DIARIZATION_SPEECH_FRACTION:
            # The diarizer heard nobody but the VAD hears speech: keep everything rather than skip it.
            config = dataclasses.replace(config, skip_min_sec=math.inf)
        chunks = plan_longform_cuts(probabilities, frame_sec, diarization, duration, config)
        return [{"start": chunk.start, "end": chunk.end} for chunk in chunks if chunk.kind == SPEECH]

    def _emit_segments(
        self,
        task: AudioTask,
        waveform: torch.Tensor,
        sample_rate: int,
        segments: list[dict[str, float]],
    ) -> AudioTask | list[AudioTask]:
        """Create fan-out tasks from timestamps shared by every inference backend."""
        if self.merge_max_duration_sec is not None:
            segments = merge_speech_segments(
                segments,
                self.merge_max_duration_sec,
                pause_tiers_sec=self.merge_pause_tiers_sec,
                min_duration_sec=self.merge_min_duration_sec,
                pause_padding_sec=2 * self.speech_pad_ms / 1000,
            )
        elif self.sentence_max_duration_sec is not None and segments:
            segments = plan_sentence_chunks(
                segments,
                task.data[self.words_key],
                self.sentence_max_duration_sec,
                pause_padding=2 * self.speech_pad_ms / 1000,
                costs=Costs(
                    in_speech=self.sentence_in_speech_cost,
                    speaker_active=self.sentence_speaker_active_cost,
                    speaker_change=self.sentence_speaker_change_cost,
                ),
                min_word_gap=self.sentence_min_word_gap_sec,
                language=self.sentence_language,
                diarization=self._diarization(task) if self.sentence_speakers else None,
                speaker_window=self.sentence_speaker_window_sec,
                speaker_min_turn=self.sentence_speaker_min_turn_sec,
            )
        task.data.pop(self.words_key, None)
        if self.speech_probability_key is not None:
            task.data.pop(self.speech_probability_key, None)
        if not segments:
            logger.warning("No speech segments detected by VAD")
            if self.nested:
                task.data["segments"] = []
                return task
            task.data["vad_empty"] = True
            if "duration_sec" not in task.data:
                n_samples = waveform.shape[-1] if waveform.dim() > 0 else 0
                task.data["duration_sec"] = n_samples / sample_rate if sample_rate else 0.0
            task.data.pop(self.waveform_key, None)
            return [task]

        original_file = task.data.get("audio_filepath", "unknown")
        file_name = os.path.basename(original_file) if original_file != "unknown" else task.task_id
        total_duration = sum(segment["end"] - segment["start"] for segment in segments)
        logger.info(
            f"[VADSegmentation] {file_name}: {len(segments)} segments extracted ({total_duration:.1f}s total speech)"
        )
        if self.nested:
            task.data["segments"] = [
                self._build_segment_item(task.data, waveform, sample_rate, segment, index)
                for index, segment in enumerate(segments)
            ]
            del task.data[self.waveform_key]
            return task

        output_tasks = []
        for index, segment in enumerate(segments):
            segment_data = self._build_segment_item(task.data, waveform, sample_rate, segment, index)
            segment_task = AudioTask(
                data=segment_data,
                task_id=f"{task.task_id}_seg_{index}",
                dataset_name=task.dataset_name,
            )
            if task._metadata:
                segment_task._metadata = dict(task._metadata)
            output_tasks.append(segment_task)
        return output_tasks

    def process(self, task: AudioTask) -> AudioTask | list[AudioTask]:
        """
        Process a single AudioTask.

        When ``nested=False`` (default), returns ``list[AudioTask]`` with one
        task per speech segment (fan-out).

        When ``nested=True``, returns a single ``AudioTask`` with all segment
        dicts stored in ``task.data["segments"]`` (no fan-out).
        """
        if self.backend == "tensorrt":
            return self.process_batch([task])
        if self._vad_model is None and self.speech_probability_key is None:
            msg = "VAD model failed to initialize. Cannot process audio."
            raise RuntimeError(msg)

        # Read failures from the reader flow straight to the writer (manifest audit trail).
        # Drop any residual waveform so downstream GPU stages skip them.
        if task.data.get("read_error"):
            return [self._as_read_error(task)]

        self._require_words(task)
        self._require_diarization(task)
        audio_result = self._resolve_audio(task.data)
        if audio_result is None:
            return []
        waveform, sample_rate = audio_result

        try:
            if self._planner_config is not None:
                segments = self._plan_with_diarization(task, waveform, sample_rate)
            elif self.speech_probability_key is not None:
                segments = self._segments_from_probabilities(
                    self._stored_probabilities(task), waveform.shape[-1] / sample_rate
                )
            else:
                segments = self._get_vad_segments(waveform, sample_rate)
            return self._emit_segments(task, waveform, sample_rate, segments)
        except Exception as e:  # noqa: BLE001
            # A crash here (e.g. a corrupt/degenerate waveform) must not silently drop
            # the recording — that would leave its shard one input short forever and
            # ``.jsonl.done`` would never be written. Forward a read_error placeholder.
            logger.exception(f"Error during VAD segmentation: {e}")
            return [self._as_read_error(task)]

    def process_batch(self, tasks: list[AudioTask]) -> list[AudioTask]:
        """Batch independent recordings through the recurrent TensorRT engine."""
        if self.backend != "tensorrt":
            return super().process_batch(tasks)
        if self._vad_model is None:
            msg = "VAD model failed to initialize. Cannot process audio."
            raise RuntimeError(msg)

        resolved: list[tuple[int, AudioTask, torch.Tensor, int, torch.Tensor, int]] = []
        results_by_index: list[list[AudioTask] | None] = [None] * len(tasks)
        for index, task in enumerate(tasks):
            if task.data.get("read_error"):
                results_by_index[index] = [self._as_read_error(task)]
                continue
            self._require_words(task)
            try:
                audio_result = self._resolve_audio(task.data)
                if audio_result is None:
                    results_by_index[index] = []
                    continue
                waveform, sample_rate = audio_result
                vad_waveform, vad_sample_rate = self._prepare_vad_waveform(waveform, sample_rate)
                resolved.append((index, task, waveform, sample_rate, vad_waveform, vad_sample_rate))
            except Exception as e:  # noqa: BLE001
                logger.exception(f"Error preparing audio for VAD segmentation: {e}")
                results_by_index[index] = [self._as_read_error(task)]

        if not resolved:
            return [result for task_results in results_by_index if task_results for result in task_results]
        probabilities = self._vad_model.infer_probabilities([item[4] for item in resolved])
        for (index, task, waveform, sample_rate, vad_waveform, vad_sample_rate), recording_probs in zip(
            resolved, probabilities, strict=True
        ):
            try:
                timestamps = get_speech_timestamps(
                    vad_waveform,
                    _PrecomputedProbabilityModel(recording_probs),
                    sampling_rate=vad_sample_rate,
                    threshold=self.threshold,
                    min_speech_duration_ms=self.min_duration_sec * 1000,
                    max_speech_duration_s=self.max_duration_sec,
                    min_silence_duration_ms=self.min_interval_ms,
                    speech_pad_ms=self.speech_pad_ms,
                )
                segments = [
                    {"start": timestamp["start"] / vad_sample_rate, "end": timestamp["end"] / vad_sample_rate}
                    for timestamp in timestamps
                ]
                result = self._emit_segments(task, waveform, sample_rate, segments)
                results_by_index[index] = result if isinstance(result, list) else [result]
            except Exception as e:  # noqa: BLE001, PERF203
                logger.exception(f"Error during VAD segmentation: {e}")
                results_by_index[index] = [self._as_read_error(task)]
        return [result for task_results in results_by_index if task_results for result in task_results]

    def _prepare_vad_waveform(self, waveform: torch.Tensor, sample_rate: int) -> tuple[torch.Tensor, int]:
        """Convert one waveform to mono and the backend's required sample rate/device."""
        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform.squeeze(0)

        target_rate = SILERO_TARGET_RATE
        needs_resample = (
            sample_rate != target_rate if self.backend == "tensorrt" else sample_rate not in SILERO_SUPPORTED_RATES
        )
        if needs_resample:
            logger.debug(f"Resampling audio from {sample_rate}Hz to {target_rate}Hz for VAD")
            waveform_cpu = waveform.cpu() if waveform.device.type != "cpu" else waveform
            if waveform_cpu.dim() == 1:
                waveform_cpu = waveform_cpu.unsqueeze(0)
            resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_rate)
            waveform = resampler(waveform_cpu).squeeze(0)
            sample_rate = target_rate

        if self._device is not None and waveform.device != self._device:
            waveform = waveform.to(self._device)
        return waveform, sample_rate

    def _segments_from_probabilities(self, probabilities: np.ndarray, duration: float) -> list[dict[str, float]]:
        """Speech segments from stored frame probabilities, with the settings and the routine used for Silero.

        The probabilities are read on Silero's grid (32 ms frames at 16 kHz) by linear
        interpolation, so thresholds, minimum silence and padding mean the same as with Silero.
        """
        rate = SILERO_TARGET_RATE
        sample_count = round(duration * rate)
        frame_count = math.ceil(sample_count / (rate * _SILERO_FRAME_SEC))
        if not frame_count or not len(probabilities):
            return []
        source = (np.arange(len(probabilities)) + 0.5) * (duration / len(probabilities))
        grid = (np.arange(frame_count) + 0.5) * _SILERO_FRAME_SEC
        on_grid = torch.from_numpy(np.interp(grid, source, probabilities).astype(np.float32))
        timestamps = get_speech_timestamps(
            torch.zeros(1).expand(sample_count),  # only its length is used
            _PrecomputedProbabilityModel(on_grid),
            sampling_rate=rate,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_duration_sec * 1000,
            max_speech_duration_s=self.max_duration_sec,
            min_silence_duration_ms=self.min_interval_ms,
            speech_pad_ms=self.speech_pad_ms,
        )
        return [{"start": timestamp["start"] / rate, "end": timestamp["end"] / rate} for timestamp in timestamps]

    def _get_vad_segments(self, waveform: torch.Tensor, sample_rate: int) -> list[dict[str, float]]:
        """Get speech segments using VAD."""
        vad_waveform, vad_sample_rate = self._prepare_vad_waveform(waveform, sample_rate)

        with torch.inference_mode():
            speech_timestamps = get_speech_timestamps(
                vad_waveform,
                self._vad_model,
                sampling_rate=vad_sample_rate,
                threshold=self.threshold,
                min_speech_duration_ms=self.min_duration_sec * 1000,
                max_speech_duration_s=self.max_duration_sec,
                min_silence_duration_ms=self.min_interval_ms,
                speech_pad_ms=self.speech_pad_ms,
            )

        segments = []
        for ts in speech_timestamps:
            start_sec = ts["start"] / vad_sample_rate
            end_sec = ts["end"] / vad_sample_rate
            segments.append(
                {
                    "start": start_sec,
                    "end": end_sec,
                }
            )

        return segments
