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

"""Word timestamps and punctuation for whole recordings of any length."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask

if TYPE_CHECKING:
    from nemo_curator.backends.base import WorkerMetadata

# Languages nvidia/parakeet-tdt-0.6b-v3 transcribes with punctuation and capitalization.
PARAKEET_TDT_V3_LANGUAGES: tuple[str, ...] = (
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it",
    "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
)  # fmt: skip


@dataclass
class WordTimestampsStage(ProcessingStage[AudioTask, AudioTask]):
    """Transcribe each whole recording with a NeMo ASR model and keep its timed words.

    Uses NeMo's planned chunking (``model.transcribe(..., timestamps=True,
    chunking=ChunkingConfig(...))``, NeMo Speech PR #16656): the recording is transcribed in
    windows of ``chunk_size_sec`` with ``context_size_sec`` of extra audio on each side, and the
    result is one word list with times in the recording, whatever its length. The NeMo on
    ``PYTHONPATH`` must have that feature; ``setup()`` fails with a clear message otherwise.

    The words are stored in ``task.data[words_key]`` as ``[word, start, end]`` triples (seconds).
    Place the stage before ``VADSegmentationStage(sentence_max_duration_sec=...)``, which uses
    them to end chunks at sentence ends. They are not meant to be a label.

    Args:
        model_name: Path to a ``.nemo`` checkpoint or a pretrained model name. Needs a model
            that writes punctuation, e.g. ``nvidia/parakeet-tdt-0.6b-v3``.
        inference_batch_size: Windows per forward pass.
        chunk_size_sec: Audio one window owns.
        context_size_sec: Extra audio read on each side of a window.
        waveform_key: Task data key of the in-memory mono waveform.
        sample_rate_key: Task data key of its sample rate; must equal the model's.
        filepath_key: Audio file path, used when the task has no waveform.
        words_key: Output key for the word list.
        num_workers_override: Optional fixed worker count for the executor.
    """

    model_name: str = "nvidia/parakeet-tdt-0.6b-v3"
    inference_batch_size: int = 32
    chunk_size_sec: float = 30.0
    context_size_sec: float = 2.0
    waveform_key: str = "waveform"
    sample_rate_key: str = "sample_rate"
    filepath_key: str = "audio_filepath"
    words_key: str = "word_timestamps"
    num_workers_override: int | None = None

    name: str = "WordTimestamps"
    batch_size: int = 4
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0, gpu_memory_gb=8.0))
    _model: Any = field(default=None, init=False, repr=False)
    _chunking: Any = field(default=None, init=False, repr=False)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [self.words_key]

    def num_workers(self) -> int | None:
        return self.num_workers_override

    def setup(self, _worker_metadata: WorkerMetadata | None = None) -> None:
        if self._model is not None:
            return
        from nemo.collections.asr.models import ASRModel

        try:
            from nemo.collections.asr.parts.mixins.transcription import ChunkingConfig
        except ImportError as error:
            import nemo

            msg = (
                f"WordTimestampsStage needs NeMo's planned chunking (NeMo Speech PR #16656), which the NeMo at "
                f"{nemo.__file__} does not have. Put a NeMo checkout that has it first on PYTHONPATH."
            )
            raise RuntimeError(msg) from error

        if self.model_name.endswith(".nemo"):
            model = ASRModel.restore_from(self.model_name, map_location="cuda")
        else:
            model = ASRModel.from_pretrained(self.model_name, map_location="cuda")
        self._model = model.eval()
        self._chunking = ChunkingConfig(chunk_size=self.chunk_size_sec, context_size=self.context_size_sec)
        logger.info(f"WordTimestamps: loaded {self.model_name}")

    def teardown(self) -> None:
        if self._model is not None:
            import torch

            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _audio(self, task: AudioTask) -> Any:
        """The model input for one task: a 1-D float32 tensor, or a file path."""
        import torch

        waveform = task.data.get(self.waveform_key)
        if waveform is None:
            filepath = task.data.get(self.filepath_key)
            if not filepath:
                msg = f"WordTimestamps: neither '{self.waveform_key}' nor '{self.filepath_key}' in task {task.task_id}"
                raise ValueError(msg)
            return filepath
        sample_rate = task.data.get(self.sample_rate_key)
        model_rate = int(self._model.cfg.sample_rate)
        if sample_rate != model_rate:
            msg = (
                f"WordTimestamps: task {task.task_id} has {self.sample_rate_key}={sample_rate}, "
                f"but {self.model_name} expects {model_rate} Hz mono audio"
            )
            raise ValueError(msg)
        tensor = torch.as_tensor(waveform, dtype=torch.float32)
        if tensor.dim() > 1:
            tensor = tensor.mean(dim=0) if tensor.shape[0] <= tensor.shape[-1] else tensor.mean(dim=-1)
        return tensor

    def _transcribe(self, audio: list) -> list[list[list]]:
        hypotheses = self._model.transcribe(
            audio,
            batch_size=self.inference_batch_size,
            timestamps=True,
            chunking=self._chunking,
            verbose=False,
        )
        if isinstance(hypotheses, tuple):
            hypotheses = hypotheses[0]
        return [
            [[w["word"], round(float(w["start"]), 3), round(float(w["end"]), 3)] for w in hyp.timestamp["word"]]
            for hyp in hypotheses
        ]

    def process(self, task: AudioTask) -> AudioTask:
        return self.process_batch([task])[0]

    def process_batch(self, tasks: list[AudioTask]) -> list[AudioTask]:
        to_process = []
        for task in tasks:
            if task.data.get("read_error"):
                continue
            audio = self._audio(task)
            if hasattr(audio, "numel") and audio.numel() == 0:
                task.data[self.words_key] = []
                continue
            to_process.append((task, audio))
        if not to_process:
            return tasks

        # Tensors and file paths cannot share one transcribe() call.
        for is_path in (False, True):
            group = [(task, audio) for task, audio in to_process if isinstance(audio, str) == is_path]
            if not group:
                continue
            words = self._transcribe([audio for _, audio in group])
            for (task, _), task_words in zip(group, words, strict=True):
                task.data[self.words_key] = task_words
        logger.info(
            f"WordTimestamps: {len(to_process)} recordings, "
            f"{sum(len(task.data[self.words_key]) for task, _ in to_process)} words"
        )
        return tasks
