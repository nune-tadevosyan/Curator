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

import importlib.util
from pathlib import Path

import pytest

from nemo_curator.stages.audio.inference.indic_canary_lid import IndicCanaryLangIDStage
from nemo_curator.stages.audio.inference.sed import SEDInferenceStage
from nemo_curator.stages.audio.inference.sortformer import InferenceSortformerStage
from nemo_curator.stages.audio.inference.speechbrain_langid import SpeechBrainLangIDStage
from nemo_curator.stages.audio.segmentation.vad_segmentation import VADSegmentationStage

_SCRIPT = Path(__file__).parents[4] / "examples/audio/metadata_extraction/run_metadata_extraction.py"
_SPEC = importlib.util.spec_from_file_location("run_metadata_extraction", _SCRIPT)
assert _SPEC is not None
assert _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def _parse(*extra: str):
    return _MODULE._build_arg_parser().parse_args(
        ["--data_config", "input.yaml", "--output_dir", "output", *extra]
    )


def test_worker_and_batch_window_wiring() -> None:
    args = _parse(
        "--sortformer_model",
        "model.nemo",
        "--sortformer_batch_size",
        "8",
        "--sortformer_num_workers",
        "3",
        "--vad_num_workers",
        "2",
        "--sed_checkpoint",
        "sed.pth",
        "--sed_num_workers",
        "4",
    )

    stages = _MODULE._build_stages(args, None)
    sortformer = next(stage for stage in stages if isinstance(stage, InferenceSortformerStage))
    vad = next(stage for stage in stages if isinstance(stage, VADSegmentationStage))
    sed = next(stage for stage in stages if isinstance(stage, SEDInferenceStage))

    assert sortformer.batch_size == 32
    assert sortformer.num_workers() == 3
    assert vad.num_workers() == 2
    assert sed.num_workers() == 4


def test_explicit_sortformer_batch_window() -> None:
    stages = _MODULE._build_stages(
        _parse("--sortformer_model", "model.nemo", "--sortformer_batch_size", "8", "--sortformer_batch_window", "20"),
        None,
    )
    sortformer = next(stage for stage in stages if isinstance(stage, InferenceSortformerStage))
    assert sortformer.batch_size == 20


def test_indic_lid_pipeline_wiring() -> None:
    stages = _MODULE._build_stages(
        _parse(
            "--indic",
            "--indic_canary_engine_dir",
            "engine",
            "--langid_batch_size",
            "12",
            "--langid_max_workers",
            "2",
            "--indic_canary_batch_size",
            "6",
            "--indic_canary_num_workers",
            "1",
        ),
        None,
    )

    primary = next(stage for stage in stages if isinstance(stage, SpeechBrainLangIDStage))
    canary = next(stage for stage in stages if isinstance(stage, IndicCanaryLangIDStage))

    assert primary.batch_size == 12
    assert primary.num_workers() == 2
    assert canary.batch_size == 6
    assert canary.num_workers() == 1


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--sortformer_model", "model.nemo", "--sortformer_batch_window", "0"), "must be positive"),
        (("--indic", "--skip_langid"), "cannot be combined"),
    ],
)
def test_invalid_stage_controls(extra: tuple[str, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _MODULE._build_stages(_parse(*extra), None)


_BOTH_RULES = (
    "--longform_chunking", "auto",
    "--vad_sentence_max_duration_sec", "40",
    "--word_timestamps_model", "parakeet.nemo",
    "--vad_planner_max_duration_sec", "40",
    "--sortformer_model", "sortformer.nemo",
)  # fmt: skip


@pytest.mark.parametrize(
    ("languages", "expected"),
    [(["en"], "sentence"), (["pt-BR"], "sentence"), (["es", "de"], "sentence"), (["hi"], "vad_sortformer")],
)
def test_longform_chunking_auto_picks_the_rule_by_language(languages: list[str], expected: str) -> None:
    args = _parse(*_BOTH_RULES)

    assert _MODULE.resolve_longform_chunking(args, languages) == expected
    if expected == "sentence":
        assert args.word_timestamps_model == "parakeet.nemo"
        assert args.vad_sentence_max_duration_sec == 40.0
        assert args.sortformer_model is None
        assert args.vad_planner_max_duration_sec is None
    else:
        assert args.sortformer_model == "sortformer.nemo"
        assert args.vad_planner_max_duration_sec == 40.0
        assert args.word_timestamps_model is None
        assert args.vad_sentence_max_duration_sec is None


def test_longform_chunking_auto_builds_only_the_stages_of_the_chosen_rule() -> None:
    from nemo_curator.stages.audio.inference.word_timestamps import WordTimestampsStage

    stages = _MODULE._build_stages(_parse(*_BOTH_RULES), ["en"])
    assert any(isinstance(stage, WordTimestampsStage) for stage in stages)
    assert not any(isinstance(stage, InferenceSortformerStage) for stage in stages)
    vad = next(stage for stage in stages if isinstance(stage, VADSegmentationStage))
    assert vad.sentence_max_duration_sec == 40.0
    assert vad.planner_max_duration_sec is None

    stages = _MODULE._build_stages(_parse(*_BOTH_RULES), ["hi"])
    assert not any(isinstance(stage, WordTimestampsStage) for stage in stages)
    assert any(isinstance(stage, InferenceSortformerStage) for stage in stages)
    vad = next(stage for stage in stages if isinstance(stage, VADSegmentationStage))
    assert vad.planner_max_duration_sec == 40.0
    assert vad.sentence_max_duration_sec is None


def test_longform_chunking_rejects_what_it_cannot_decide() -> None:
    with pytest.raises(ValueError, match="needs --language"):
        _MODULE.resolve_longform_chunking(_parse(*_BOTH_RULES), None)
    with pytest.raises(ValueError, match="run them separately"):
        _MODULE.resolve_longform_chunking(_parse(*_BOTH_RULES), ["en", "hi"])
    with pytest.raises(ValueError, match="needs --vad_planner_max_duration_sec"):
        _MODULE.resolve_longform_chunking(
            _parse("--longform_chunking", "vad_sortformer", "--sortformer_model", "sortformer.nemo"), ["hi"]
        )


def test_longform_chunking_unset_changes_nothing() -> None:
    args = _parse("--sortformer_model", "sortformer.nemo")
    assert _MODULE.resolve_longform_chunking(args, ["hi"]) is None
    assert args.sortformer_model == "sortformer.nemo"


_ACTIVITY_AND_SPEAKERS = (*_BOTH_RULES, "--vad_speech_source", "activity", "--vad_sentence_speakers")


def test_activity_head_and_speakers_keep_the_diarization_stage_for_both_rules() -> None:
    from nemo_curator.stages.audio.inference.word_timestamps import WordTimestampsStage

    stages = _MODULE._build_stages(_parse(*_ACTIVITY_AND_SPEAKERS, "--sortformer_chunk_len", "340"), ["en"])
    diar = next(stage for stage in stages if isinstance(stage, InferenceSortformerStage))
    assert diar.store_activity
    assert diar.chunk_len == 340
    assert any(isinstance(stage, WordTimestampsStage) for stage in stages)
    vad = next(stage for stage in stages if isinstance(stage, VADSegmentationStage))
    assert vad.sentence_max_duration_sec == 40.0
    assert vad.sentence_speakers
    assert vad.speech_probability_key == "speech_activity"

    stages = _MODULE._build_stages(_parse(*_ACTIVITY_AND_SPEAKERS), ["hi"])
    assert next(stage for stage in stages if isinstance(stage, InferenceSortformerStage)).store_activity
    assert not any(isinstance(stage, WordTimestampsStage) for stage in stages)
    vad = next(stage for stage in stages if isinstance(stage, VADSegmentationStage))
    assert vad.planner_max_duration_sec == 40.0
    assert not vad.sentence_speakers
    assert vad.speech_probability_key == "speech_activity"


def test_activity_head_and_speakers_need_the_diarization_model() -> None:
    with pytest.raises(ValueError, match="--vad_speech_source activity requires"):
        _MODULE._build_stages(_parse("--vad_speech_source", "activity"), None)
    with pytest.raises(ValueError, match="--vad_sentence_speakers requires"):
        _MODULE._build_stages(_parse("--vad_sentence_speakers"), None)
