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

"""Metadata extraction pipeline for unsegmented audio.

Reads long unsegmented audio from NeMo input_cfg YAML, optionally runs
speaker diarization (Sortformer) on the full audio, segments with Silero VAD,
runs SED and language ID on each segment, then writes output as opus files
with a NeMo-compatible JSONL manifest (16kHz mono).

``input_cfg`` YAML notes
------------------------
- Tarred data: use ``tarred_audio_filepaths`` (not ``audio_filepaths``) with
  ``type: nemo_tarred``.
- ``shard_key_prefix``: optional; sets output/checkpoint layout when ``corpus``
  is a catalog label or when the same dataset folder appears under multiple
  locales. Preferred layout: ``<catalog>/<locale>/<dataset-id>/...``. See
  ``nemo_curator.stages.audio.io.shard_key`` module docstring for examples.

Pipeline:
    NeMoSpeechAudioReader (reads full audio from input_cfg)
        -> MonoDownsampleStage (mono + resample, stores original SR/channels)
        -> InferenceSortformerStage (speaker diarization on full audio) [optional]
        -> VADSegmentationStage (segments into speech chunks, fan-out)
        -> SqueezeWaveformStage (flatten VAD output shape)
        -> SEDInferenceStage (sound event detection on each segment) [optional]
        -> SEDPostprocessingStage (converts framewise probs to event labels) [optional]
        -> LangID: AmberNet (NeMo, 20 langs) or SpeechBrain VoxLingua107 (107 langs) [primary]
             without --indic: Whisper [secondary] cross-checks non-Indic predictions
             with --indic: Indic Canary [secondary] + Whisper [tertiary] for non-Indic cross-check
        -> SelectBestLIDPredictionStage (picks final language from all LID results)
        -> NeMoSpeechWriterStage (encodes to opus at 16kHz)
"""

from __future__ import annotations

import argparse
import time

from loguru import logger

from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.audio.inference.ambernet_langid import AmberNetLangIDStage
from nemo_curator.stages.audio.inference.sed import SEDInferenceStage
from nemo_curator.stages.audio.inference.sortformer import InferenceSortformerStage
from nemo_curator.stages.audio.inference.word_timestamps import PARAKEET_TDT_V3_LANGUAGES, WordTimestampsStage
from nemo_curator.stages.audio.io.nemo_speech_reader import NeMoSpeechAudioReader
from nemo_curator.stages.audio.io.nemo_speech_writer import NeMoSpeechWriterStage
from nemo_curator.stages.audio.postprocessing.sed_postprocessing import SEDPostprocessingStage
from nemo_curator.stages.audio.preprocessing import MonoDownsampleStage, SqueezeWaveformStage
from nemo_curator.stages.audio.segmentation import VADSegmentationStage
from nemo_curator.stages.audio.text_filtering.select_best_lid_prediction import SelectBestLIDPredictionStage
from nemo_curator.stages.resources import Resources

_SORTFORMER_BATCH_WINDOW_MULTIPLIER = 4


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Metadata extraction pipeline for unsegmented audio")

    ap.add_argument("--data_config", type=str, default=None, help="Path to input_cfg YAML.")
    ap.add_argument("--output_dir", type=str, required=True, help="Output directory for opus files + manifest.")
    ap.add_argument("--corpus", type=str, default=None, help="Filter to specific corpus in the YAML.")
    ap.add_argument(
        "--language",
        type=str,
        default=None,
        help="Filter to specific language(s) in the YAML (comma-separated, e.g. 'en,de').",
    )
    ap.add_argument(
        "--indic",
        action="store_true",
        default=False,
        help="Enable two-pass Indic LID: primary LID + Indic Canary secondary with dual-agreement selection.",
    )
    ap.add_argument(
        "--indic_canary_engine_dir",
        type=str,
        default=None,
        help="Path to prebuilt Indic Canary TRT-LLM engine directory. Required when --indic is set.",
    )
    ap.add_argument("--indic_canary_batch_size", type=int, default=16, help="Indic Canary LID batch size.")
    ap.add_argument(
        "--indic_canary_num_workers",
        type=int,
        default=1,
        help="Fixed Indic Canary worker count; use 0 to let the executor decide.",
    )
    ap.add_argument(
        "--indic_canary_kv_cache_free_gpu_memory_fraction",
        type=float,
        default=0.2,
        help="Fraction of free GPU memory the Indic Canary TRT-LLM decoder may claim for KV cache "
        "(default 0.2; raise toward 0.9 only when Canary owns the GPU).",
    )
    ap.add_argument(
        "--indic_canary_cross_kv_cache_fraction",
        type=float,
        default=0.2,
        help="Fraction of the KV-cache budget reserved for cross-attention "
        "(default 0.2; keep low when Canary shares a GPU).",
    )
    ap.add_argument(
        "--resampled_output_dir",
        type=str,
        default=None,
        help="Directory to write resampled 16kHz mono WAV files. The output filename matches the input stem with a .wav extension.",
    )
    ap.add_argument(
        "--max_audio_duration_sec",
        type=float,
        default=12 * 60 * 60,
        help="Maximum source-audio duration to process (seconds); longer recordings are skipped. "
        "Use 0 or a negative value to disable the cap.",
    )
    vad = ap.add_argument_group("VAD (Silero)")
    vad.add_argument(
        "--vad_threshold",
        type=float,
        default=0.5,
        help="VAD confidence threshold (0.5 is Silero's recommended default).",
    )
    vad.add_argument(
        "--min_duration_sec",
        type=float,
        default=0.5,
        help="Minimum segment duration (seconds). Segments shorter than this are discarded.",
    )
    vad.add_argument(
        "--max_duration_sec",
        type=float,
        default=40.0,
        help="Maximum segment duration (seconds). Longer speech regions are split.",
    )
    vad.add_argument(
        "--speech_pad_ms",
        type=int,
        default=100,
        help="Silero VAD internal padding (ms) — extends detected speech boundaries to avoid cutting onsets/offsets.",
    )
    vad.add_argument(
        "--min_interval_ms",
        type=int,
        default=500,
        help="Minimum silence gap (ms) between speech segments — higher values merge more, reducing short segments.",
    )
    vad.add_argument(
        "--vad_merge_max_duration_sec",
        type=float,
        default=None,
        help="Merge consecutive VAD segments into chunks of at most this many seconds, cutting only "
        "at the silences VAD found (>= --min_interval_ms). Unset keeps one clip per VAD segment.",
    )
    vad.add_argument(
        "--vad_merge_pause_tiers_sec",
        type=float,
        nargs="+",
        default=[],
        help="With --vad_merge_max_duration_sec: silence lengths (seconds, longest first) a chunk should "
        "preferably end at, e.g. '3 2.5 2 1.5 1'. Use a small --min_interval_ms (e.g. 200) with it.",
    )
    vad.add_argument(
        "--vad_merge_min_duration_sec",
        type=float,
        default=0.0,
        help="Shortest chunk a --vad_merge_pause_tiers_sec cut may produce.",
    )
    vad.add_argument(
        "--vad_sentence_max_duration_sec",
        type=float,
        default=None,
        help="Group VAD segments into chunks of at most this many seconds that end where a sentence ends: "
        "in a VAD silence after a sentence end where there is one, otherwise between two sentences. "
        "Needs --word_timestamps_model; use a small --min_interval_ms (e.g. 200) with it.",
    )
    vad.add_argument(
        "--vad_sentence_min_word_gap_sec",
        type=float,
        default=0.16,
        help="With --vad_sentence_max_duration_sec: smallest gap between two words for a cut after a "
        "sentence end where VAD found no silence.",
    )
    vad.add_argument(
        "--vad_sentence_in_speech_cost",
        type=float,
        default=3.0,
        help="With --vad_sentence_max_duration_sec: cost of a cut after a sentence end where VAD found no "
        "silence (a clause end in a silence costs 5, a cut inside a phrase 20). Negative: cut only in VAD silences.",
    )
    vad.add_argument(
        "--vad_planner_max_duration_sec",
        type=float,
        default=None,
        help="Plan chunks of at most this many seconds from the VAD frame probabilities and the speaker "
        "diarization: cuts go into pauses where the diarizer hears nobody. Needs --sortformer_model. "
        "For languages the word-timestamp model does not cover.",
    )
    vad.add_argument(
        "--vad_planner_target_duration_sec",
        type=float,
        default=None,
        help="With --vad_planner_max_duration_sec: chunk length to aim for (default 0.8 of the maximum).",
    )
    vad.add_argument(
        "--vad_planner_min_duration_sec",
        type=float,
        default=None,
        help="With --vad_planner_max_duration_sec: shortest chunk where the audio allows (default 0.4 of the maximum).",
    )
    vad.add_argument(
        "--vad_planner_min_pause_sec",
        type=float,
        default=None,
        help="With --vad_planner_max_duration_sec: shortest pause the planner may cut in (default 0.15).",
    )
    vad.add_argument(
        "--vad_speech_source",
        choices=["silero", "activity"],
        default="silero",
        help="Where the speech probabilities of every chunking rule come from. 'activity': the activity head "
        "of the diarization model (--sortformer_model must have one, e.g. nvidia/Nemotron-3-Diarization); "
        "Silero is not run.",
    )
    vad.add_argument(
        "--vad_sentence_speakers",
        action="store_true",
        help="With --vad_sentence_max_duration_sec: also use the speakers of --sortformer_model. A silence "
        "between two different speakers is a free cut; a silence where a speaker is still active costs more.",
    )
    vad.add_argument(
        "--vad_sentence_speaker_window_sec",
        type=float,
        default=0.5,
        help="With --vad_sentence_speakers: seconds on each side of a silence in which the speakers are read.",
    )
    vad.add_argument(
        "--vad_sentence_speaker_active_cost",
        type=float,
        default=3.0,
        help="With --vad_sentence_speakers: cost added to a cut in a silence where a speaker is active.",
    )
    vad.add_argument(
        "--vad_sentence_speaker_change_cost",
        type=float,
        default=0.0,
        help="With --vad_sentence_speakers: cost of a cut in a silence between two different speakers, used "
        "where it is below the cost the punctuation gives. Negative: not used.",
    )
    vad.add_argument(
        "--vad_sentence_speaker_min_turn_sec",
        type=float,
        default=0.0,
        help="With --vad_sentence_speakers: speaker segments shorter than this do not count as a change of speaker.",
    )
    vad.add_argument(
        "--longform_chunking",
        choices=["auto", "sentence", "vad_sortformer"],
        default=None,
        help="Pick one chunking rule for long recordings and drop the stages the other one needs. "
        "'sentence': word timestamps + VAD, chunks end at sentence ends (--vad_sentence_max_duration_sec, "
        "--word_timestamps_model). 'vad_sortformer': VAD + diarization (--vad_planner_max_duration_sec, "
        "--sortformer_model). 'auto': 'sentence' when every --language is in --word_timestamps_languages, "
        "otherwise 'vad_sortformer'; pass the options of both rules. Unset: the options are used as given. "
        "With --vad_speech_source activity or --vad_sentence_speakers the 'sentence' rule keeps the "
        "diarization stage.",
    )
    vad.add_argument(
        "--vad_backend",
        choices=["torch", "onnx", "tensorrt"],
        default="torch",
        help="Silero inference backend.",
    )
    vad.add_argument(
        "--vad_tensorrt_engine",
        type=str,
        default=None,
        help="TensorRT engine path; required when --vad_backend=tensorrt.",
    )
    vad.add_argument(
        "--vad_batch_size",
        type=int,
        default=1,
        help="Recordings per VAD call; use a TensorRT engine profile that supports this value.",
    )
    vad.add_argument(
        "--vad_gpu_memory_gb",
        type=float,
        default=2.0,
        help="GPU memory in GB for each TensorRT VAD worker.",
    )
    vad.add_argument(
        "--vad_num_workers",
        type=int,
        default=None,
        help="Fixed VAD worker count; unset or non-positive lets the executor decide.",
    )

    sed = ap.add_argument_group("SED (Sound Event Detection)")
    sed.add_argument("--sed_checkpoint", type=str, default=None, help="Path to PANNs CNN14 checkpoint. Enables SED.")
    sed.add_argument(
        "--sed_backend",
        choices=["torch", "tensorrt"],
        default="torch",
        help="CNN14 inference backend.",
    )
    sed.add_argument(
        "--sed_tensorrt_engine",
        type=str,
        default=None,
        help="TensorRT engine path; required when --sed_backend=tensorrt.",
    )
    sed.add_argument("--sed_threshold", type=float, default=0.5, help="SED event confidence threshold.")
    sed.add_argument(
        "--sed_batch_size",
        type=int,
        default=32,
        help="SED GPU batch size; the TensorRT engine profile must support this value.",
    )
    sed.add_argument("--sed_gpu_memory_gb", type=float, default=4.0, help="GPU memory for SED stage.")
    sed.add_argument(
        "--sed_num_workers",
        type=int,
        default=None,
        help="Fixed SED worker count; unset or non-positive lets the executor decide.",
    )
    sed.add_argument(
        "--sed_emit_superclasses",
        type=lambda x: x.lower() not in ("false", "0", "no"),
        default=True,
        help="Emit superclass labels only — speech/music/noise (default: True). Set to False for all 527 AudioSet classes.",
    )

    lid = ap.add_argument_group("Language ID")
    lid.add_argument(
        "--langid_backend",
        type=str,
        default="speechbrain",
        choices=["ambernet", "speechbrain"],
        help="LangID backend: 'speechbrain' (VoxLingua107, 107 languages, default) or 'ambernet' (NeMo, 20 languages).",
    )
    lid.add_argument("--langid_model", type=str, default=None, help="Model name/path (default depends on backend).")
    lid.add_argument("--langid_gpu_memory_gb", type=float, default=4.0, help="GPU memory for LangID stage.")
    lid.add_argument(
        "--langid_max_workers",
        type=int,
        default=2,
        help="Hard cap on concurrent LangID actors per GPU (0/negative = executor autoscales). "
        "Default 2: prevents the autoscaler from packing ~10 actors on one GPU (a common "
        "SpeechBrain OOM cause when co-resident with other GPU stages).",
    )
    lid.add_argument("--langid_batch_size", type=int, default=16, help="LangID inference batch size.")
    lid.add_argument("--skip_langid", action="store_true", default=False, help="Skip language ID stage.")

    whisper_grp = ap.add_argument_group("Whisper LID (always active when language ID is enabled)")
    whisper_grp.add_argument(
        "--whisper_model_size",
        type=str,
        default="medium",
        help="Whisper model size (e.g. 'medium', 'large-v3'). Ignored when --whisper_model_path is set.",
    )
    whisper_grp.add_argument(
        "--whisper_model_path",
        type=str,
        default=None,
        help="Path to a local Whisper checkpoint (.pt file). When set, skips download and ignores --whisper_model_size.",
    )
    whisper_grp.add_argument(
        "--whisper_fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use FP16 Mel inputs on CUDA (disable with --no-whisper_fp16).",
    )
    whisper_grp.add_argument(
        "--whisper_backend",
        type=str,
        default="torch",
        choices=["torch", "tensorrt"],
        help="Encoder backend for Whisper LID. 'tensorrt' requires --whisper_tensorrt_engine.",
    )
    whisper_grp.add_argument(
        "--whisper_tensorrt_engine",
        type=str,
        default=None,
        help="Whisper encoder TensorRT plan from scripts/build_whisper_encoder_tensorrt_engine.py.",
    )

    words = ap.add_argument_group("Word timestamps (for --vad_sentence_max_duration_sec)")
    words.add_argument(
        "--word_timestamps_model",
        type=str,
        default=None,
        help="Local .nemo path or pretrained name of an ASR model that writes punctuation, e.g. "
        "nvidia/parakeet-tdt-0.6b-v3. Enables a pass over each whole recording (NeMo planned chunking, "
        "needs a NeMo with Speech PR #16656) that gives the VAD stage timed words.",
    )
    words.add_argument(
        "--word_timestamps_languages",
        type=str,
        nargs="+",
        default=list(PARAKEET_TDT_V3_LANGUAGES),
        help="Language codes --word_timestamps_model transcribes with punctuation; --longform_chunking auto "
        "uses sentence-end chunking for these only. Default: the 25 languages of nvidia/parakeet-tdt-0.6b-v3.",
    )
    words.add_argument("--word_timestamps_batch_size", type=int, default=32, help="30 s windows per forward pass.")
    words.add_argument(
        "--word_timestamps_batch_window", type=int, default=4, help="Recordings supplied to each stage call."
    )
    words.add_argument("--word_timestamps_gpu_memory_gb", type=float, default=8.0, help="GPU memory for the stage.")
    words.add_argument(
        "--word_timestamps_gpus",
        type=float,
        default=None,
        help="GPUs per actor (e.g. 1.0 for one full GPU). Overrides --word_timestamps_gpu_memory_gb.",
    )
    words.add_argument("--word_timestamps_num_workers", type=int, default=None, help="Fixed actor count.")

    diar = ap.add_argument_group("Speaker Diarization (Sortformer)")
    diar.add_argument(
        "--sortformer_model",
        type=str,
        default=None,
        help="HuggingFace model id or local .nemo path. Enables Sortformer diarization on full audio.",
    )
    diar.add_argument("--sortformer_gpu_memory_gb", type=float, default=8.0, help="GPU memory for Sortformer stage.")
    diar.add_argument(
        "--sortformer_gpus",
        type=float,
        default=None,
        help="GPUs per Sortformer actor (e.g. 1.0 for one full GPU). Overrides sortformer_gpu_memory_gb.",
    )
    diar.add_argument("--sortformer_batch_size", type=int, default=1, help="Sortformer inference batch size.")
    for name, meaning in (
        ("chunk_len", "streaming chunk size"),
        ("chunk_right_context", "right context"),
        ("fifo_len", "FIFO queue size"),
        ("spkcache_update_period", "speaker cache update period"),
        ("spkcache_len", "speaker cache size"),
    ):
        diar.add_argument(
            f"--sortformer_{name}",
            type=int,
            default=None,
            help=f"Sortformer {meaning} in encoder frames (80 ms); unset keeps the model's own value.",
        )
    diar.add_argument(
        "--sortformer_batch_window",
        type=int,
        default=None,
        help="Recordings supplied to each stage call; defaults to four inference batches.",
    )
    diar.add_argument(
        "--sortformer_num_workers",
        type=int,
        default=None,
        help="Fixed Sortformer worker count; unset or non-positive lets the executor decide.",
    )
    diar.add_argument(
        "--sortformer_backend",
        choices=["nemo", "tensorrt"],
        default="nemo",
        help="Sortformer inference backend.",
    )
    diar.add_argument("--sortformer_tensorrt_engine", type=str, default=None, help="Sortformer TensorRT plan.")
    diar.add_argument("--sortformer_tensorrt_config", type=str, default=None, help="Sortformer TensorRT runtime JSON.")
    diar.add_argument(
        "--sortformer_tensorrt_runtime_module",
        type=str,
        default=None,
        help="Matching Riva sortformer_modules.py.",
    )
    diar.add_argument(
        "--sortformer_precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp32",
        help="Sortformer inference precision.",
    )
    diar.add_argument(
        "--sortformer_compile_encoder",
        action="store_true",
        help="Compile the Sortformer encoder with torch.compile.",
    )
    diar.add_argument("--rttm_out_dir", type=str, default=None, help="Directory to write RTTM files.")

    io = ap.add_argument_group("I/O")
    io.add_argument(
        "--max_io_threads",
        type=int,
        default=8,
        help="Max concurrent threads per reader batch for loading audio from S3/object storage (default: 8).",
    )
    io.add_argument(
        "--read_concurrency",
        type=int,
        default=2,
        help="Max parallel Ray reader tasks (default: 2). Increase to overlap more S3/AIS reads.",
    )
    io.add_argument(
        "--writer_concurrency",
        type=int,
        default=1,
        help="Parallel Ray writer actors for opus + manifest output (default: 1).",
    )

    out = ap.add_argument_group("Output")
    out.add_argument("--target_sample_rate", type=int, default=16000, help="Output sample rate.")
    out.add_argument(
        "--no_save_audio",
        dest="save_audio",
        action="store_false",
        default=True,
        help="Write only the JSONL manifest — skip encoding the millions of per-segment opus "
        "files (avoids the inode blow-up on shared filesystems). Pair with "
        "--resampled_output_dir so the tarring stage can regenerate each clip's opus on "
        "the fly (tar_shards.py --opus-from-resampled).",
    )

    ex = ap.add_argument_group("Executor")
    ex.add_argument(
        "--executor",
        choices=["ray_data", "xenna"],
        default="ray_data",
        help="Backend executor. 'xenna' (Cosmos-Xenna) supports batch mode where stages run "
        "sequentially so GPU stages never co-reside (avoids single-GPU OOM/contention).",
    )
    ex.add_argument(
        "--execution_mode",
        choices=["streaming", "batch"],
        default="streaming",
        help="Xenna execution mode: 'batch' materializes each stage before the next (one GPU "
        "stage resident at a time); 'streaming' pipelines them. Only used with --executor xenna.",
    )

    return ap


def resolve_longform_chunking(args: argparse.Namespace, languages: list[str] | None) -> str | None:
    """Apply ``--longform_chunking``: choose the rule and clear the options of the other one.

    Returns ``"sentence"``, ``"vad_sortformer"`` or ``None`` (option unset, nothing changed).
    """
    rule = args.longform_chunking
    if rule is None:
        return None
    if rule == "auto":
        if not languages:
            msg = "--longform_chunking auto needs --language to choose the rule"
            raise ValueError(msg)
        covered = {code.lower() for code in args.word_timestamps_languages}
        # "pt-BR" and "pt_br" count as "pt".
        in_model = [lang.lower().replace("_", "-").split("-")[0] in covered for lang in languages]
        if all(in_model):
            rule = "sentence"
        elif not any(in_model):
            rule = "vad_sortformer"
        else:
            msg = (
                f"--longform_chunking auto: only some of {languages} are covered by the word-timestamp model; "
                "run them separately"
            )
            raise ValueError(msg)
    if rule == "sentence":
        if args.vad_sentence_max_duration_sec is None or not args.word_timestamps_model:
            msg = "sentence-end chunking needs --vad_sentence_max_duration_sec and --word_timestamps_model"
            raise ValueError(msg)
        args.vad_planner_max_duration_sec = None
        if args.vad_speech_source != "activity" and not args.vad_sentence_speakers:
            args.sortformer_model = None
            args.sortformer_tensorrt_engine = None
    else:
        if args.vad_planner_max_duration_sec is None or not (args.sortformer_model or args.sortformer_tensorrt_engine):
            msg = "VAD + Sortformer chunking needs --vad_planner_max_duration_sec and --sortformer_model"
            raise ValueError(msg)
        args.vad_sentence_max_duration_sec = None
        args.word_timestamps_model = None
    return rule


def _build_stages(args: argparse.Namespace, language_filter: list[str] | None) -> list:
    rule = resolve_longform_chunking(args, language_filter)
    if rule:
        logger.info(f"Long-form chunking rule for {language_filter or 'all languages'}: {rule}")
    if args.vad_planner_max_duration_sec is not None and not (args.sortformer_model or args.sortformer_tensorrt_engine):
        msg = "--vad_planner_max_duration_sec requires --sortformer_model"
        raise ValueError(msg)
    use_activity = args.vad_speech_source == "activity"
    if use_activity and (not args.sortformer_model or args.sortformer_backend != "nemo"):
        msg = "--vad_speech_source activity requires --sortformer_model with the nemo backend"
        raise ValueError(msg)
    if args.vad_sentence_speakers and not (args.sortformer_model or args.sortformer_tensorrt_engine):
        msg = "--vad_sentence_speakers requires --sortformer_model"
        raise ValueError(msg)
    if args.vad_sentence_speakers and args.vad_sentence_max_duration_sec is None:
        # The planner rule uses the speakers on its own; the option only concerns the sentence rule.
        args.vad_sentence_speakers = False
    corpus_filter = [args.corpus] if args.corpus else None
    vad_resources = Resources(cpus=1.0)
    if args.vad_backend == "tensorrt":
        vad_resources = Resources(cpus=1.0, gpu_memory_gb=args.vad_gpu_memory_gb)

    stages = [
        NeMoSpeechAudioReader(
            yaml_path=args.data_config,
            corpus_filter=corpus_filter,
            language_filter=language_filter,
            output_dir=args.output_dir,
            max_io_threads=args.max_io_threads,
            read_concurrency=args.read_concurrency,
            resampled_output_dir=args.resampled_output_dir,
            keep_waveform=not args.resampled_output_dir,
            max_audio_duration_sec=args.max_audio_duration_sec,
        ),
    ]

    if not args.resampled_output_dir:
        stages.append(MonoDownsampleStage(target_sample_rate=args.target_sample_rate))

    if args.sortformer_model or args.sortformer_tensorrt_engine:
        model_path = (
            args.sortformer_model if args.sortformer_model and args.sortformer_model.endswith(".nemo") else None
        )
        model_name = args.sortformer_model or "nvidia/diar_streaming_sortformer_4spk-v2"
        sortformer_batch_window = args.sortformer_batch_window
        if sortformer_batch_window is None:
            sortformer_batch_window = args.sortformer_batch_size * _SORTFORMER_BATCH_WINDOW_MULTIPLIER
        if sortformer_batch_window < 1:
            msg = f"--sortformer_batch_window must be positive, got {sortformer_batch_window}"
            raise ValueError(msg)
        if args.sortformer_gpus is not None:
            sortformer_resources = Resources(gpus=args.sortformer_gpus)
        else:
            sortformer_resources = Resources(gpu_memory_gb=args.sortformer_gpu_memory_gb)
        stages.append(
            InferenceSortformerStage(
                model_name=model_name,
                model_path=model_path,
                inference_batch_size=args.sortformer_batch_size,
                chunk_len=args.sortformer_chunk_len,
                chunk_right_context=args.sortformer_chunk_right_context,
                fifo_len=args.sortformer_fifo_len,
                spkcache_update_period=args.sortformer_spkcache_update_period,
                spkcache_len=args.sortformer_spkcache_len,
                store_activity=use_activity,
                batch_size=sortformer_batch_window,
                num_workers_override=(
                    args.sortformer_num_workers
                    if args.sortformer_num_workers is not None and args.sortformer_num_workers > 0
                    else None
                ),
                backend=args.sortformer_backend,
                tensorrt_engine_path=args.sortformer_tensorrt_engine,
                tensorrt_config_path=args.sortformer_tensorrt_config,
                tensorrt_runtime_module_path=args.sortformer_tensorrt_runtime_module,
                precision=args.sortformer_precision,
                compile_encoder=args.sortformer_compile_encoder,
                rttm_out_dir=args.rttm_out_dir,
                resources=sortformer_resources,
                filepath_key="resampled_audio_filepath" if args.resampled_output_dir else "audio_filepath",
            )
        )

    if args.vad_sentence_max_duration_sec is not None and not args.word_timestamps_model:
        msg = "--vad_sentence_max_duration_sec requires --word_timestamps_model"
        raise ValueError(msg)
    if args.word_timestamps_model:
        if args.word_timestamps_gpus is not None:
            word_resources = Resources(gpus=args.word_timestamps_gpus)
        else:
            word_resources = Resources(cpus=1.0, gpu_memory_gb=args.word_timestamps_gpu_memory_gb)
        stages.append(
            WordTimestampsStage(
                model_name=args.word_timestamps_model,
                inference_batch_size=args.word_timestamps_batch_size,
                batch_size=args.word_timestamps_batch_window,
                num_workers_override=(
                    args.word_timestamps_num_workers
                    if args.word_timestamps_num_workers is not None and args.word_timestamps_num_workers > 0
                    else None
                ),
                resources=word_resources,
                filepath_key="resampled_audio_filepath" if args.resampled_output_dir else "audio_filepath",
            )
        )

    stages.append(
        VADSegmentationStage(
            threshold=args.vad_threshold,
            min_interval_ms=args.min_interval_ms,
            min_duration_sec=args.min_duration_sec,
            max_duration_sec=args.max_duration_sec,
            speech_pad_ms=args.speech_pad_ms,
            merge_max_duration_sec=args.vad_merge_max_duration_sec,
            merge_pause_tiers_sec=tuple(args.vad_merge_pause_tiers_sec),
            merge_min_duration_sec=args.vad_merge_min_duration_sec,
            sentence_max_duration_sec=args.vad_sentence_max_duration_sec,
            sentence_min_word_gap_sec=args.vad_sentence_min_word_gap_sec,
            sentence_in_speech_cost=args.vad_sentence_in_speech_cost,
            sentence_language=language_filter[0] if language_filter and len(language_filter) == 1 else None,
            sentence_speakers=args.vad_sentence_speakers,
            sentence_speaker_window_sec=args.vad_sentence_speaker_window_sec,
            sentence_speaker_active_cost=args.vad_sentence_speaker_active_cost,
            sentence_speaker_change_cost=args.vad_sentence_speaker_change_cost,
            sentence_speaker_min_turn_sec=args.vad_sentence_speaker_min_turn_sec,
            planner_max_duration_sec=args.vad_planner_max_duration_sec,
            planner_target_duration_sec=args.vad_planner_target_duration_sec,
            planner_min_duration_sec=args.vad_planner_min_duration_sec,
            planner_min_pause_sec=args.vad_planner_min_pause_sec,
            speech_probability_key="speech_activity" if use_activity else None,
            backend=args.vad_backend,
            tensorrt_engine_path=args.vad_tensorrt_engine,
            batch_size=args.vad_batch_size,
            nested=False,
            filepath_key="resampled_audio_filepath" if args.resampled_output_dir else "audio_filepath",
            resources=vad_resources,
            num_workers_override=(
                args.vad_num_workers if args.vad_num_workers is not None and args.vad_num_workers > 0 else None
            ),
        )
    )
    stages.append(SqueezeWaveformStage())

    if args.sed_checkpoint:
        stages.append(
            SEDInferenceStage(
                checkpoint_path=args.sed_checkpoint,
                backend=args.sed_backend,
                tensorrt_engine_path=args.sed_tensorrt_engine,
                batch_size=args.sed_batch_size,
                num_workers_override=(
                    args.sed_num_workers if args.sed_num_workers is not None and args.sed_num_workers > 0 else None
                ),
                resources=Resources(gpu_memory_gb=args.sed_gpu_memory_gb),
            )
        )
        stages.append(
            SEDPostprocessingStage(
                threshold=args.sed_threshold,
                emit_superclasses=args.sed_emit_superclasses,
            )
        )

    if args.indic and args.skip_langid:
        msg = "--indic cannot be combined with --skip_langid"
        raise ValueError(msg)

    if not args.skip_langid:
        langid_max_workers = args.langid_max_workers if args.langid_max_workers > 0 else None
        if args.langid_backend == "speechbrain":
            from nemo_curator.stages.audio.inference.speechbrain_langid import SpeechBrainLangIDStage

            langid_source = args.langid_model or "speechbrain/lang-id-voxlingua107-ecapa"
            stages.append(
                SpeechBrainLangIDStage(
                    source=langid_source,
                    tag="primary",
                    batch_size=args.langid_batch_size,
                    max_workers=langid_max_workers,
                    resources=Resources(gpu_memory_gb=args.langid_gpu_memory_gb),
                )
            )
        else:
            langid_model = args.langid_model or "langid_ambernet"
            stages.append(
                AmberNetLangIDStage(
                    model_name=langid_model,
                    tag="primary",
                    batch_size=args.langid_batch_size,
                    max_workers=langid_max_workers,
                    resources=Resources(gpu_memory_gb=args.langid_gpu_memory_gb),
                )
            )

        if args.indic:
            from nemo_curator.stages.audio.inference.indic_canary_lid import IndicCanaryLangIDStage

            if not args.indic_canary_engine_dir:
                msg = "--indic_canary_engine_dir is required when --indic is set"
                raise ValueError(msg)
            stages.append(
                IndicCanaryLangIDStage(
                    engine_dir=args.indic_canary_engine_dir,
                    tag="secondary",
                    batch_size=args.indic_canary_batch_size,
                    max_workers=args.indic_canary_num_workers if args.indic_canary_num_workers > 0 else None,
                    kv_cache_free_gpu_memory_fraction=args.indic_canary_kv_cache_free_gpu_memory_fraction,
                    cross_kv_cache_fraction=args.indic_canary_cross_kv_cache_fraction,
                    resources=Resources(gpu_memory_gb=args.langid_gpu_memory_gb),
                )
            )

        if args.whisper_backend == "tensorrt" and not args.whisper_tensorrt_engine:
            msg = "--whisper_tensorrt_engine is required when --whisper_backend=tensorrt"
            raise ValueError(msg)

        from nemo_curator.stages.audio.inference.whisper_langid import WhisperLangIDStage

        whisper_tag = "tertiary" if args.indic else "secondary"
        stages.append(
            WhisperLangIDStage(
                tag=whisper_tag,
                model_size=args.whisper_model_size,
                model_path=args.whisper_model_path,
                fp16=args.whisper_fp16,
                batch_size=args.langid_batch_size,
                max_workers=langid_max_workers,
                backend=args.whisper_backend,
                tensorrt_engine=args.whisper_tensorrt_engine,
                resources=Resources(gpu_memory_gb=args.langid_gpu_memory_gb),
            )
        )

        stages.append(SelectBestLIDPredictionStage())

    stages.append(
        NeMoSpeechWriterStage(
            output_dir=args.output_dir,
            target_sample_rate=args.target_sample_rate,
            writer_concurrency=args.writer_concurrency,
            save_audio=args.save_audio,
        )
    )
    return stages


def main() -> None:
    args = _build_arg_parser().parse_args()

    if not args.data_config:
        msg = "--data_config is required"
        raise SystemExit(msg)

    language_filter = [lang.strip() for lang in args.language.split(",")] if args.language else None
    stages = _build_stages(args, language_filter)
    pipeline_name = "metadata_extraction"

    pipeline = Pipeline(name=pipeline_name, stages=stages)

    if args.executor == "xenna":
        from nemo_curator.backends.xenna import XennaExecutor

        executor = XennaExecutor(config={"execution_mode": args.execution_mode})
        logger.info(f"Executor: XennaExecutor (execution_mode={args.execution_mode})")
    else:
        from nemo_curator.backends.ray_data import RayDataExecutor

        executor = RayDataExecutor()
        logger.info("Executor: RayDataExecutor (streaming)")

    logger.info(f"Metadata extraction pipeline: {len(stages)} stages ({pipeline_name})")
    logger.info(f"  Output: {args.output_dir}")
    logger.info(f"  Input: {args.data_config}")
    if language_filter:
        logger.info(f"  Language filter: {language_filter}")
    if args.sortformer_model or args.sortformer_tensorrt_engine:
        sf_desc = (
            f"gpus={args.sortformer_gpus}/actor"
            if args.sortformer_gpus is not None
            else f"gpu_memory_gb={args.sortformer_gpu_memory_gb}"
        )
        model = args.sortformer_tensorrt_engine if args.sortformer_backend == "tensorrt" else args.sortformer_model
        batch_window = args.sortformer_batch_window
        if batch_window is None:
            batch_window = args.sortformer_batch_size * _SORTFORMER_BATCH_WINDOW_MULTIPLIER
        logger.info(
            f"  Sortformer: {model} ({sf_desc}, inference_batch_size={args.sortformer_batch_size}, "
            f"batch_window={batch_window}, workers={args.sortformer_num_workers or 'auto'}, "
            "on full audio before VAD)"
        )
    logger.info(
        f"  VAD: backend={args.vad_backend}, threshold={args.vad_threshold}, "
        f"min_interval_ms={args.min_interval_ms}, "
        f"speech_pad_ms={args.speech_pad_ms}, duration=[{args.min_duration_sec}, {args.max_duration_sec}]s, "
        f"batch_size={args.vad_batch_size}, workers={args.vad_num_workers or 'auto'}"
    )
    if args.vad_backend == "tensorrt":
        logger.info(f"  VAD GPU memory: {args.vad_gpu_memory_gb} GB/worker")
    if args.sed_checkpoint:
        logger.info(
            f"  SED: backend={args.sed_backend}, checkpoint={args.sed_checkpoint}, "
            f"batch_size={args.sed_batch_size}, workers={args.sed_num_workers or 'auto'}"
        )
        if args.sed_backend == "tensorrt":
            logger.info(f"  SED TensorRT engine: {args.sed_tensorrt_engine}")
    if not args.skip_langid:
        langid_desc = args.langid_model or (
            "speechbrain/lang-id-voxlingua107-ecapa" if args.langid_backend == "speechbrain" else "langid_ambernet"
        )
        parts = [f"primary={args.langid_backend} ({langid_desc})"]
        if args.indic:
            parts.append(f"secondary=IndicCanary ({args.indic_canary_engine_dir})")
            parts.append(f"tertiary=Whisper/{args.whisper_model_size} [{args.whisper_backend}]")
        else:
            parts.append(f"secondary=Whisper/{args.whisper_model_size} [{args.whisper_backend}]")
        parts.append("-> SelectBestLIDPrediction")
        logger.info(f"  LangID: {' + '.join(parts)}")
    logger.info(f"  Target sample rate: {args.target_sample_rate}Hz, writer_concurrency={args.writer_concurrency}")

    t0 = time.time()
    pipeline.run(executor=executor)
    elapsed = time.time() - t0
    logger.info(f"Pipeline finished in {elapsed / 60:.1f} min. Output: {args.output_dir}")


if __name__ == "__main__":
    main()
