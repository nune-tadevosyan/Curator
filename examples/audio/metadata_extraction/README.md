# Metadata extraction: chunking long recordings

`run_metadata_extraction.py` can turn recordings of any length into chunks that an ASR model can
transcribe one by one. This page covers that part of the script: which chunking rule to use, how to
run it, and what was measured.

## The problem

A long recording has to be cut before ASR. If a cut falls in the middle of a sentence, the ASR model
transcribes two half-sentences. It usually closes the first with a full stop and starts the second
with a capital, so the transcript of the recording, stitched back together from the chunks, shows a
sentence break where there is none.

Cutting only at silences is not enough: people pause inside sentences. With plain VAD chunking about
4 in 10 cuts land mid-sentence.

## Two chunking rules, picked by language

| Rule | What decides a cut | Needs | Use for |
|---|---|---|---|
| `sentence` | A VAD silence that follows the end of a sentence | A NeMo ASR model that writes punctuation and word timestamps | Languages that model covers |
| `vad_sortformer` | A VAD pause where the diarizer hears nobody; long pauses and speaker changes score best | A Sortformer diarization model | Every other language |

`--longform_chunking auto` picks `sentence` when every `--language` is in
`--word_timestamps_languages` (default: the 25 languages of `nvidia/parakeet-tdt-0.6b-v3`) and
`vad_sortformer` otherwise. It builds only the stages the chosen rule needs. Pass the options of
both rules; the unused ones are ignored.

### `sentence`

1. `WordTimestampsStage` transcribes each whole recording with the word-timestamp model, using NeMo's
   planned chunking (30 s windows with 2 s of context on each side). The output is one list of timed,
   punctuated words per recording. It is used only to place cuts; it is not a label.
2. `VADSegmentationStage(sentence_max_duration_sec=...)` groups the VAD speech segments into chunks
   of at most the maximum duration. A cut after a sentence end costs nothing, after a clause end a
   little, inside a phrase a lot, and the grouping with the lowest total cost over the whole
   recording is taken. Sentences are packed up to the maximum, so chunks are as long as they can be.

Each chunk row gets `cut_kind` (`sentence`, `clause`, `phrase`, `word`, or `end` for the last chunk
of a recording), `cut_pause` (silence after the chunk, seconds) and `chunk_asr_text` (the
word-timestamp model's words in the chunk).

Sentence and clause ends are read from the last character of a word. The list covers the Latin,
Cyrillic and Greek scripts, Chinese and Japanese (`。？！`), the Indic danda (`।`), Arabic and Urdu
(`؟`, `۔`), Armenian (`։`), Khmer, Burmese, Tibetan and Ethiopic. Two marks mean a sentence end in
one language only and are used when a single `--language` is given: `;` in Greek (`el`) and `:` in
Armenian (`hy`). A language written without sentence-end marks, such as Thai or Lao, gives this rule
nothing to cut on; use `vad_sortformer` for it.

The NeMo on `PYTHONPATH` must have planned chunking (NeMo Speech PR #16656); the stage fails with a
clear message otherwise.

### `vad_sortformer`

`VADSegmentationStage(planner_max_duration_sec=...)` plans chunks from the Silero frame
probabilities and the Sortformer segments (`longform_cuts.plan_longform_cuts`). Chunk lengths are
kept between a minimum and the maximum and pulled towards a target; by default the minimum is 0.4
and the target 0.8 of the maximum.

## Recommended settings

| Setting | Value | Why |
|---|---|---|
| Maximum chunk length | 60 s | More sentence ends to choose from; see the results below |
| Minimum silence for a cut (`--min_interval_ms`) | 300 | Shorter and longer values made no measurable difference |
| Cuts only in VAD silences (`--vad_sentence_in_speech_cost -1`) | on | No cut between two words that VAD did not separate |
| Planner minimum and target | defaults (24 s and 48 s at a 60 s maximum) | A minimum above half the maximum can leave stretches that cannot be split |

```bash
python examples/audio/metadata_extraction/run_metadata_extraction.py \
    --data_config data.yaml --output_dir out --language de \
    --longform_chunking auto \
    --min_interval_ms 300 --speech_pad_ms 100 --min_duration_sec 0.25 --max_duration_sec 60 \
    --vad_sentence_max_duration_sec 60 --vad_sentence_in_speech_cost -1 \
    --word_timestamps_model nvidia/parakeet-tdt-0.6b-v3 \
    --vad_planner_max_duration_sec 60 \
    --sortformer_model /path/to/diar_streaming_sortformer_4spk-v2.1.nemo \
    --skip_langid --no_save_audio
```

`--max_duration_sec` is also Silero's own limit for one stretch of speech: speech that runs longer
than this without a silence is split by Silero.

To force one rule, use `--longform_chunking sentence` or `--longform_chunking vad_sortformer`.

## Results

Share of cuts that land at a sentence end. Every cut is in a VAD silence of at least 0.3 s and no
audio is skipped.

**English long-form recordings (54 recordings, 24.5 h).** Reference: the punctuation of
`parakeet-tdt-0.6b-v3` on the whole recording. This reference is not independent of the `sentence`
rule, which uses the same words.

| Rule | 40 s maximum | 50 s | 60 s |
|---|---|---|---|
| VAD only | 58% | 59% | 60% |
| `vad_sortformer` | 60% | 61% | 64% |
| `sentence` | 83% | 88% | 91% |

Mid-sentence cuts per hour of audio at 40 / 50 / 60 s: `sentence` 16.7 / 10.0 / 6.3,
`vad_sortformer` 43.1 / 33.2 / 25.6.

**English two-speaker conversations with human transcripts (153 conversations, 37.7 h).**
Reference: the human segments and their punctuation. Only cuts that fall between two human segments
can be judged (about 4 to 5 in 10).

| Rule | 40 s maximum | 60 s |
|---|---|---|
| VAD only | 64% | 62% |
| `vad_sortformer` | 70% | 69% |
| `sentence` | 87% | 89% |

What the measurements say:

- `sentence` is 20 to 30 points ahead of the rules that do not use words.
- A longer maximum helps `sentence` most: 83% at 40 s, 91% at 60 s.
- Sortformer adds 2 to 4 points over VAD alone on long-form recordings and 6 to 8 on two-speaker
  conversations.
- For `vad_sortformer`, the minimum chunk length (10, 20 or 30 s) and the minimum silence (0.15 to
  0.5 s) change the result by a point or two at most.

## Limits

- **Languages without a word-timestamp model get the weaker rule.** With `vad_sortformer` roughly
  4 in 10 cuts are still mid-sentence. The figures above are from English; the rule does not depend
  on the language, but it has not been measured with a reliable reference in other languages.
- **The `sentence` rule is as good as the model's punctuation.** A model that writes few sentence
  ends leaves few places to cut. Check a new word-timestamp model's punctuation before adding its
  languages to `--word_timestamps_languages`.
- **ASR and text stages downstream have been run on chunks up to 40 s.** Check them at the chunk
  length you choose before a large run.
- **The `sentence` rule needs one more GPU pass** over every recording (about 500 times faster than
  real time for `parakeet-tdt-0.6b-v3` on one GPU).
