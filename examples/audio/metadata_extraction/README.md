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
of a recording), `cut_pause` (silence after the chunk, seconds), `speech_duration` (seconds of VAD
speech inside the chunk; the rest of `duration` is silence) and `chunk_asr_text` (the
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

### Activity head and speakers of the diarization model

A Sortformer model with an activity head, such as `nvidia/Nemotron-3-Diarization`, scores every
10 ms frame as silence, one speaker or overlap. Two options use it in both rules:

- `--vad_speech_source activity` takes the speech probabilities from that head (`1 - P(silence)`)
  in place of Silero. `InferenceSortformerStage(store_activity=True)` keeps them from the
  diarization forward pass, so no extra pass is run and Silero is not loaded.
  - `sentence`: the probabilities are read on Silero's 32 ms grid and turned into speech segments
    with the same thresholds, minimum silence and padding.
  - `vad_sortformer`: the planner runs on the head's probabilities and the same model's speakers.
- `--vad_sentence_speakers` adds the speakers to the `sentence` rule. A silence between two
  different speakers is a free cut unless a word is timed across it (`cut_kind` is
  `speaker_change`). A silence in which a speaker is still active costs 3 more
  (`--vad_sentence_speaker_active_cost`). Speakers are read 0.5 s on each side of the silence
  (`--vad_sentence_speaker_window_sec`).

With either option `--longform_chunking auto` keeps the diarization stage for the `sentence` rule
too. The model card's offline streaming settings are `--sortformer_chunk_len 340
--sortformer_chunk_right_context 40 --sortformer_fifo_len 40 --sortformer_spkcache_update_period 300`.

```bash
python examples/audio/metadata_extraction/run_metadata_extraction.py \
    --data_config data.yaml --output_dir out --language de \
    --longform_chunking auto \
    --vad_speech_source activity --vad_sentence_speakers \
    --min_interval_ms 300 --speech_pad_ms 100 --min_duration_sec 0.25 --max_duration_sec 60 \
    --vad_sentence_max_duration_sec 60 --vad_sentence_in_speech_cost -1 \
    --word_timestamps_model nvidia/parakeet-tdt-0.6b-v3 \
    --vad_planner_max_duration_sec 60 --vad_planner_min_pause_sec 0.3 \
    --sortformer_model /path/to/Nemotron-3-Diarization.nemo \
    --sortformer_chunk_len 340 --sortformer_chunk_right_context 40 \
    --sortformer_fifo_len 40 --sortformer_spkcache_update_period 300 \
    --skip_langid --no_save_audio
```

Share of cuts at a sentence end of the human reference, 60 s maximum, mean over seven languages
(en de es fr it pt ru). DavidAI counts a cut between two human turns as a sentence end, which
favours cuts at speaker changes, and the diarization model lists DavidAI among its training data;
the long-form column is the fairer one. Differences below 2 points are within the noise.

| Rule | DavidAI two-speaker mix | DavidAI per channel | Long-form |
|---|---|---|---|
| `sentence` (Silero + Parakeet) | 68.8% | 73.9% | 71.0% |
| `sentence` with the activity head and speakers | 75.5% | 78.4% | 71.7% |
| `vad_sortformer` (Silero + Sortformer v2.1) | 64.8% | 71.9% | 60.4% |
| `vad_sortformer` with the activity head and its speakers | 64.0% | 71.1% | 61.6% |

The speaker settings of the `sentence` rule keep their defaults (change cost 0, no minimum turn,
active cost 3, window 0.5 s). A search over 136 combinations, chosen on half of the recordings and
checked on the other half, moved the share by 0.3 points or less, and the best combination was
within noise of the rule without speakers (-0.1 points, 95% interval -0.3 to +0.2).

## Recommended settings

| Setting | Value | Why |
|---|---|---|
| Maximum chunk length | 60 s | More sentence ends to choose from; see the results below |
| Minimum silence for a cut (`--min_interval_ms`) | 300 | Shorter and longer values made no measurable difference |
| Cuts only in VAD silences (`--vad_sentence_in_speech_cost -1`) | on | No cut between two words that VAD did not separate |
| Repeated-words check in ASR (`--repeated_min_word_rate`, ASR pipeline) | 1.0 | A chunk where the speaker only listens is not flagged as a hallucination; see problem 4 below |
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

## Problems to expect with long-form recordings

Chunking is only the first step: each chunk then goes through ASR and the LLM text stages on its
own, and the chunk texts are joined back into one transcript. The problems below come from that
"cut, process separately, join" workflow. The examples and counts are from DavidAI D12a two-speaker
conversations with human transcripts: 80 recordings (about 17 h) per language in English, German,
Spanish, French, Italian, Portuguese and Russian, `sentence` rule, 60 s maximum, Qwen3-Omni ASR,
then PnC, TN and ITN per chunk. `‖` marks a chunk cut.

### 1. A sentence is cut in the middle

Even with the `sentence` rule some cuts are not at a sentence end, because the word-timestamp model
did not write one within the maximum chunk length.

| | en | de | es | fr | it | pt | ru |
|---|---|---|---|---|---|---|---|
| Cuts not at a sentence end | 7% | 5% | 22% | 20% | 23% | 3% | 15% |
| Human sentence ends that `parakeet-tdt-0.6b-v3` also marks | 84% | 83% | 57% | 46% | 70% | 74% | 71% |

The ASR model then closes the first half with a full stop and starts the second with a capital:

| | Text around the cut |
|---|---|
| Human transcript | …he was over in Peru [tap] and he was looking at some, uh, you know, Peruvian… |
| `parakeet-tdt-0.6b-v3`, whole recording | …he was over in Peru ‖ and he was looking at some uh you know Peruvian… |
| Qwen3-Omni on the two chunks, joined | …he was over in Peru. ‖ And he was looking at some uh you know Peruvian… |
| Human transcript | …on my day off, um, set the time for that, and then, um, not do it the rest of the week… |
| `parakeet-tdt-0.6b-v3`, whole recording | …on my day off. Um, set the time for that, ‖ and then um not do it the rest of the… |
| Qwen3-Omni on the two chunks, joined | …on my day off. Um, set the time for that. ‖ And then um not do it the rest of the… |

How much it matters: joining the chunk texts and re-dividing them into sentences before the LLM
stages, with or without removing these false breaks, did not bring the final sentences closer to
the human ones in any of the seven languages (same WER, same share of human sentences reproduced).
It improved commas by 1 to 6 F1 points. The false break stays visible in the text, but it does not
damage the LLM stages.

### 2. One chunk of a recording is not normalized

Each LLM stage checks its own output and, when the check fails, keeps its input for that chunk
(fallback). The other chunks of the same recording are processed normally, so one recording ends
up with mixed styles:

| Chunk | Final text |
|---|---|
| Chunk 4, ITN fell back (word count changed) | …c'était entre **mille et deux mille** euros par année. |
| Chunk 6 of the same recording, ITN applied | …peut-être, allez, **1 à 2** fois par an, c'est tout… |
| Chunk, PnC fell back | Oui c'est c'est sûr que c'est euh bah c'est ça agit sur le mental hein qu'on le veuille ou non… |
| Next chunk, PnC applied | Et c'est c'est tout un travail supplémentaire qu'il faut faire sur soi-même, je pense. |

A fallback is rare per chunk, but a long recording has many chunks, so it is common per recording:

| | en | de | es | fr | it | pt | ru |
|---|---|---|---|---|---|---|---|
| Recordings (of 80) with at least one chunk where PnC, TN or ITN fell back | 7 | 15 | 6 | 50 | 11 | 6 | 17 |

In French, PnC fell back on 6.7% of chunks (the output had more words than the input). Feeding
sentences instead of whole chunks lowered that to 2.7%.

What to decide: accept mixed styles, retry the failed chunk, or mark the recording so that training
can use the field that is consistent across all its chunks.

### 3. The ends of chunks need care when joining

- **No sentence-end mark where a chunk ends.** The cut was at a sentence end, but the ASR text of
  the chunk ends without a mark (sometimes the whole chunk has none), so the join runs two
  sentences together. Share of such chunks: en 28%, it 17%, fr 10%, es 6%, de 3%, ru 3%, pt 2%.
  Examples: `…I were going to do this all over again ‖ And having somebody there who can kind…`
  and `…uh-huh uh-huh oh that sounds dangerous oh okay ‖ Oh okay. Oh they're like…`. The
  word-timestamp model had a full stop at both cuts. The join must not assume that every chunk
  text ends with a mark.
- **Empty chunks.** 43 of 7,750 chunks were flagged as hallucination and left empty; see
  problem 4 for why. The joined transcript silently loses that speech, so it is no longer a
  complete transcript of the recording, and nothing in the recording-level row says so.
- **Very short chunks.** 4 to 33 chunks per language are shorter than 2 s, for example `Thanks.`
  (0.58 s), `Bye bye.` (0.62 s), `Chiaro.` (0.62 s). ASR handled the ones we looked at correctly;
  the concern is language ID and any filter with a minimum duration, which can drop the last words
  of a recording.
- **Output length.** The ASR and LLM token limits were tuned for chunks up to 40 s. At 60 s they
  must be raised (ASR 256 to 512 output tokens, LLM 512 to 768), or the end of a chunk is cut off.
- **Join order and gaps.** Chunks must be joined by `offset`, not by output order, and the
  per-chunk fields (`cut_kind`, `cut_pause`) must survive every stage for the join to know what
  kind of boundary it is closing.

### 4. Low character rate: correct chunks look like hallucinations

In a conversation one speaker listens for long stretches and only says "mhm" or "yeah". Short VAD
segments would give each back-channel its own half-second clip. A long-form chunk packs a whole
listening stretch, silences included, into one 40 to 60 s chunk with a few words in it. Its
character rate (characters of text per second of chunk) is then far below normal speech, and its
text is a short list of repeated words. Both are what the hallucination filters look for.

| | en | de | es | fr | it | pt | ru |
|---|---|---|---|---|---|---|---|
| Median character rate of a chunk (chars/s) | 7.9 | 10.2 | 9.4 | 10.6 | 10.1 | 7.3 | 9.2 |
| Chunks below 4 chars/s | 22% | 17% | 21% | 15% | 17% | 25% | 20% |
| Chunks below 2 chars/s | 12% | 9% | 14% | 9% | 10% | 8% | 13% |
| Audio in chunks below 4 chars/s (of about 17 h) | 3.4 h | 2.2 h | 2.9 h | 1.7 h | 1.9 h | 4.1 h | 2.3 h |

These chunks are not hallucinations. In 1,447 of the 1,541 chunks below 4 chars/s (94%) the human
transcript of the same span is below 4 chars/s too, and only 5 have a human transcript at a normal
rate (6 chars/s or more), where ASR really lost speech. Examples:

| Chunk | Chars/s, ASR | Chars/s, human | ASR text | Human text |
|---|---|---|---|---|
| 38.3 s | 0.78 | 0.91 | Oh yeah yeah yeah. Oh yeah, for sure. | Oh, yeah, yeah, yeah. Ugh. Yeah, for sure. |
| 59.6 s | 1.64 | 1.68 | Oh, that doesn't sound good. Mhm. Mhm. Mhm. Uh oh. Oh no. Right. That's so true… | Oh, that doesn't sound good. Mhm. Mhm. Mhm. Uh-oh. Oh, no. Right. That's so true… |
| 55.3 s | 1.90 | 1.92 | It's true. Mhm. Yeah. Mhm. Oh. Mhm. Oh cool, I love Wolverine. I get that… | It's true. Mhm. Yeah. Mhm. Aw. Mhm. Oh, cool, I love Wolverine. I get that… |

What goes wrong:

- **Any minimum character rate drops them.** The hallucination stage on this branch has no
  low-character-rate check any more (it was removed upstream; only `max_char_rate` is left, and the
  `--char_rate_threshold` argument of the post-processing example is a leftover that the stage no
  longer accepts). But a filter of that kind anywhere later, for example the old 4 chars/s
  threshold or a minimum tokens-per-second rule when training data is loaded, would remove 15 to
  25% of the chunks of a conversation, nearly all of them correct.
- **The repeated-words check drops them.** All 8 English chunks left empty in this run were
  correct back-channel transcripts flagged by the `repeated_ngrams` check, for example
  `Mhm. Yeah. Yeah, yeah. Mhm. Mhm. Yeah.` and `Uh-huh. Mhm. Yeah. Yeah. Mhm. Oh, okay. Mhm. Mhm.`
  (41 to 59 s each).

What this branch provides for it:

| Piece | What it does |
|---|---|
| `speech_duration` on every chunk row (`sentence` rule) | Seconds of VAD speech inside the chunk. `duration - speech_duration` is silence. Rates can be computed over speech, not over the chunk. |
| `--repeated_min_word_rate` (ASR pipeline, `WhisperHallucinationStage.repeated_min_word_rate`) | The repeated-words check runs only on text with at least this many words per second. Default 0 keeps the old behaviour; use 1.0 for long-form chunks. |
| `join_chunks.py` (next to this README) | Joins the chunk rows of each recording in time order and reports `complete`, `missing_spans`, and `char_rate` for the whole recording. |

Rules that follow from the measurements:

- **Character rate: check the joined recording, not the chunk.** Over a whole recording the
  listening stretches average out. Below 4 chars/s: 15 to 25% of chunks, but 0 to 8 of 80
  recordings per language; below 2 chars/s no recording at all.
- **Repeated words: keep it per chunk, with the word-rate limit.** On joined text it would flag
  most recordings (76 of 80 in English), because any long transcript repeats common words. With
  `--repeated_min_word_rate 1.0`, the 36 chunks this check flagged in the seven languages would
  not have been flagged: all of them have at most 0.62 words per second.
- **Known phrases, long words, maximum character rate: per chunk, as before.**

The trade-off: a recording-level rate cannot see one bad chunk. If ASR returns nothing for 60 s of
real speech, the average of the recording hardly moves. That chunk shows up as a missing span
instead.

#### Joining the chunks

```bash
python examples/audio/metadata_extraction/join_chunks.py \
    --input <ASR or text-stage output dir> --output recordings.jsonl \
    --text_key abbreviated_text \
    --recover_text_key primary_model_prediction \
    --min_char_rate 2.0
```

One output row per recording: `text`, `num_chunks`, `complete`, `missing_spans`
(`[start, end, reason]` of every chunk that has no text in the join), `num_recovered_chunks`,
`duration`, `speech_duration`, `char_rate`, `char_rate_basis` (`speech` when the chunk rows have
`speech_duration`, otherwise `duration`) and `low_char_rate`.

`--recover_text_key` puts the unfiltered ASR text back for a flagged chunk when the only reason
for the flag is the repeated-words check and the chunk is sparse (below
`--recover_max_word_rate`, default 1 word/s). It is for outputs that were produced without
`--repeated_min_word_rate`. On the D12a outputs:

| | en | de | es | fr | it | pt | ru |
|---|---|---|---|---|---|---|---|
| Recordings (of 80) with a missing span, plain join | 5 | 7 | 9 | 1 | 1 | 10 | 5 |
| With `--recover_text_key` | 0 | 0 | 3 | 1 | 1 | 0 | 2 |
| Chunks recovered | 8 | 7 | 7 | 0 | 0 | 11 | 3 |

A recording that still has a missing span is not dropped: it is marked (`complete: false`), so a
user who needs full transcripts can filter on it and a user who trains on single chunks loses
nothing. The 8 recovered English chunks were checked against the human transcript and are
correct; the other languages were not checked chunk by chunk.

Not handled: the chunker still packs a listening stretch into one chunk (there is no maximum
silence inside a chunk), and a minimum-rate rule outside this pipeline (for example when training
data is loaded) has to use `speech_duration` or the recording-level rate itself.

### 5. Language ID per chunk, and code-switched recordings

Language ID runs on every chunk (SpeechBrain VoxLingua107 first, Whisper second; a chunk is kept
when the two agree or Whisper says English, otherwise it is marked `skipped`). The language of
each D12a recording is known, so every chunk label can be checked.

| | en | de | es | fr | it | pt | ru |
|---|---|---|---|---|---|---|---|
| Chunks with the right language | 99% | 69% | 68% | 75% | 75% | 78% | 12% |
| Chunks skipped because the two models disagree | 0% | 21% | 22% | 17% | 17% | 18% | 79% |
| Chunks labelled English in a non-English recording | - | 95 | 93 | 57 | 55 | 45 | 60 |
| Recordings (of 80) with at least one wrong or skipped chunk | 7 | 76 | 72 | 71 | 71 | 68 | 80 |
| Whisper alone right | 99% | 89% | 89% | 91% | 91% | 95% | 90% |
| SpeechBrain alone right | 72% | 69% | 68% | 75% | 75% | 79% | 12% |

Two different failures:

- **The two models disagree and the chunk is skipped, although Whisper is right.** This is most of
  the loss. SpeechBrain gives a different language with low confidence, and Whisper's correct
  label is not used:

  | Recording | Chunk | SpeechBrain | Whisper | Words in the chunk |
  |---|---|---|---|---|
  | de | 49.6 s | hr, 0.11 | de, 0.99 | Ja. Yeah, aber gut, das ist ja schon mal ein guter Hinweis… |
  | fr | 56.1 s | ms, 0.10 | fr, 1.00 | Oui. Okay. Alors, ce qui pourrait être intéressant… |
  | pt | 52.8 s | yo, 0.11 | pt, 1.00 | Entendi. Olha, é de fato bastante delicada a sua situação… |
  | ru | 48.8 s | be, 0.84 | ru, 0.98 | У тебя, смотри, получается, приоритет… |

  In Russian SpeechBrain answers Belarusian or Croatian on almost every chunk, including chunks
  with 20 s of speech or more (13% right), so 79% of the chunks are skipped.
- **A listening chunk is labelled English.** A chunk with a few back-channels has almost no
  speech in it and both models fall back to English. These chunks have a median of 2 to 6 s of
  speech in about 40 to 50 s of chunk:

  | Recording | Chunk | Speech in it | SpeechBrain | Whisper | Words in the chunk |
  |---|---|---|---|---|---|
  | de | 35.9 s | 2.7 s | hi, 0.22 | en, 0.89 | Mm-hmm. Mm-hmm. |
  | de | 58.1 s | 4.8 s | bo, 0.92 | en, 0.81 | Yeah. Okay. Ja. |
  | es | 59.2 s | 6.3 s | ms, 0.09 | en, 0.91 | Claro, mhm, Ah, muy bien, |

  ASR and the LLM stages are then prompted in English for a German or Spanish chunk.

What this means for a rule on the whole recording:

- **"Drop the recording when a chunk has a wrong language" cannot be used as it is.** 68 to 80 of
  80 recordings per language have at least one wrong or skipped chunk, and every one of these
  recordings is in a single language.
- **A wrong label on a chunk is not code-switching either.** None of the mismatches above is a
  language switch. Real switching in this data is a few borrowed words inside a sentence, for
  example `…игра в покер или в Dungeons and Dragons или что-то такое…` (4 of 1,057 Russian chunks
  contain Latin-script words), and language ID on audio does not see that at all.

What to decide. A rule that the measurements support:

1. Decide the language once per recording, from the chunks with enough speech
   (`speech_duration`, for example 10 s or more), weighted by speech time, and give that language
   to every chunk of the recording. Short and listening chunks do not vote.
2. Mark a recording as code-switched only when chunks with enough speech, covering a real share of
   the recording, agree on a second language. Not measured here: D12a has no such recordings.
3. Drop a recording only when its chunks with enough speech do not agree on any language.

Not implemented on this branch. The first job that produced these labels needed two fixes that
are not in the container: the `openai-whisper` package, and a model cache outside the home
directory.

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
