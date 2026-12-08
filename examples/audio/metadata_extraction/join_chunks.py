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

"""Join the chunk rows of long recordings into one row per recording (CPU, no models).

    python join_chunks.py --input <dir or .jsonl with chunk rows> --output recordings.jsonl \
        --text_key itn_raw --recover_text_key primary_model_prediction --min_char_rate 2.0

Each output row has the joined ``text``, ``complete`` / ``missing_spans`` (chunks a filter dropped),
``char_rate`` over the whole recording and ``low_char_rate``. See
``nemo_curator.stages.audio.segmentation.chunk_join`` and the README next to this script.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

from nemo_curator.stages.audio.segmentation.chunk_join import DEFAULT_RECORDING_KEYS, join_chunks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="A .jsonl manifest of chunk rows, or a directory searched for *.jsonl.")
    ap.add_argument("--output", required=True, help="Output .jsonl, one row per recording.")
    ap.add_argument("--text_key", required=True, help="Chunk text field to join, e.g. abbreviated_text or itn_raw.")
    ap.add_argument(
        "--recording_key",
        action="append",
        default=None,
        help=f"Field that names the recording a chunk belongs to (repeatable; default: first of {DEFAULT_RECORDING_KEYS}).",
    )
    ap.add_argument(
        "--recover_text_key",
        default=None,
        help="Unfiltered ASR text field (e.g. primary_model_prediction): used for sparse chunks that only the "
        "repeated-words check flagged (back-channels). Default: flagged chunks stay out of the text.",
    )
    ap.add_argument("--recover_max_word_rate", type=float, default=1.0, help="Recover only chunks below this many words/s.")
    ap.add_argument("--min_char_rate", type=float, default=None, help="Mark recordings below this many chars/s (low_char_rate).")
    ap.add_argument("--skip_me_key", default="_skipme")
    args = ap.parse_args()

    paths = [args.input] if os.path.isfile(args.input) else sorted(glob.glob(os.path.join(args.input, "**", "*.jsonl"), recursive=True))
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    recordings = join_chunks(
        rows,
        args.text_key,
        recording_keys=tuple(args.recording_key) if args.recording_key else DEFAULT_RECORDING_KEYS,
        recover_text_key=args.recover_text_key,
        recover_max_word_rate=args.recover_max_word_rate,
        skip_me_key=args.skip_me_key,
        min_char_rate=args.min_char_rate,
    )
    with open(args.output, "w", encoding="utf-8") as f:
        for row in recordings:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    incomplete = sum(not row["complete"] for row in recordings)
    low = sum(bool(row.get("low_char_rate")) for row in recordings)
    print(
        f"{len(rows)} chunks -> {len(recordings)} recordings; {incomplete} incomplete, "
        f"{sum(row['num_recovered_chunks'] for row in recordings)} chunks recovered"
        + (f", {low} below {args.min_char_rate} chars/s" if args.min_char_rate is not None else "")
    )


if __name__ == "__main__":
    main()
