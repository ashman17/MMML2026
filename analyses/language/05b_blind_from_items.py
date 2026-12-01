"""Regenerate Step E (blind Qwen, four option rotations) from the repo's data/items.jsonl.

The original run read a text cache built by steps 00-01, which are not in the repo. This wrapper builds the same
per-question table (id, category, explore/confirm split, gold answer, parsed stem and options) from
data/items.jsonl and data/keys.jsonl, then reuses blind_vlm.py's prompts, scoring and analysis unchanged.
Its main product is outputs/05_circular_questions.csv, which `workflow.py subset --blind-csv` reads.

Run from this directory on a GPU node:  python 05b_blind_from_items.py --quantization none
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import blind_vlm
from common import LETTERS, OUTPUTS, load_split, parse_question

ROOT = Path(__file__).resolve().parents[2]
CATEGORY_EN = {   # workflow.py question_type -> the labels used in this analysis
    "Positional Relationship (Cam.–Cam.)": "Pos: Cam-Cam",
    "Positional Relationship (Cam.–Obj.)": "Pos: Cam-Obj",
    "Positional Relationship (Cam.–Reg.)": "Pos: Cam-Reg",
    "Positional Relationship (Obj.–Obj.)": "Pos: Obj-Obj",
    "Positional Relationship (Obj.–Reg.)": "Pos: Obj-Reg",
    "Positional Relationship (Reg.–Reg.)": "Pos: Reg-Reg",
    "Attribute (Meas.)": "Attr: Measure",
    "Attribute (Appr.)": "Attr: Appearance",
    "Motion (Cam.)": "Motion: Cam",
    "Motion (Obj.)": "Motion: Obj",
    "MSR": "Multi-step",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def question_table(data_dir: Path) -> pd.DataFrame:
    keys = {row["id"]: str(row["answer"]).strip().upper() for row in read_jsonl(data_dir / "keys.jsonl")}
    split = load_split()
    split_of = {i: name for name in ("explore", "confirm") for i in split[name]}
    rows = []
    for item in read_jsonl(data_dir / "items.jsonl"):
        stem, opts = parse_question(item["question"])
        answer = keys[item["id"]]
        if answer not in LETTERS:
            raise ValueError(f"Item {item['id']}: answer {answer!r} is not A-D")
        rows.append({"id": int(item["id"]), "category_en": CATEGORY_EN[item["question_type"]],
                     "split": split_of[int(item["id"])], "answer": answer, "stem": stem,
                     **{f"opt_{letter}": opts[letter] for letter in LETTERS}})
    return pd.DataFrame(rows).sort_values("id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--model", default=blind_vlm.PRIMARY_MODEL)
    parser.add_argument("--quantization", choices=("auto", "4bit", "none"), default="none",
                        help="none = bf16 on a 40-48 GB GPU; the original Colab run used 4bit on a T4")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="score only the first N questions (smoke test)")
    parser.add_argument("--raw-path", type=Path, default=blind_vlm.RAW_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS)
    args = parser.parse_args()

    df = question_table(args.data_dir)
    if args.limit:
        df = df.iloc[:args.limit]
    tasks = blind_vlm.build_tasks(df)
    # No fallback model: a different checkpoint would not be the blind floor for Qwen2.5-VL-7B.
    loaded = blind_vlm.score_tasks(tasks, args.model, None, args.quantization, args.batch_size,
                                   args.raw_path, trust_remote_code=False)
    blind_vlm.analyze(args.raw_path, loaded, output_dir=args.output_dir)
    print(f"Wrote {args.output_dir / '05_circular_questions.csv'}")


if __name__ == "__main__":
    main()
