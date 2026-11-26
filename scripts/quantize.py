#!/usr/bin/env python3
"""Quantize Arctic (or the orchestrator) with llm-compressor, calibrated on text-to-SQL prompts.

    pip install llmcompressor datasets
    python scripts/quantize.py --model Snowflake/Arctic-Text2SQL-R1-7B --scheme W4A16 --out out/arctic-W4A16
    python scripts/quantize.py --model Snowflake/Arctic-Text2SQL-R1-7B --scheme FP8_DYNAMIC --out out/arctic-fp8
    # then:  MODEL=out/arctic-W4A16 QUANT=prequantized ./scripts/serve_arctic.sh

W4A16 (GPTQ) needs calibration data; we build it from Arctic's own prompt layout over the SQLite databases you
pass with --db (use your real schemas for best results). FP8_DYNAMIC needs none. NOTE: written against the
llm-compressor `oneshot` API; I could not run it here (no GPU) -- if the API moved, adjust the 3 marked lines.
After quantizing, re-run `t2sql eval` on a slice: 4-bit SQL generation can lose a few EX points.
"""
import argparse
import glob
import random
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t2sql.llm import arctic  # noqa: E402

GENERIC_QS = ["How many rows are in the largest table?", "List the distinct values of the first text column.",
              "What is the average of the first numeric column?", "Which category has the highest count?",
              "Show the top 5 rows ordered by the first numeric column descending.",
              "How many distinct values does the first text column have?"]


def schema_from_sqlite(path: str, max_tables: int = 8) -> str:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL LIMIT ?", (max_tables,))
    out = "\n\n".join(r[0] + ";" for r in rows)
    con.close()
    return out


def build_calibration(dbs: list[str], n: int) -> list[str]:
    schemas = [schema_from_sqlite(p) for p in dbs] or ["CREATE TABLE t (id INTEGER, name TEXT, amount REAL, PRIMARY KEY (id));"]
    texts = []
    for i in range(n):
        msgs = arctic.build_messages(random.choice(schemas), random.choice(GENERIC_QS))
        texts.append(f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n"
                     "<|im_start|>assistant\n")
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scheme", default="W4A16", choices=["W4A16", "W8A8", "FP8_DYNAMIC"])
    ap.add_argument("--db", nargs="*", default=[], help="sqlite files or globs used to build calibration prompts")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llmcompressor import oneshot                                                         # (1) API
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier       # (2) API

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype="auto", device_map="auto")
    if a.scheme == "FP8_DYNAMIC":
        recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])
        oneshot(model=model, recipe=recipe)
    else:
        from datasets import Dataset
        dbs = [p for g in a.db for p in glob.glob(g)]
        texts = build_calibration(dbs, a.samples)
        ds = Dataset.from_dict({"text": texts}).map(
            lambda b: tok(b["text"], padding=False, truncation=True, max_length=a.max_seq_len, add_special_tokens=False),
            remove_columns=["text"])
        recipe = GPTQModifier(targets="Linear", scheme=a.scheme, ignore=["lm_head"])
        oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=a.max_seq_len,   # (3) API
                num_calibration_samples=len(texts))
    model.save_pretrained(a.out, save_compressed=True)
    tok.save_pretrained(a.out)
    print(f"saved {a.scheme} model to {a.out}")


if __name__ == "__main__":
    main()
