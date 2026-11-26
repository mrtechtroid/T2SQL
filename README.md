# t2sql — autonomous online text-to-SQL (Arctic-Text2SQL-R1 + small orchestrator)

Implements the design document end to end: **Arctic-Text2SQL-R1** is the only model that writes non-trivial SQL
(always in its native prompt layout); a **small tool-calling model** (default Qwen3.5-4B) plans, probes the live
database, interprets results and judges; everything else is deterministic. It is **fully autonomous**: it never
asks the user a clarifying question — ambiguities are resolved by data evidence, execution-result voting and an
orchestrator judge, and the choice is reported as an assumption with a confidence level.

```
question ─► 1 ORIENT   compress catalog → candidate tables (recall-first), entities, ambiguities
         ─► 2 LEARN     deterministic probes (describe/sample/search/value/join checks) → orchestrator
                        tool loop only while something is ungrounded   [≤30 s, ≤12 tool calls, ≤10 rows]
                        ask_sql sub-questions → Arctic (through the inner loop)
         ─► 3 GENERATE  Arctic prompt: question slot + linked schema w/ sample values + evidence hints
         ─► 4 INNER LOOP (wraps every Arctic SQL): parse → single-SELECT safety → schema check/
                        canonicalise → transpile → EXPLAIN → LIMITed run → repair only on failure (≤3)
                        unknown identifier ⇒ widened column search / linked-schema widening
         ─► 5 SELECT    cluster by execution result, majority; sanity flags (empty / all-NULL / implausible);
                        disagreement or flag ⇒ probe differing columns / check filter values ⇒ regenerate;
                        remaining tie ⇒ orchestrator judge ⇒ deterministic fallback
         ─► 6 RETURN    SQL (+ transpiled SQL), ≤10-row preview, assumptions, flags, confidence
```
Build order is preserved as feature presets: `v0` generate+inner loop · `v1` +orient · `v2` +probes/sub-questions ·
`v3` +sampling/voting/disagreement probes.

## Quick start
```bash
pip install -e ".[dev]"            # core + pytest + fastapi;  extras: postgres, mysql, api, quantize
pytest                             # 41 tests, no GPU/model needed (scripted models + SQLite fixture)

# 1) serve the models (vLLM, OpenAI-compatible)            --- GPU box ---
pip install vllm
./scripts/serve_all.sh                       # both on one GPU (0.55 / 0.25 memory split), logs in ./logs
#   or separately:  ./scripts/serve_arctic.sh   |   ./scripts/serve_orchestrator.sh
#   24 GB card:     ARCTIC_QUANT=fp8 ORCH_QUANT=fp8 ./scripts/serve_all.sh
python scripts/check_endpoints.py            # verifies Arctic format, orchestrator tool-calling and JSON mode

# 2) ask
t2sql ask --db my.sqlite "How many customers are in Charleston?"
t2sql ask -c configs/default.yaml --engine postgres --db "postgresql://t2sql_ro:***@host/mydb" "…" --json
t2sql serve -c configs/default.yaml --port 8080     # POST /ask {"question": "...", "evidence": ""}
```
Python: `Pipeline(load_config("configs/default.yaml")).run("question").to_dict()`.

## Databases: SQLite native, Postgres/MySQL via adapters
Arctic was trained on SQLite, so the prompt always says `Database Engine: SQLite`, the schema is shown as
SQLite-flavoured `CREATE TABLE` (types mapped from the live engine), and Arctic's SQL is **transpiled with
sqlglot** to the live dialect before the dry run and execution (`NULLS FIRST`, `LIMIT/OFFSET`, `IFNULL→COALESCE`,
quoting, …). Identifiers are canonicalised to the catalog's exact spelling (matters on Postgres) and a stray
`"double-quoted"` SQLite string becomes a literal. If the canonicalised text is rejected by the engine, the
original text is tried before the query is declared failed.
Read-only is enforced three ways: engine session (`PRAGMA query_only` / `default_transaction_read_only` / `READ ONLY`),
statement timeout, and the AST safety check (one SELECT; no DDL/DML/`INTO`/locks; blocked functions like `pg_sleep`).
Role scripts: `scripts/setup_readonly_role_{postgres,mysql}.sql`. Limitation: one schema per connection.

## Models, serving, quantization
| role | default | notes |
|---|---|---|
| SQL writer | `Snowflake/Arctic-Text2SQL-R1-7B` (also 14B/32B: `MODEL=…`) | no reasoning parser; pipeline parses `<think>…</think><answer>```sql…```</answer>` |
| orchestrator | `Qwen/Qwen3.5-4B` (≈4.5B incl. vision tower) | `--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3`; thinking disabled per request |

Text-only fallback with well-established tool support: `MODEL=Qwen/Qwen3-4B-Instruct-2507 TOOL_PARSER=hermes REASONING_PARSER= ./scripts/serve_orchestrator.sh`.
`QUANT=fp8|bitsandbytes` quantises online; `scripts/quantize.py` makes calibrated W4A16 / FP8 checkpoints
(serve with `QUANT=prequantized`). The orchestrator falls back to a JSON tool protocol if the server rejects native
tools, and to fully deterministic probing if it is unreachable or emits garbage (`--no-orchestrator` forces this).

## Budgets (configs/default.yaml)
Learn ≤ **30 s** and ≤ 12 tool calls · every probe/dry run/preview ≤ **10 rows** · statement timeout 10 s ·
repair ≤ 3 rounds · `n_candidates` 1 (raise for voting). **One deliberate addition:** when `n_candidates > 1`,
candidates are compared on up to `fingerprint_row_limit` (1000) rows, hashed in the database client and never shown
to a model — comparing 10-row truncations would make voting unreliable. Set it to 10 to disable.

## Evaluation on SOTA benchmarks
Same suite Arctic reports on: **BIRD dev, Spider dev/test, Spider2.0-SQLite, Spider-DK, Spider-Syn, Spider-Realistic,
EHRSQL, ScienceBenchmark**.
```bash
./scripts/download_benchmarks.sh data          # OmniSQL unified bundle (22 GB); prints benchmarks.yaml entries
t2sql eval   --bench bird_dev --limit 200 --workers 8 -c configs/default.yaml --out runs
t2sql ablate --bench bird_dev --limit 200 --mode minus     # full vs −exploration / −sampling+voting / −repair
t2sql ablate --bench bird_dev --limit 200 --mode ladder    # v0 → v1 → v2 → v3
```
Reports (`runs/<bench>/report.{json,md}`, `predictions.jsonl`): execution accuracy; **linker table/column recall
reported separately** from end-to-end EX; failure breakdown (`syntax`, `unknown_identifier`, `wrong_table`,
`wrong_join`, `wrong_value`, `semantic`, `no_output`, `timeout`); accuracy by confidence level (calibration) and by
difficulty; latency, Arctic/orchestrator/tool calls per question. Add components only where this log shows an error type dominates.

**Metric caveat:** EX uses set equality of result tuples (BIRD/OmniSQL convention; ordered compare for Spider when
gold has `ORDER BY`). OmniSQL/Arctic report *test-suite* accuracy for Spider-dev/Syn/Realistic; TS needs the
official distilled-database suites and is **not implemented**, so those three numbers are EX and not directly
comparable to published TS. Per-run `pipeline_failures` in each prediction row is the inner-loop failure log.

## What is and isn't verified (read this)
Verified here: all 41 tests (unit + full-pipeline with scripted models over SQLite: repair, safety rejection,
widening, value grounding, empty-result diagnosis, voting, judge, tool loop incl. JSON-protocol fallback, time/tool
budgets, outage fallbacks, eval harness, CLI, API) and one real-HTTP round trip CLI→client→OpenAI-compatible server.
**Not verified (no GPU/DB servers/benchmark data in my sandbox):** real Arctic/Qwen behaviour and benchmark scores
(none are claimed); the Postgres and MySQL adapters against live servers (catalog queries are standard
`information_schema`/`pg_constraint`, but untested; transpile path is tested through a SQLite stand-in);
vLLM flags for your exact vLLM version; `quantize.py` (llm-compressor API, three lines marked). The Arctic prompt
template was verified against Arctic-format calibration data and OmniSQL's published layout, not ArcticTraining's
source — if your checkpoint differs, edit only `src/t2sql/llm/arctic.py`. Default sampling temperature (0.8) for
voting is my choice, not taken from the paper. `configs/benchmarks.yaml` sub-paths are assumptions: run
`scripts/inspect_bundle.py <extracted dir>` to generate correct entries.

## Autonomy rules (no clarifying questions)
Ungrounded value → probed across the whole DB, linked schema widened if found elsewhere. Ambiguity → orchestrator
resolves it in `finish` (one line each) or it stays open; candidates then compete by execution agreement, flagged
results lose, ties go to the judge, then to candidate order. Everything chosen on the user's behalf is listed in
`assumptions`; `confidence` is `low` whenever a result is flagged, candidates disagree, or no candidate validated.

## Layout
`llm/arctic.py` native prompt+parser (swap point) · `llm/orchestrator.py` prompts, tool loop, judge ·
`tools/` probes+registry · `stages/` orient, learn, generate, inner_loop, select · `sql/` safety, transpile,
schema check · `db/` adapters · `eval/` datasets, metrics, runner, ablations · `pipeline.py` · `cli.py` · `api.py`.

## References
Classic: Spider — Yu et al., EMNLP 2018 · Test-suite accuracy — Zhong, Yu & Klein, EMNLP 2020 · BIRD — Li et al.,
NeurIPS 2023 (Datasets & Benchmarks) · DIN-SQL — Pourreza & Rafiei, NeurIPS 2023 · EHRSQL — Lee et al., NeurIPS 2022 (D&B).
Recent: **Arctic-Text2SQL-R1** — Yao et al., arXiv:2505.20315 (v2, Jan 2026) · **OmniSQL** — Li et al., arXiv:2503.02240 ·
**Spider 2.0** — Lei et al., arXiv:2411.07763 (ICLR 2025) · CHESS — Talaei et al., arXiv:2405.16755 · Reasoning-SQL
(Pourreza et al. 2025) and SQL-R1 (Ma et al. 2025), the RL baselines in Arctic's comparison. (Check the venue of the 2025 items
before citing; I confirmed arXiv IDs for Arctic, OmniSQL and Spider 2.0 only.)
