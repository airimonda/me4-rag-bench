# Method

Every number in the report, where it comes from, and where this benchmark differs from the papers.

## The idea

Your system is split into layers so a bad score can be traced to its cause.

1. Retrieval: question to ranked pages. No LLM.
2. Gold pages: the right pages are handed over, retrieval is off. Errors left are the generator's.
3. End to end: the whole system, as on demo day.
4. Truthfulness (CRAG): does it avoid inventing answers?

Speed, cost and Pi health are measured next to these, on every run. They are never merged into the quality scores.

You are compared with published systems only, and only with those comparable to your machine (see Resources). The report inserts your number into the comparable rows of each published table and shows your rank (1 = best), which rows fall inside your 95% CI, and your rank in the full table.

## Data

| Pack | Source | Used |
|---|---|---|
| `vidore_v3_hr` | ViDoRe V3, Human Resources | 1,110 pages, 318 English questions |
| `vidore_v3_computer_science` | ViDoRe V3, Computer Science | 1,360 pages, 215 English questions |
| `crag_task1` | CRAG Task 1 and 2 dev v4 | public test (`split == 1`), 1,335 questions, 5 web pages each |

Only English questions are used. Pages are counted per page (ViDoRe) or per web page (CRAG).

## Sampling

- Seed 7 for every sample. Sample name: `class-v1`. Every student gets the same questions.
- Retrieval uses every English ViDoRe question. It needs no LLM, so there is nothing to save.
- Gold pages and end to end: 100 questions per ViDoRe pack. CRAG: 400 questions.
- Stratified by question type, proportional allocation, largest-remainder rounding, so the sample keeps the mix of types of the full set.
- Drawn once. Never redraw it and never tune on it.
- `--full` runs every question. `--smoke` runs 10 questions per test with a cheap judge, and the report says "not comparable".

## Retrieval (test 1)

For each question, `/retrieve` returns up to 10 page ids. They are compared with the graded relevance labels (`qrels`) from the dataset.

- nDCG@10: gain `rel` at rank `i` is discounted by `log2(i + 1)`. DCG@10 = sum of `rel_i / log2(i + 1)`. nDCG@10 = DCG@10 divided by the DCG of the ideal ranking. Averaged over questions, times 100.
- Recall@10: share of the question's gold pages that are in your top 10. Averaged, times 100.

Both are exact, with no error bar, since every question is used.

## Judges

### ViDoRe (tests 2 and 3)

- Judge: `openai/gpt-5.2`, reasoning effort medium, temperature 0.
- Prompt: an expert judge compares your answer with the gold answer and returns `Correct`, `Partially Correct` or `Incorrect` with a short explanation. It follows the ViDoRe V3 judge prompt (paper figure 24).
- Accuracy = share judged `Correct`. "Partially correct" counts as not correct.
- Accuracy is also split by content type (text, table, chart, ...).

### CRAG (test 4)

CRAG auto-evaluation, in two steps.

1. Rules first. Normalised exact match with the gold answer or an alternative counts as accurate. An empty reply, or one that contains "i don't know", is missing. "invalid question" counts as accurate only for false-premise questions.
2. Otherwise two LLM judges decide accurate or incorrect: `openai/gpt-3.5-turbo-0613` and `meta-llama/llama-3.1-70b-instruct`. The question score is the mean of the two judgments (+1 accurate, -1 incorrect).

Scores per question: +1 accurate, 0 missing, -1 hallucinated.

- Truthfulness = mean score x 100 = accuracy - hallucination.
- Accuracy, hallucination rate and missing rate are shown too. A made-up answer is worse than "I don't know".

Judge results are cached by judge model, prompt hash, question and answer. `crb score` can run again for free.

## Diagnosis

For each question in the ViDoRe answer sample:

| Result | Rule |
|---|---|
| correct | test 3 judged Correct |
| retrieval miss | no gold page in your top 10 (test 1) |
| generation miss | not correct in test 2 (gold pages given) |
| integration miss | none of the above: retrieval and generation each work, the combination fails |

The rules are applied in this order. They are a guide to where to look first, not a proof.

## Confidence intervals

Accuracy is measured on a sample, so it has an error bar.

- 95% percentile bootstrap, 2,000 resamples, seed 7.
- Finite-population correction: when the sample (`n`) comes from a pack of `N` questions, the half-width is multiplied by `sqrt((N - n) / (N - 1))`. When `n == N` the bar is 0 (exact).
- Read the bar before the rank. If the published number is inside your bar, you are close to it. A close result needs `--full` to settle.

## Ranks

For each test, your number is placed among the comparable published rows (`crb/literature.py`, filtered by `metrics.resources.comparable`). Rank 1 is best, at the one-decimal precision of the paper tables. A published value inside [you − CI, you + CI] is a tie (not separable at 95%); values outside are clearly higher or lower. The rank in the full, unfiltered table is reported next to it. There is no median reference and no pass/fail verdict.

## Speed

All times are taken with `time.perf_counter()` by `crb` on the Pi, not reported by your system.

| Metric | Starts | Stops |
|---|---|---|
| First token | `/answer` sent | first byte of answer text |
| Total | `/answer` sent | last byte |
| Retrieve | `/retrieve` sent | page list received |
| Ingest | `/ingest` sent | reply received (seconds, pages per minute) |
| Cold start | first question after ingest | its last byte |

- One question at a time.
- The first 3 questions after each ingest are marked `warmup` and left out of p50 and p90. Cold start is reported separately.
- p50 is the middle value, p90 is the time 9 in 10 answers beat, max is the slowest. Never the mean, since it hides the slow tail.
- A non-streaming server has first token = total.
- Gold-page answers are not timed for speed, since they skip your search.
- Rating bands for time to first token (p90): up to 1 s instant, up to 3 s good, up to 10 s acceptable, above that too slow for a live demo. These come from classic usability limits. Neither paper publishes latency.

## Cost

The token proxy sits between your system and OpenRouter. For each call it records the model, prompt and completion tokens, and the cost (OpenRouter's `usage.cost`). Cost per answer is the total for your system divided by the answers. Judge cost is shown apart. If you do not use the proxy, cost is "not measured".

## Pi health

Sampled every second for the whole run (`health.csv`). Sources:

| Column | Source |
|---|---|
| `temp_c`, `arm_mhz`, `core_v` | `vcgencmd measure_temp`, `measure_clock arm`, `measure_volts core` (or the kernel's thermal and cpufreq files) |
| `throttled_hex` and four flags | `vcgencmd get_throttled`, bits 0-3 |
| `cpu_pct`, `cpu_max_core_pct` | `/proc/stat` differences between samples (all cores, and the busiest core) |
| `load1`, `mem_avail_mb`, `swap_used_mb` | `/proc/loadavg`, `/proc/meminfo` |
| `adapter_rss_mb` | memory of the process that listens on your adapter port |
| `disk_free_mb` | free space where the data lives |
| `net_rtt_ms` | TCP connect time to `openrouter.ai:443`, every 10 s |
| `phase` | what the run was doing |

The four flags: under-voltage now, frequency capped now, throttled now, soft temperature limit now. "Seconds throttled" counts seconds where any of the last three was set. "Under-voltage" is true if it was seen at any second. Missing sources leave empty cells, and the report says "not available" (normal on a laptop). The sampler uses well under 1% of one core.

## Resources and comparability

The run reads the board model and MemTotal from the Pi and picks one fixed **board profile** (`crb/hardware.py`). The rule uses only that profile's constants, so every student with the same board and RAM is compared with the same published rows.

| Profile | Memory available to the system |
|---|---|
| Raspberry Pi 4, 4 GB | 3,307 MB |
| Raspberry Pi 4, 8 GB | 7,403 MB |
| Raspberry Pi 5, 4 GB | 3,307 MB |
| Raspberry Pi 5, 8 GB | 7,403 MB |
| Raspberry Pi 5, 16 GB | 15,595 MB |

- **Memory per profile** = nominal RAM − 301 MB (firmware/GPU reservation) − 488 MB (Raspberry Pi OS at idle), both measured on a Pi 4, 4 GB. The RAM tier is the one nearest to the run's MemTotal.
- **Model side** (`crb/models.py`): exact parameter counts and checkpoint weight bytes of the 21 published retrievers, from the Hugging Face checkpoints (safetensors metadata and file sizes; LoRA models = base + adapter).
- **Per-model constants** (`crb/hardware.py`): peak RSS (VmHWM) and pages per minute of the seven retrievers that load on a 4 GB Pi, measured once on a Raspberry Pi 4, 4 GB (2026-12-02; 16 pages of vidore_v3_hr, float32 except Qwen3-0.6B in bf16). Peak memory depends on the model, not the board. Pi 5 profiles reuse the Pi 4 throughput, which is conservative: a Pi 5 can be denied a model it might ingest in time, never credited with one it cannot.
- **Rule (memory only):** a published retriever is comparable ⇔ it fits the profile's memory: measured peak RSS for the seven measured models, checkpoint weights for the larger unmeasured ones (their real peak is a little higher).
- **Ingest is a cost, not a condition:** the report shows, next to each model that fits, how long indexing the largest pack would take on that board (pack pages ÷ pages/min; for unmeasured models a lower bound from the largest smaller measured model of the same input type). On a Pi 4, 4 GB: Mxbai Edge 32M ≈ 23 min, GTE-ModernColBERT ≈ 3 h, BGE-M3 ≈ 15 h, image models ≈ 3 days.
- **Comparable retrievers per profile:** 8 on 4 GB, 10 on 8 GB, 19 on a Pi 5 with 16 GB. End-to-end rows (ColEmbed-3B-v2 / Jina-v4) become comparable only on 16 GB.
- **Charts:** rows that cannot run on the board stay on the chart, faded, with the reason ("too big: needs 8.8 GB+ RAM, 3.3 GB free here"); they are not ranked against.
- **Comparable rows:** L1 = retrievers that fit. L3 = pipelines whose retriever(s) fit (Table 3 rows use ColEmbed-3B-v2 and/or Jina-v4). L2 and L4 depend on the LLM only; when your answers go through a hosted LLM (seen by the token proxy) every published row is admissible, since those LLMs were hosted too.
- **Latency split:** for each timed answer, LLM wait = union of the time spans of its proxy calls (matched on axis and question id; concurrent calls counted once); local = total − LLM wait. Calls that bypass the proxy count as local.

## Deviations from the papers

Be careful when you compare. The numbers are close to the papers' numbers, not identical.

- **CRAG judge prompt.** The CRAG paper did not release its judge prompt. We use the rule step plus two LLM judges with a prompt written for this benchmark, in the spirit of the paper.
- **Judge versions.** The exact 2024 versions of the CRAG judges are not available. `gpt-3.5-turbo-0613` and `llama-3.1-70b-instruct` are used as the closest available. Expect small differences.
- **ViDoRe retriever names.** Some retriever names in the published table of the ViDoRe paper (Table 3) were inferred from the text, since the table does not always name the retriever. A name may be wrong. The numbers are copied as printed.
- **English only.** ViDoRe has translated queries too. Only English queries are used, so the numbers match the English rows. Paper Table 3 does not say which languages it used.
- **Sample, not full set.** Tests 2, 3 and 4 use a fixed sample. The error bar shows what this costs.
- **CRAG pages.** Scripts, styles and comments are removed from the HTML to keep the pack near 200 MB. CRAG Task 1 only: no knowledge-graph APIs, so the Task 2 and 3 scores in the paper are not comparable.
- **Public test only.** The KDD Cup 2024 winner (hidden test set) and human-graded industry systems are not comparable.
- **Newer retrievers.** Retrievers newer than the paper may beat the tables. We use the paper so the protocol matches.
- **Dataset quirks.** ViDoRe questions are partly LLM-generated, then human-checked. CRAG is web QA from 2024.

## Sources

- Loison et al., "ViDoRe V3", 2026, arXiv 2601.08620.
- Yang et al., "CRAG - Comprehensive RAG Benchmark", 2024, arXiv 2406.04744.
- Class explainer: `docs/design/explainer.html`.
