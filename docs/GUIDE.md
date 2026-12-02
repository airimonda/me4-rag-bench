# Guide: running the benchmark on your Pi

Take it one step at a time. Nothing here can break your system. If a step fails, the message tells you the fix, and [TROUBLESHOOTING.md](TROUBLESHOOTING.md) has more.

## What you need

- A Raspberry Pi 4 (4 GB) or Pi 5, 64-bit Raspberry Pi OS, on the network.
- About 2.5 GB of free disk.
- An OpenRouter key from the teaching team.
- A good power supply and a fan or heatsink. The run keeps the Pi busy for over an hour, and the report shows if it got too hot.
- Your RAG system, or the reference one (`crb baseline`).

## 1. Install

```bash
git clone https://github.com/airimonda/me4-rag-bench.git
cd me4-rag-bench
bash scripts/install_pi.sh
source .venv/bin/activate
```

The script is safe to run again. It checks Python (3.10 or newer), disk space, and creates `.venv`. Run `source .venv/bin/activate` in every new terminal.

## 2. Download the data

```bash
crb fetch
```

About 1.2 GB. It checks every file after downloading. Data goes to `~/crb-data`. To use another folder, run `export CRB_DATA=/path/to/folder` first. If it stops, run the same command again. It continues.

## 3. Start your adapter

Your system must answer four HTTP calls on `http://127.0.0.1:8000`. See [ADAPTER.md](ADAPTER.md). Start it in a second terminal (or a `tmux` window) and leave it running.

No adapter yet? Two choices:

```bash
crb baseline                          # the reference system
python3 examples/adapter_template.py  # a skeleton that returns placeholder answers
```

Your LLM client should use `http://127.0.0.1:8790/v1` as its base URL. That is the token proxy. It lets `crb` count your tokens and cost. Without it the report says "cost not measured". Nothing else changes.

## 4. Set your key

```bash
export OPENROUTER_API_KEY=your-key-here
```

If you were given a separate judge key, also set `CRB_JUDGE_KEY`. `crb` never writes keys to its output files.

To make the key available to runs started from your laptop over SSH (where shell profiles are often skipped), also store it in `~/.config/crb/env` on the Pi:

```bash
mkdir -p ~/.config/crb
echo 'OPENROUTER_API_KEY=your-key-here' > ~/.config/crb/env
chmod 600 ~/.config/crb/env
```

## 5. Check

```bash
crb check
```

It looks at the data, your adapter, the endpoints, disk, `vcgencmd`, the judge key and the proxy port. Each problem is one line with the fix. It does not spend money on the judges.

## 6. Try a small run

```bash
crb run --smoke
```

Retrieval plus a few questions per test, a cheap judge. It takes a few minutes. The report says "not comparable", which is right. Use it to find bugs before the long run.

## 7. The official run

```bash
crb
```

`crb` asks for your student number, your adapter URL, and the mode. Choose official. Or skip the questions:

```bash
crb run --official --student 12
```

What happens, in order:

1. Pre-flight check.
2. Ingest: your adapter reads each ViDoRe pack. Timed.
3. Test 1, retrieval: all English ViDoRe questions.
4. Test 2, gold pages.
5. Test 3, end to end.
6. Test 4, CRAG.
7. Judging, scoring, report.

Questions go one at a time, so one answer never slows another. The first 3 questions after each ingest are scored but left out of the speed numbers (a system is slow when it is cold).

Time and cost of one measured official run (Pi 4, BM25 + minimax-m3.1-flash; yours depends on your system):

| | Measured |
|---|---|
| Wall time | 4 h 12 min (time ≈ answers × your mean answer time + ingest) |
| System tokens | 9.60 M in, 0.61 M out |
| System cost | USD 1.12 |
| Judges | USD 1.45, paid by the class key (same for every system) |

`crb run --full` judges 533 + 533 ViDoRe and 1,335 CRAG answers: ≈ USD 4.0 for the judges and about 3× the official run's system tokens. Use it only if you want smaller error bars. To estimate your own spend, run `--smoke` and multiply the report's per-answer tokens by the mode's answer counts (see README, "Runtime and token spend").

You can press Ctrl-C at any time. Everything done so far is kept.

## 8. Resume a stopped run

```bash
crb run --resume runs/12/20261127-101500
```

Use the run folder that was printed. Questions already answered are skipped.

## 9. Read the report

The easiest way is to start the run from your laptop. With `crb` installed on the laptop (see the README, step 2):

```bash
crb remote pi@raspberrypi.local --official --student 12
```

This starts the run on the Pi, shows its progress, and when it finishes copies the run to `~/crb-runs/` on the laptop and opens `report.html` in your browser. If you close the laptop, the run continues on the Pi; collect it later with:

```bash
crb pull pi@raspberrypi.local --wait
```

If you ran on the Pi directly, `crb pull pi@raspberrypi.local` on the laptop copies the newest run and opens it.

Another option is `crb serve` on the Pi, which prints a link like `http://192.168.1.42:8302`. Some laptops cannot open addresses on the local network (for example because of macOS's Local Network permission); `crb pull` works in that case.

In the report:

- For each test you see your number, your rank among the published systems comparable to your Pi, how many of them fall inside your 95% CI, and your rank in the full published table.
- The bar next to a score is the 95% error bar (we ran a sample, not every question).
- Speed shows p50 and p90. p90 is the time 9 in 10 answers beat.
- The diagnosis tells you if misses came from retrieval, generation, or the two together.
- Pi health shows peak temperature, seconds throttled and under-voltage.
- The worst 10 answers are listed so you know what to fix.

## 10. Redo scoring or the report without re-running

```bash
crb score runs/12/20261127-101500      # judge again (cached judgments are free)
crb report runs/12/20261127-101500     # rebuild the report only
```

## 11. Tune on your own data, not on the benchmark

Do not tune your system on the class sample: its score then stops meaning anything. Build your own
packs in the same format (for example other ViDoRe V3 domains, or the CRAG validation split) in a
separate data folder, write `samples/<name>.json` there in the class-v1 format
(`{"seed": ..., "packs": {"<pack>": {"retrieval": [...], "answer": [...]}}}`), and run:

```
CRB_DATA=~/my-tune-data crb run --sample <name>
```

Packs whose name contains `crag` are scored on the CRAG axis, the others on the ViDoRe axes. Runs
on a custom sample are marked "not comparable" and show no published ranks.

## 12. Measure which published retrievers fit your Pi (optional)

The report compares you with published systems. Whether a published retriever is "comparable" to your
Pi is decided on your Pi, not from a table. By default it is: the model's weight files fit in the
memory your Pi has free. If you also run the probe, the rule uses measured numbers instead: the
model's peak memory (VmHWM) must fit in free memory, and encoding the whole pack must take at most
one hour at the speed measured on your Pi.

```bash
pip install 'crb[probe]'      # torch, transformers, sentence-transformers, pylate, colpali-engine
crb probe                     # all retrievers; --only NAME (repeatable), --pages N, --pack P, --timeout-min M
```

What it does: it reads your Pi's memory from `/proc/meminfo`. A model whose weights are larger than
the free memory is marked `too_big` and is not downloaded. Every other model is downloaded from
Hugging Face and run in its own process on the CPU: it loads, encodes 16 real pages of
`vidore_v3_hr` (text models read `<page>.md`, capped at 512 tokens; image models read `<page>.png`),
and reports load time, memory after loading, peak memory and pages per minute. It stops timing after 10 minutes per model (`--budget-min`), because a model that needs minutes per page is far too slow anyway. A model that would use more than 90% of the free memory is stopped, so your Pi does not freeze. On a CPU without hardware bfloat16 (a Pi 4), bf16 models run as float32; PyTorch's bf16 emulation is more than 10 times slower there. A model that runs out
of memory is recorded as an error; that is a valid result.

Notes:

- On a Pi, `pip` may pick a GPU build of torch (very large). Install the CPU build first:
  `pip install torch --index-url https://download.pytorch.org/whl/cpu`. If `pylate` cannot be installed
  because its `fast-plaid` dependency has no wheel for your Pi, run `pip install --no-deps pylate`;
  the probe only encodes documents and does not need `fast-plaid`.
- On a 4 GB Pi this downloads about 7 GB (it goes to the Hugging Face cache, `~/.cache/huggingface`)
  and takes one to two hours on a Pi 4 (the image models are the slowest: about a minute per page). Run it under `nohup` or `tmux`, with nothing else running.
- Results are stored per machine in `$CRB_DATA/probe.json` (default `~/crb-data/probe.json`). The file
  is rewritten after every model, so a stopped probe keeps what it measured. Re-run one model with `--only`.
- Large models that use custom code (Jina, ColEmbed) are reported as `unsupported` if they would fit.
  They never fit a 4 GB Pi.

## Good habits

- Do not tune your system on the sample questions. Run once, read the report, then improve and run again.
- Run it when the Pi is not doing anything else.
- Keep the Pi cool. If the report shows throttling, speed numbers are lower than your system really is.
