"""`crb probe`: measure, on THIS machine, what each published retriever costs (peak memory, throughput).

Writes $CRB_DATA/probe.json (schema: crb.models docstring). The report uses it to decide which
published retrievers are comparable to the student's Pi; nothing here is a constant or a guess.

Every model runs in its own subprocess (`python -m crb.probe --one NAME --stage run`) so that
VmHWM (the kernel's peak resident set) belongs to that model alone, and so that an out-of-memory
kill of the child is a measured result, not a crash of the probe. The parent needs only the standard
library; the ML libraries (pip install 'crb[probe]') are imported in the child only.

What is timed: encoding up to PAGES real pages of the pack (text mode: <page_id>.md, image mode:
<page_id>.png), one page per call, after one untimed warm-up page. If DEFAULT_BUDGET_MIN minutes pass
first, timing stops there (at least MIN_TIMED_PAGES pages): a model that needs minutes per page is
already far too slow, and pages_per_min is still pages done / seconds. Text is capped at TEXT_TOKENS
tokens per page (a typical chunk size); images use each library's default preprocessing. A bf16
checkpoint runs as float32 on a CPU without hardware bf16 (see compute_dtype); a model whose private
memory goes over 90% of what was free at the start is stopped (memory_guard) so the machine stays alive.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import models

DEFAULT_PACK = "vidore_v3_hr"
DEFAULT_PAGES = 16
DEFAULT_TIMEOUT_MIN = 60.0
DOWNLOAD_TIMEOUT_MIN = 90.0
DEFAULT_BUDGET_MIN = 10.0   # stop timing after this long even if fewer than PAGES pages are done (min MIN_TIMED_PAGES)
MIN_TIMED_PAGES = 2
TEXT_TOKENS = 512
RESULT_PREFIX = "CRB_PROBE_RESULT "

_MB = 1024 * 1024


# --- pure helpers (unit-tested; no ML libraries) -------------------------------------------

def parse_meminfo(text: str) -> dict[str, int]:
    """/proc/meminfo -> {key: bytes} (values are in kB there)."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            out[key.strip()] = int(parts[0]) * (1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1)
    return out


def parse_status_kb(text: str, field: str) -> int | None:
    """One 'VmHWM:  123 kB' style field of /proc/<pid>/status -> bytes, or None."""
    for line in text.splitlines():
        if line.startswith(field + ":"):
            parts = line.split(":", 1)[1].split()
            if parts and parts[0].isdigit():
                return int(parts[0]) * 1024
    return None


def select_pages(page_ids: list[str], n: int) -> list[str]:
    """n page ids, deterministic: sorted, every k-th (k = len // n), starting at 0."""
    ids = sorted(set(page_ids))
    if n <= 0 or not ids:
        return []
    if len(ids) <= n:
        return ids
    k = len(ids) // n
    return ids[::k][:n]


def too_big(weight_bytes: int, mem_available_bytes: int) -> bool:
    return weight_bytes > mem_available_bytes


def cpu_has_native_bf16(cpuinfo: str) -> bool:
    """True if /proc/cpuinfo lists hardware bfloat16 (Arm 'bf16', x86 'avx512_bf16' / 'amx_bf16')."""
    for line in cpuinfo.splitlines():
        key, _, rest = line.partition(":")
        if key.strip().lower() in ("features", "flags"):
            toks = set(rest.split())
            if toks & {"bf16", "avx512_bf16", "amx_bf16"}:
                return True
    return False


def compute_dtype(checkpoint_dtype: str, native_bf16: bool) -> str:
    """'bf16' checkpoints run as bf16 only where the CPU has bf16; elsewhere PyTorch emulates it so slowly
    (more than 10x slower on a Pi 4) that a real system would cast to float32. We measure what it would do."""
    return "bf16" if checkpoint_dtype == "BF16" and native_bf16 else "fp32"


def _mb(n: float | None) -> float | None:
    return None if n is None else round(n / _MB, 1)


def blank_entry(name: str) -> dict:
    m = models.RETRIEVERS[name]
    return {"hf_id": m.get("hf_id"), "mode": m["mode"], "status": "error", "weight_bytes": int(m["weight_bytes"]),
            "load_s": None, "rss_after_load_mb": None, "vmhwm_mb": None, "pages_per_min": None, "error": None}


def decide(name: str, mem_available_bytes: int) -> str | None:
    """Status that needs no run: 'no_model', 'too_big', or None (go measure it)."""
    m = models.RETRIEVERS[name]
    if m["mode"] == "none":
        return "no_model"
    if too_big(int(m["weight_bytes"]), mem_available_bytes):
        return "too_big"
    return None


def host_facts() -> dict:
    def read(p: str) -> str:
        try:
            return Path(p).read_bytes().decode("utf-8", "replace").replace("\x00", "").strip()
        except OSError:
            return ""
    mi = parse_meminfo(read("/proc/meminfo"))
    mb = lambda k: int(mi.get(k, 0) // _MB)  # noqa: E731
    return {"model": read("/proc/device-tree/model") or platform.node() or "unknown",
            "machine": platform.machine(), "cpus": os.cpu_count() or 0,
            "mem_total_mb": mb("MemTotal"), "mem_available_mb": mb("MemAvailable"), "swap_total_mb": mb("SwapTotal")}


def probe_path() -> Path:
    from .data import packs
    return packs.data_dir() / models.PROBE_FILE


def build_doc(host: dict, pack: str, pages: int, entries: dict[str, dict]) -> dict:
    return {"crb_probe": 1, "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": host, "pages_sampled": pages, "pack": pack, "models": entries}


def load_probe(path: Path | None = None) -> dict | None:
    p = path or probe_path()
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# --- child: one model, one stage -----------------------------------------------------------

def _self_status(field: str) -> float | None:
    try:
        return parse_status_kb(Path("/proc/self/status").read_text(), field)
    except OSError:
        return None


class Unsupported(Exception):
    pass


def _page_files(pack: str, mode: str, pages: int) -> list[Path]:
    from .data import packs
    d = packs.pack_dir(pack) / "pages"
    ext = ".md" if mode == "text" else ".png"
    ids = [p.stem for p in d.glob("*" + ext)] if d.is_dir() else []
    if not ids:
        raise RuntimeError(f"no {ext} pages in {d}; run `crb fetch --pack {pack}` first")
    return [d / (i + ext) for i in select_pages(ids, pages)]


def _download(hf_id: str, base_id: str | None) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise Unsupported(f"huggingface_hub is missing ({exc}); pip install 'crb[probe]'") from exc
    for rid in (hf_id, base_id):
        if rid:
            snapshot_download(rid)


def _need(modname: str):
    import importlib
    try:
        return importlib.import_module(modname)
    except ImportError as exc:
        raise Unsupported(f"{modname} is not installed ({exc}); pip install 'crb[probe]'") from exc


def _compute_dtype(m: dict) -> str:
    try:
        native = cpu_has_native_bf16(Path("/proc/cpuinfo").read_text())
    except OSError:
        native = False
    return compute_dtype(m["dtype"], native or os.environ.get("CRB_PROBE_DTYPE") == "checkpoint")


def _build_encoder(name: str):
    """-> (load_seconds, encode(path) callable). Imports and loads on CPU at the checkpoint dtype."""
    m = models.RETRIEVERS[name]
    loader, hf_id = m["loader"], m["hf_id"]
    t0 = time.perf_counter()
    if loader == "pylate":
        pm = _need("pylate.models")
        model = pm.ColBERT(hf_id, device="cpu", document_length=TEXT_TOKENS)
        enc = lambda p: model.encode([p.read_text(encoding="utf-8", errors="replace")],  # noqa: E731
                                     batch_size=1, is_query=False, show_progress_bar=False)
    elif loader == "sentence-transformers":
        st = _need("sentence_transformers")
        torch = _need("torch")
        dt = torch.bfloat16 if _compute_dtype(m) == "bf16" else torch.float32
        model = st.SentenceTransformer(hf_id, device="cpu", model_kwargs={"torch_dtype": dt})
        model.max_seq_length = TEXT_TOKENS
        enc = lambda p: model.encode([p.read_text(encoding="utf-8", errors="replace")],  # noqa: E731
                                     batch_size=1, show_progress_bar=False)
        _ = torch
    elif loader.startswith("colpali:"):
        cls_name = loader.split(":", 1)[1]
        ce = _need("colpali_engine.models")
        torch = _need("torch")
        Image = _need("PIL.Image")
        cls = getattr(ce, cls_name, None)
        proc_cls = getattr(ce, cls_name + "Processor", None)
        if cls is None or proc_cls is None:
            missing = cls_name if cls is None else cls_name + "Processor"
            raise Unsupported(f"colpali_engine.models has no {missing} in the installed version")
        dtype = torch.bfloat16 if _compute_dtype(m) == "bf16" else torch.float32
        model = cls.from_pretrained(hf_id, torch_dtype=dtype, device_map="cpu").eval()
        proc = proc_cls.from_pretrained(hf_id)

        def enc(p):
            with Image.open(p) as im:
                img = im.convert("RGB")
            batch = proc.process_images([img])
            batch = {k: v.to("cpu") for k, v in batch.items()}
            with torch.no_grad():
                return model(**batch)
    elif loader == "remote-code":
        tf = _need("transformers")
        raise Unsupported(f"remote-code loader for {hf_id} is not implemented (transformers {tf.__version__})")
    else:
        raise Unsupported(f"unknown loader {loader!r}")
    return time.perf_counter() - t0, enc


def _child(name: str, stage: str, pack: str, pages: int, budget_s: float = DEFAULT_BUDGET_MIN * 60) -> dict:
    m = models.RETRIEVERS[name]
    res = blank_entry(name)
    try:  # if the kernel must kill something, let it be this process, not the user's other services
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass
    try:
        if stage == "download":
            _download(m["hf_id"], m.get("base_id"))
            res["status"] = "ok"
            return res
        files = _page_files(pack, m["mode"], pages)
        load_s, enc = _build_encoder(name)
        res["load_s"] = round(load_s, 2)
        res["rss_after_load_mb"] = _mb(_self_status("VmRSS"))
        enc(files[0])  # untimed warm-up (lazy init, caches)
        t0, done = time.perf_counter(), 0
        for f in files:
            enc(f)
            done += 1
            if time.perf_counter() - t0 > budget_s and done >= MIN_TIMED_PAGES:
                break
        secs = time.perf_counter() - t0
        res["pages_per_min"] = round(done / secs * 60, 3)
        res["vmhwm_mb"] = _mb(_self_status("VmHWM"))
        res["status"] = "ok"
    except Unsupported as exc:
        res["status"], res["error"] = "unsupported", str(exc)
    except Exception as exc:  # noqa: BLE001
        res["status"], res["error"] = "error", f"{type(exc).__name__}: {exc}"[:500]
        res["vmhwm_mb"] = _mb(_self_status("VmHWM"))
    return res


# --- parent --------------------------------------------------------------------------------

MEM_GUARD_FRACTION = 0.9   # stop a model that uses more than this share of the memory free at the start
MEM_FLOOR_MB = 100         # ... or when the whole machine is down to this much available memory
_POLL_S = 0.5


def memory_guard(rss_swap_bytes: int, host_available_bytes: int, limit_bytes: int | None) -> str | None:
    """Why the child must be stopped now (to keep the machine alive), or None. Pure."""
    if limit_bytes and rss_swap_bytes > limit_bytes:
        return (f"stopped by the probe: it used {rss_swap_bytes // _MB} MB of private memory plus swap, more than "
                f"{int(MEM_GUARD_FRACTION * 100)}% of the {int(limit_bytes / MEM_GUARD_FRACTION) // _MB} MB free when the probe started; "
                "it does not fit this machine")
    if host_available_bytes < MEM_FLOOR_MB * _MB:
        return f"stopped by the probe: only {host_available_bytes // _MB} MB of memory left on the machine"
    return None


def _proc_mem(pid: int) -> tuple[int, int]:
    """(RssAnon + VmSwap, VmHWM) in bytes for a pid; zeros if it is gone. Only anonymous memory counts for
    the guard: memory-mapped weight files are in VmRSS but the kernel can drop them again at any time."""
    try:
        txt = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return 0, 0
    g = lambda f: parse_status_kb(txt, f) or 0  # noqa: E731
    return g("RssAnon") + g("VmSwap"), g("VmHWM")


def _host_available() -> int:
    try:
        return parse_meminfo(Path("/proc/meminfo").read_text()).get("MemAvailable", 1 << 60)
    except OSError:
        return 1 << 60


def _run_child(name: str, stage: str, pack: str, pages: int, timeout_s: float,
               mem_limit: int | None = None, budget_min: float = DEFAULT_BUDGET_MIN) -> dict:
    import tempfile
    cmd = [sys.executable, "-m", "crb.probe", "--one", name, "--stage", stage, "--pack", pack, "--pages", str(pages),
           "--budget-min", str(budget_min)]
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    res = blank_entry(name)
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen(cmd, stdout=out, stderr=err, text=True, env=env)
        t0, hwm, why = time.monotonic(), 0, None
        while proc.poll() is None:
            if time.monotonic() - t0 > timeout_s:
                why = f"timed out after {timeout_s / 60:.0f} min ({stage})"
            elif stage == "run":
                cur, h = _proc_mem(proc.pid)
                hwm = max(hwm, h)
                why = memory_guard(cur, _host_available(), mem_limit)
            if why:
                proc.kill()
                proc.wait()
                break
            time.sleep(_POLL_S)
        if why:
            res["error"] = why
            res["vmhwm_mb"] = _mb(hwm) if hwm else None
            return res
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            try:
                return json.loads(line[len(RESULT_PREFIX):])
            except ValueError:
                break
    tail = " ".join(stderr.strip().splitlines()[-3:])[-300:]
    rc = proc.returncode
    if rc < 0:
        sig = {9: "SIGKILL (out of memory?)", 11: "SIGSEGV", 6: "SIGABRT", 7: "SIGBUS"}.get(-rc, f"signal {-rc}")
        res["error"] = f"killed by {sig} during {stage}. {tail}".strip()
    else:
        res["error"] = f"exit {rc} without a result during {stage}. {tail}".strip()
    return res


def probe_one(name: str, pack: str, pages: int, timeout_min: float, mem_limit: int | None = None,
              budget_min: float = DEFAULT_BUDGET_MIN) -> dict:
    dl = _run_child(name, "download", pack, pages, DOWNLOAD_TIMEOUT_MIN * 60)
    if dl["status"] != "ok":
        dl["error"] = f"download: {dl['error']}"
        return dl
    return _run_child(name, "run", pack, pages, timeout_min * 60, mem_limit, budget_min)


def run_probe(pack: str = DEFAULT_PACK, pages: int = DEFAULT_PAGES, only: list[str] | None = None,
              timeout_min: float = DEFAULT_TIMEOUT_MIN, out: Path | None = None,
              budget_min: float = DEFAULT_BUDGET_MIN) -> dict:
    host = host_facts()
    avail = host["mem_available_mb"] * _MB
    names = list(models.RETRIEVERS)
    unknown = [n for n in (only or []) if n not in models.RETRIEVERS]
    if unknown:
        raise SystemExit(f"Unknown model(s): {', '.join(unknown)}. Known: {', '.join(names)}")
    path = out or probe_path()
    prev = load_probe(path) or {}
    entries: dict[str, dict] = {}
    if only and prev.get("pack") == pack:  # partial re-run keeps the other rows
        entries = {k: v for k, v in prev.get("models", {}).items() if k in models.RETRIEVERS}
    print(f"Host: {host['model']} | {host['machine']} | {host['cpus']} cpus | "
          f"{host['mem_available_mb']} of {host['mem_total_mb']} MB available | swap {host['swap_total_mb']} MB", flush=True)
    for name in names:
        if only and name not in only:
            continue
        e = blank_entry(name)
        st = decide(name, avail)
        if st:
            e["status"] = st
        else:
            print(f"  [{name}] downloading and measuring ...", flush=True)
            t0 = time.time()
            e = probe_one(name, pack, pages, timeout_min, int(avail * MEM_GUARD_FRACTION), budget_min)
            print(f"  [{name}] {e['status']} in {time.time() - t0:.0f}s", flush=True)
        entries[name] = e
        doc = build_doc(host, pack, pages, {n: entries[n] for n in names if n in entries})
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        tmp.replace(path)  # partial results survive a stopped probe
    print_table(doc)
    print(f"\nWrote {path}")
    return doc


def print_table(doc: dict) -> None:
    rows = [("model", "status", "vmhwm_mb", "pages/min", "note")]
    for n, e in doc["models"].items():
        f = lambda v: "-" if v is None else f"{v:g}"  # noqa: E731
        rows.append((n, e["status"], f(e["vmhwm_mb"]), f(e["pages_per_min"]), (e["error"] or "")[:60]))
    w = [max(len(r[i]) for r in rows) for i in range(5)]
    for r in rows:
        print("  " + "  ".join(c.ljust(w[i]) for i, c in enumerate(r)))


def main(args: argparse.Namespace) -> int:
    if getattr(args, "checkpoint_dtype", False):
        os.environ["CRB_PROBE_DTYPE"] = "checkpoint"  # inherited by the per-model subprocesses
    run_probe(args.pack, args.pages, args.only or None, args.timeout_min, budget_min=args.budget_min)
    return 0


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pack", default=DEFAULT_PACK, help=f"pack whose pages are encoded (default {DEFAULT_PACK})")
    p.add_argument("--pages", type=int, default=DEFAULT_PAGES, help=f"pages to time per model (default {DEFAULT_PAGES})")
    p.add_argument("--only", action="append", metavar="NAME", help="only this model (repeatable); other rows are kept")
    p.add_argument("--budget-min", type=float, default=DEFAULT_BUDGET_MIN,
                   help=f"stop timing a model after this many minutes even if fewer pages are done (default {DEFAULT_BUDGET_MIN:g})")
    p.add_argument("--checkpoint-dtype", action="store_true",
                   help="run bf16 models as bf16 even on a CPU without hardware bf16 (very slow; default: float32 there)")
    p.add_argument("--timeout-min", type=float, default=DEFAULT_TIMEOUT_MIN,
                   help=f"per-model limit for load + encode, minutes (default {DEFAULT_TIMEOUT_MIN:g})")


def _child_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m crb.probe")
    ap.add_argument("--one", required=True)
    ap.add_argument("--stage", choices=("download", "run"), required=True)
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--pages", type=int, default=DEFAULT_PAGES)
    ap.add_argument("--budget-min", type=float, default=DEFAULT_BUDGET_MIN)
    a = ap.parse_args(argv)
    res = _child(a.one, a.stage, a.pack, a.pages, a.budget_min * 60)
    print(RESULT_PREFIX + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(_child_main(sys.argv[1:]))
    ap = argparse.ArgumentParser(prog="python -m crb.probe")
    add_arguments(ap)
    sys.exit(main(ap.parse_args()))
