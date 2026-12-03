"""summary.md: the verdict as text, for slides."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

LAYERS = (("retrieval", "L1 retrieval", "ndcg10", "nDCG@10"),
          ("gold", "L2 generation, gold pages", "acc", "accuracy"),
          ("e2e", "L3 end-to-end", "acc", "accuracy"),
          ("crag", "L4 CRAG Task 1", "truthfulness", "truthfulness"))


def _f(v: Any, d: int = 1) -> str:
    return "–" if not isinstance(v, (int, float)) or isinstance(v, bool) else f"{v:.{d}f}"


def _sec(ms: Any) -> str:
    return "–" if not isinstance(ms, (int, float)) else f"{ms / 1000:.1f} s"


def render(results: dict) -> str:
    m = results.get("metrics") or {}
    ranks = results.get("ranks") or {}
    sess = results.get("session") or {}
    mode = results.get("mode", "official")
    res = m.get("resources") or {}
    out: list[str] = ["# Machine Exercise 4 Benchmark", ""]
    meta = [str(sess.get("student") or "unknown student"), f"mode {mode}", f"sample {sess.get('sample') or 'class-v1'}"]
    out.append(" · ".join(meta))
    out.append("")
    if results.get("comparable") is False or mode == "smoke":
        out += ["> Practice run — not comparable to published results", ""]
    if results.get("status") in ("interrupted", "incomplete", "running"):
        out += [f"> Run {results['status']}: scores cover only the questions answered so far.", ""]

    ts = res.get("time_split") or {}
    ft = (m.get("latency") or {}).get("first_token") or {}
    out.append("## Latency")
    if ts.get("measured"):
        lp, rp = ts.get("local_ms") or {}, ts.get("remote_ms") or {}
        share = ts.get("remote_share")
        out.append(f"- Per answer: local compute p50 {_sec(lp.get('p50'))} (p90 {_sec(lp.get('p90'))}), "
                   f"LLM wait p50 {_sec(rp.get('p50'))} (p90 {_sec(rp.get('p90'))})"
                   + (f"; LLM-wait share {share * 100:.0f}%" if isinstance(share, (int, float)) else "") + ".")
    out.append(f"- TTFT p50 {_sec(ft.get('p50'))}, p90 {_sec(ft.get('p90'))}.")
    out.append("")

    out.append("## Results vs comparable published systems")
    prof = res.get("profile") or {}
    if prof.get("available_mb"):
        out.append(f"Comparable = every on-device component fits the board profile {prof['label']} "
                   f"({prof['available_mb']:,} MB available; peak RSS and ingest ≤ {res.get('ingest_limit_min', 60):.0f} min "
                   "from crb.hardware constants). Hosted LLMs always admissible. Ties = published value inside your 95% CI.")
        out.append("")
    out += ["| Test | Metric | You | Rank (comparable) | Within CI | All published |", "|---|---|---|---|---|---|"]
    for layer, title, field, unit in LAYERS:
        for pack, mm in sorted((m.get(layer) or {}).items()):
            v = mm.get(field)
            if v is None:
                out.append(f"| {title} · {pack} | {unit} | not judged | – | – | – |")
                continue
            ci = mm.get("ci95")
            you = _f(v) + (f" ± {_f(ci)}" if ci else "")
            rk = ranks.get(f"{layer}.{pack}")
            if not rk:
                out.append(f"| {title} · {pack} | {unit} | {you} | – | – | – |")
            elif not rk.get("n_comparable"):
                out.append(f"| {title} · {pack} | {unit} | {you} | none comparable | – | {rk.get('rank_all')} of {rk.get('of_all')} |")
            else:
                tie = f"{len(rk.get('tied') or [])} of {rk['n_comparable']}" if ci else "–"
                out.append(f"| {title} · {pack} | {unit} | {you} | {rk['rank']} of {rk['of']} | {tie} | "
                           f"{rk.get('rank_all')} of {rk.get('of_all')} |")
    out.append("")

    out.append("## Cost, Pi health, machine")
    c = m.get("cost") or {}
    if c.get("measured") or isinstance(c.get("judge_usd"), (int, float)):
        bits = []
        if isinstance(c.get("system_usd"), (int, float)):
            bits.append(f"${c['system_usd']:.2f} your system")
        if isinstance(c.get("judge_usd"), (int, float)):
            bits.append(f"${c['judge_usd']:.2f} judges")
        out.append("- Cost: " + ", ".join(bits) + ".")
    else:
        out.append("- Cost: not measured.")
    h = m.get("health") or {}
    if h.get("available"):
        thr = h.get("throttled_share")
        out.append(f"- Pi health: peak {_f(h.get('temp_max'))} °C, "
                   + ("throttle flags not read" if thr is None else f"throttled {thr * 100:.1f}% of the run")
                   + (", under-voltage seen" if h.get("under_voltage") else "") + ".")
    else:
        out.append("- Pi health: no Pi stats.")
    out += _machine(res)
    notes = results.get("notes") or []
    if notes:
        out += ["", "Notes:"] + [f"- {n}" for n in notes]
    out.append("")
    return "\n".join(out)


def _machine(r: dict) -> list[str]:
    out: list[str] = []
    ma, mem, prof = r.get("machine") or {}, r.get("memory") or {}, r.get("profile") or {}
    if ma.get("model"):
        out.append(f"- Host: {ma['model']}, {ma.get('cpus') or '?'} cores, MemTotal {_f(ma.get('mem_total_mb'), 0)} MB.")
    if prof.get("label"):
        out.append(f"- Board profile: {prof['label']}, {prof['available_mb']:,} MB available for the system (constant); "
                   f"throughput: {prof.get('throughput_from')}.")
    if mem.get("available_mb"):
        out.append(f"- Measured during the run: min MemAvailable {_f(mem.get('mem_avail_min_mb'), 0)} MB, "
                   f"adapter RSS max {_f(mem.get('adapter_rss_max_mb'), 0)} MB.")
    retr = r.get("retrievers") or {}
    if retr:
        fit = [n for n, v in retr.items() if v.get("fits")]
        out.append(f"- Published retrievers that fit: {len(fit)} of {len(retr)} ({', '.join(fit)}).")
    return out


def write(run_dir: Path, results: dict) -> Path:
    run_dir = Path(run_dir)
    out = run_dir / "summary.md"
    tmp = run_dir / "summary.md.tmp"
    tmp.write_text(render(results), encoding="utf-8")
    os.replace(tmp, out)
    return out
