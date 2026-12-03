"""metrics.resources: what the run had to work with, and the results read in that light.

Raw scores and ranks are never changed here. This module adds context:

* machine   - the computer the adapter ran on (from run.json "pi" and health.csv).
* time_split - per answer, how much wall time was the Pi's own work and how much was waiting for a
  remote model (proxy.jsonl calls that carry the answer's qid). A slow first token caused by a slow
  remote model or network is not the Pi's fault, and this shows it.
* footprint - memory and CPU the adapter used, against what the machine has.
* models    - which remote models the system called, so the reader can compare them with the LLMs in
  the published rows.
* retrievers - per published retriever: fits this board or not, from the board profile constants
  (crb.hardware: peak RSS and throughput measured once per model, memory per board and RAM size).
* comparable - per layer, which published rows are comparable to this run, and why not the others.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import hardware, literature, models
from ..config import INGEST_TIMEOUT as INGEST_LIMIT_S
from .stats import percentile

ANSWER_AXES = (2, 3, 4)


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _dist(xs: Sequence[float]) -> dict:
    if not xs:
        return {"p50": None, "p90": None, "n": 0}
    return {"p50": round(percentile(xs, 50)), "p90": round(percentile(xs, 90)), "n": len(xs)}


def _union_ms(intervals: list[tuple[float, float]]) -> float:
    """Total length of the union of [start, end] intervals (parallel calls count once)."""
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def time_split(answers: Sequence[Mapping[str, Any]], proxy_rows: Sequence[Mapping[str, Any]]) -> dict:
    """Per timed answer: remote-model wait (union of its proxy calls) vs the rest (local work).

    Proxy records carry `t` (run clock, seconds, taken when the call started), `latency_ms`, `axis`
    and `qid`. Calls that skip the proxy (a model on the Pi, a direct API call) count as local time.
    """
    calls: dict[tuple[int, str], list[tuple[float, float]]] = {}
    for r in proxy_rows:
        t, ms, qid, ax = _num(r.get("t")), _num(r.get("latency_ms")), r.get("qid"), r.get("axis")
        if t is None or ms is None or qid is None or ax is None:
            continue
        try:
            calls.setdefault((int(ax), str(qid)), []).append((t * 1000.0, t * 1000.0 + ms))
        except (TypeError, ValueError):
            continue
    local, remote = [], []
    for a in answers:
        if a.get("warmup") or a.get("error") or a.get("axis") not in ANSWER_AXES:
            continue
        lm = a.get("latency_ms") if isinstance(a.get("latency_ms"), Mapping) else {}
        tot = _num(lm.get("total"))
        if tot is None:
            continue
        wait = min(tot, _union_ms(calls.get((int(a["axis"]), str(a.get("qid"))), [])))
        remote.append(wait)
        local.append(tot - wait)
    s_l, s_r = sum(local), sum(remote)
    return {"local_ms": _dist(local), "remote_ms": _dist(remote),
            "remote_share": round(s_r / (s_l + s_r), 4) if (s_l + s_r) > 0 else None,
            "measured": bool(calls) and bool(local)}


def models_used(proxy_rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Remote models the system called through the proxy, by phase group (answer vs ingest)."""
    c: Counter = Counter()
    for r in proxy_rows:
        m = r.get("model")
        if not m:
            continue
        c[(str(m), "ingest" if r.get("phase") == "ingest" else "answer")] += 1
    return [{"model": m, "used_for": u, "calls": n} for (m, u), n in c.most_common()]


def machine(session: Mapping[str, Any], health: Mapping[str, Any]) -> dict:
    pi = session.get("pi") if isinstance(session.get("pi"), Mapping) else {}
    return {"model": pi.get("model") or pi.get("machine"), "arch": pi.get("machine"), "os": pi.get("os"),
            "cpus": pi.get("cpus"), "mem_total_mb": pi.get("mem_total_mb"),
            "arm_mhz_max": health.get("arm_mhz_max"), "net_rtt_p50_ms": health.get("net_rtt_p50"),
            "net_rtt_p90_ms": health.get("net_rtt_p90")}


def footprint(mach: Mapping[str, Any], health: Mapping[str, Any], latency: Mapping[str, Any]) -> dict:
    rss, mem = _num(health.get("adapter_rss_max_mb")), _num(mach.get("mem_total_mb"))
    cpus = _num(mach.get("cpus"))
    ingest = {}
    for pack, v in (latency.get("ingest") or {}).items():
        s, p = _num((v or {}).get("seconds")), _num((v or {}).get("pages"))
        if s and p:
            ppm = p / (s / 60.0)
            ingest[pack] = {"pages_per_min": round(ppm, 1),
                            "pages_per_min_per_core": round(ppm / cpus, 1) if cpus else None}
    return {"adapter_rss_max_mb": rss,
            "adapter_mem_share": round(rss / mem, 4) if rss and mem else None,
            "cpu_p95": health.get("cpu_p95"), "busiest_core_p95": health.get("busiest_core_p95"),
            "ingest": ingest}


def declared(session: Mapping[str, Any], override: Mapping[str, Any] | None = None) -> dict:
    """Resources the adapter declared in GET /health ("resources"), with CLI overrides on top."""
    h = session.get("adapter_health") if isinstance(session.get("adapter_health"), Mapping) else {}
    d = dict(h.get("resources") or {}) if isinstance(h.get("resources"), Mapping) else {}
    for k, v in (override or {}).items():
        if v is not None:
            d[k] = v
    return d


def available_memory(session: Mapping[str, Any], health: Mapping[str, Any]) -> dict:
    """Memory the system could give to its own components, measured on the host during the run.

    min MemAvailable over the run + max adapter RSS (the adapter's own memory is usable by whatever
    retriever it runs). Falls back to MemAvailable read at preflight. Swap is not counted.
    """
    avail, rss = _num(health.get("mem_avail_min_mb")), _num(health.get("adapter_rss_max_mb"))
    if avail is not None:
        return {"available_mb": round(avail + (rss or 0.0), 1), "mem_avail_min_mb": avail,
                "adapter_rss_max_mb": rss, "source": "run"}
    pi = session.get("pi") if isinstance(session.get("pi"), Mapping) else {}
    pre = _num(pi.get("mem_available_mb"))
    if pre is not None:
        return {"available_mb": pre, "mem_avail_min_mb": None, "adapter_rss_max_mb": None, "source": "preflight"}
    return {"available_mb": None, "mem_avail_min_mb": None, "adapter_rss_max_mb": None, "source": None}


def _pack_pages(session: Mapping[str, Any], pack: str) -> float | None:
    v = (session.get("ingest") or {}).get(pack) if isinstance(session.get("ingest"), Mapping) else None
    got = _num((v or {}).get("pages")) if isinstance(v, Mapping) else None
    return got or hardware.PACK_PAGES.get(pack)


def admit_retrievers(session: Mapping[str, Any], prof: Mapping[str, Any], packs: Sequence[str]) -> dict:
    """Per published retriever: does it fit this board profile (crb.hardware), and why.

    Measured model: fits <=> peak RSS <= the profile's available memory and the estimated full-pack
    ingest (pages / pages per minute) <= the harness ingest limit. Not measured (too big for the 4 GB
    Pi it was measured on): checkpoint weights must fit the profile's memory, and a model with more
    parameters than a measured same-mode model that already misses the ingest limit misses it too.
    """
    avail = _num(prof.get("available_mb"))
    limit_min = INGEST_LIMIT_S / 60.0
    packs = list(packs) or list(hardware.PACK_PAGES)
    out: dict[str, dict] = {}

    def ingest(ppm: float) -> tuple[dict, list[str]]:
        est, slow = {}, []
        for p in packs:
            pages = _pack_pages(session, p)
            if pages and ppm:
                est[p] = round(pages / ppm, 1)
                if est[p] > limit_min:
                    slow.append(f"{p} ingest ≈ {est[p]:,.0f} min > {limit_min:.0f} min")
        return est, slow

    for name, f in models.RETRIEVERS.items():
        w_mb = f["weight_bytes"] / 1e6
        row = {"params_m": round(f["params"] / 1e6, 1), "weight_mb": round(w_mb, 1), "dtype": f.get("dtype"),
               "basis": "profile", "vmhwm_mb": None, "pages_per_min": None, "ingest_min": {}, "fits": None,
               "reason": ""}
        m = hardware.MEASURED.get(name)
        if f["mode"] == "none":
            row.update(fits=True, basis="no model", reason="no model weights")
        elif m:
            row["vmhwm_mb"], row["pages_per_min"] = m["vmhwm_mb"], m["pages_per_min"]
            row["ingest_min"], slow = ingest(m["pages_per_min"])
            ok_mem = avail is not None and m["vmhwm_mb"] <= avail
            row["fits"] = bool(ok_mem and not slow)
            row["reason"] = (f"peak RSS {m['vmhwm_mb']:,} MB > {avail:,.0f} MB available" if not ok_mem else
                             "; ".join(slow) if slow else "peak RSS and ingest time within limits")
            if m.get("note"):
                row["reason"] += f" ({m['note']})"
        elif avail is not None and w_mb > avail:
            row.update(fits=False, reason=f"weights {w_mb:,.0f} MB > {avail:,.0f} MB available")
        else:
            ref = [(n, hardware.MEASURED[n]) for n, g in models.RETRIEVERS.items()
                   if n in hardware.MEASURED and g["mode"] == f["mode"] and g["params"] <= f["params"]
                   and ingest(hardware.MEASURED[n]["pages_per_min"])[1]]
            if ref:
                n, r = max(ref, key=lambda x: models.RETRIEVERS[x[0]]["params"])
                row.update(fits=False, reason=f"not measured; larger than {n} ({r['pages_per_min']:g} pages/min), "
                                              "which already misses the ingest limit")
            else:
                row["reason"] = "not measured"
        out[name] = row
    return out


def comparable_sets(retr: Mapping[str, dict], llm_hosted: bool | None) -> dict:
    """layer -> {"include": [row names], "exclude": [{"name", "reason"}]} (pack-independent)."""
    out: dict[str, dict] = {}
    rows = {r["name"]: r for r in literature.PUBLISHED["retrieval"]["rows"]}
    inc, exc = [], []
    for n in rows:
        a = retr.get(n) or {}
        (inc if a.get("fits") else exc).append(n if a.get("fits") else {"name": n, "reason": a.get("reason") or "unknown"})
    out["retrieval"] = {"include": inc, "exclude": exc}
    inc, exc = [], []
    for r in literature.PUBLISHED["e2e"]["rows"]:
        bad = [x for x in r.get("retrievers") or [] if not (retr.get(x) or {}).get("fits")]
        if bad:
            exc.append({"name": r["name"], "reason": "retriever does not fit: " +
                        "; ".join(f"{x} ({(retr.get(x) or {}).get('reason')})" for x in bad)})
        else:
            inc.append(r["name"])
    out["e2e"] = {"include": inc, "exclude": exc}
    for layer in ("gold", "crag"):
        names = [r["name"] for r in literature.PUBLISHED[layer]["rows"]]
        out[layer] = {"include": names, "exclude": [],
                      "note": ("hosted LLM on both sides; layer not bound by this machine" if llm_hosted else
                               "your LLM was not seen by the token proxy; published LLM rows kept, comparability not assessed")}
    return out


def summarize(session: Mapping[str, Any], answers: Sequence[Mapping[str, Any]],
              proxy_rows: Sequence[Mapping[str, Any]], metrics: Mapping[str, Any],
              override: Mapping[str, Any] | None = None) -> dict:
    health = metrics.get("health") or {}
    mach = machine(session, health)
    mem = available_memory(session, health)
    prof = hardware.board_of(session)
    packs = sorted((metrics.get("retrieval") or {}).keys()) or sorted((session.get("ingest") or {}).keys())
    retr = admit_retrievers(session, prof, packs)
    mods = models_used(proxy_rows)
    hosted = any(m["used_for"] == "answer" for m in mods) or None
    return {"machine": mach, "memory": mem, "declared": declared(session, override),
            "profile": prof, "profiles": hardware.all_profiles(),
            "time_split": time_split(answers, proxy_rows),
            "footprint": footprint(mach, health, metrics.get("latency") or {}),
            "models": mods, "llm_hosted": hosted, "retrievers": retr,
            "comparable": comparable_sets(retr, hosted),
            "ingest_limit_min": INGEST_LIMIT_S / 60.0, "size_source": models.SIZE_SOURCE,
            "published_llms": literature.PUBLISHED_LLMS}


DECLARED_FILE = "declared.json"  # written by `crb score/report --retriever ...`; wins over /health


def read_override(run_dir: Path) -> dict:
    try:
        v = json.loads((Path(run_dir) / DECLARED_FILE).read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def write_override(run_dir: Path, retriever: str | None = None, retriever_params_m: float | None = None) -> dict:
    d = read_override(run_dir)
    if retriever is not None:
        d["retriever"] = retriever
    if retriever_params_m is not None:
        d["retriever_params_m"] = retriever_params_m
    (Path(run_dir) / DECLARED_FILE).write_text(json.dumps(d, indent=1), encoding="utf-8")
    return d


def from_run_dir(run_dir: Path, session: Mapping[str, Any], metrics: Mapping[str, Any]) -> dict:
    """metrics.resources from the files of a run (no judge needed)."""
    from .cost import read_jsonl
    answers: dict = {}
    for a in read_jsonl(Path(run_dir) / "answers.jsonl"):
        answers[(a.get("axis"), a.get("qid"))] = a  # last line per question wins, as in results.build
    return summarize(session, list(answers.values()), read_jsonl(Path(run_dir) / "proxy.jsonl"), metrics,
                     read_override(run_dir))
