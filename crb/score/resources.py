"""metrics.resources: what the run had to work with, and the results read in that light.

Raw scores and ranks are never changed here. This module adds context:

* machine   - the computer the adapter ran on (from run.json "pi" and health.csv).
* time_split - per answer, how much wall time was the Pi's own work and how much was waiting for a
  remote model (proxy.jsonl calls that carry the answer's qid). A slow first token caused by a slow
  remote model or network is not the Pi's fault, and this shows it.
* footprint - memory and CPU the adapter used, against what the machine has.
* models    - which remote models the system called, so the reader can compare them with the LLMs in
  the published rows.
* size_class - retrieval rank among published retrievers that also fit a small CPU-only machine
  (under SIZE_CLASS_MAX_M million parameters), using the retriever size the adapter declares.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import literature
from .stats import percentile

ANSWER_AXES = (2, 3, 4)
SIZE_CLASS_MAX_M = 1000  # "fits a Raspberry Pi CPU": under 1B parameters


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


def models(proxy_rows: Sequence[Mapping[str, Any]]) -> list[dict]:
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


def size_class(retrieval: Mapping[str, Any], decl: Mapping[str, Any]) -> dict:
    """Retrieval rank among published retrievers under SIZE_CLASS_MAX_M million parameters."""
    params = _num(decl.get("retriever_params_m"))
    out: dict[str, Any] = {"max_params_m": SIZE_CLASS_MAX_M, "retriever": decl.get("retriever"),
                           "retriever_params_m": params, "packs": {}}
    if params is None:
        out["reason"] = "The adapter did not declare its retriever size (resources.retriever_params_m in /health)."
        return out
    if params >= SIZE_CLASS_MAX_M:
        out["reason"] = f"Your retriever has {params:g}M parameters, above the {SIZE_CLASS_MAX_M}M small-machine class."
        return out
    for pack, mm in sorted(retrieval.items()):
        v = _num((mm or {}).get("ndcg10"))
        if v is None:
            continue
        rows = [r for r in literature.rows("retrieval", pack)
                if r.get("params_m") is not None and r["params_m"] < SIZE_CLASS_MAX_M]
        if not rows:
            continue
        higher = sum(1 for r in rows if r["value"] > v)
        out["packs"][pack] = {"value": v, "rank": higher + 1, "of": len(rows) + 1,
                              "best": max(rows, key=lambda r: r["value"]),
                              "rows": [{"name": r["name"], "value": r["value"], "params_m": r["params_m"]}
                                       for r in rows]}
    return out


def summarize(session: Mapping[str, Any], answers: Sequence[Mapping[str, Any]],
              proxy_rows: Sequence[Mapping[str, Any]], metrics: Mapping[str, Any],
              override: Mapping[str, Any] | None = None) -> dict:
    health = metrics.get("health") or {}
    mach = machine(session, health)
    decl = declared(session, override)
    return {"machine": mach, "declared": decl, "time_split": time_split(answers, proxy_rows),
            "footprint": footprint(mach, health, metrics.get("latency") or {}),
            "models": models(proxy_rows), "size_class": size_class(metrics.get("retrieval") or {}, decl),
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
