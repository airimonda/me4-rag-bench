"""metrics.resources: time split, size class, declared overrides."""
from crb.score import resources as R


def _ans(qid, total, axis=3, **kw):
    return dict({"qid": qid, "axis": axis, "latency_ms": {"total": total}}, **kw)


def test_time_split_counts_parallel_calls_once():
    answers = [_ans("a", 10_000), _ans("b", 4_000), _ans("w", 9_000, warmup=True)]
    proxy = [
        {"t": 1.0, "latency_ms": 6000, "qid": "a", "axis": 3},
        {"t": 2.0, "latency_ms": 6000, "qid": "a", "axis": 3},  # overlaps the first: union 7 s
        {"t": 0.0, "latency_ms": 9000, "qid": "b", "axis": 3},  # longer than the answer: capped
        {"t": 0.0, "latency_ms": 500, "qid": "a", "axis": 2},   # other axis: not this answer
    ]
    ts = R.time_split(answers, proxy)
    assert ts["measured"] is True
    assert ts["local_ms"]["n"] == 2  # warm-up left out
    assert sorted([ts["local_ms"]["p50"], ts["local_ms"]["p90"]])[0] >= 0
    assert ts["remote_share"] == round((7000 + 4000) / 14000, 4)


def test_time_split_without_proxy_is_unmeasured():
    ts = R.time_split([_ans("a", 1000)], [])
    assert ts["measured"] is False


def _sess(mem_total=3796, probe_host=None):
    return {"pi": {"model": "Raspberry Pi 4 Model B Rev 1.1", "mem_total_mb": mem_total},
            "ingest": {"vidore_v3_hr": {"pages": 1110}}}


def test_weights_rule_uses_measured_memory_only():
    mem = R.available_memory({}, {"mem_avail_min_mb": 2790.9, "adapter_rss_max_mb": 334.7})
    assert mem["available_mb"] == 3125.6 and mem["source"] == "run"
    retr = R.admit_retrievers(_sess(), mem, {}, ["vidore_v3_hr"])
    fit = {n for n, v in retr.items() if v["fits"]}
    assert fit == {"BM25S", "Mxbai Edge 32M", "GTE-ModernColBERT", "LFM2-350M", "BGE-M3", "Qwen3-0.6B",
                   "ColSmol-256M", "ColModernVBERT"}
    assert retr["ColEmbed-1B"]["fits"] is False and "4,834 MB" in retr["ColEmbed-1B"]["reason"]
    small = R.admit_retrievers(_sess(), {"available_mb": 1000.0}, {}, [])
    assert not small["LFM2-350M"]["fits"] and small["GTE-ModernColBERT"]["fits"]
    unknown = R.admit_retrievers(_sess(), {"available_mb": None}, {}, [])
    assert unknown["LFM2-350M"]["fits"] is None


def test_probe_rule_memory_and_ingest_time():
    probe = {"host": {"model": "Raspberry Pi 4 Model B Rev 1.1", "mem_total_mb": 3796},
             "models": {"LFM2-350M": {"status": "ok", "vmhwm_mb": 2000, "pages_per_min": 10},     # 111 min ingest
                        "BGE-M3": {"status": "ok", "vmhwm_mb": 3500, "pages_per_min": 100},       # peak > available
                        "Mxbai Edge 32M": {"status": "ok", "vmhwm_mb": 600, "pages_per_min": 300},
                        "Qwen3-0.6B": {"status": "error", "error": "killed (OOM)"}}}
    retr = R.admit_retrievers(_sess(), {"available_mb": 3126.0}, probe, ["vidore_v3_hr"])
    assert retr["Mxbai Edge 32M"]["fits"] and retr["Mxbai Edge 32M"]["basis"] == "probe"
    assert not retr["LFM2-350M"]["fits"] and "ingest" in retr["LFM2-350M"]["reason"]
    assert not retr["BGE-M3"]["fits"] and "peak RSS" in retr["BGE-M3"]["reason"]
    assert not retr["Qwen3-0.6B"]["fits"] and "OOM" in retr["Qwen3-0.6B"]["reason"]
    assert retr["GTE-ModernColBERT"]["basis"] == "weights"          # not probed: falls back
    other = dict(probe, host={"model": "Raspberry Pi 5 Model B", "mem_total_mb": 8000})
    assert R.probe_matches(other, _sess())[0] is False


def test_comparable_sets():
    mem = {"available_mb": 3126.0}
    retr = R.admit_retrievers(_sess(), mem, {}, [])
    c = R.comparable_sets(retr, True)
    assert len(c["retrieval"]["include"]) == 8 and len(c["retrieval"]["exclude"]) == 13
    assert c["e2e"]["include"] == [] and len(c["e2e"]["exclude"]) == 8
    assert len(c["gold"]["include"]) == 3 and len(c["crag"]["include"]) == 8
    big = R.comparable_sets(R.admit_retrievers(_sess(), {"available_mb": 20000.0}, {}, []), True)
    assert len(big["e2e"]["include"]) == 8


def test_override_beats_health(tmp_path):
    sess = {"adapter_health": {"resources": {"retriever": "dense", "retriever_params_m": 33}}}
    R.write_override(tmp_path, retriever_params_m=0)
    d = R.declared(sess, R.read_override(tmp_path))
    assert d == {"retriever": "dense", "retriever_params_m": 0}


def test_machine_and_footprint():
    sess = {"pi": {"model": "Raspberry Pi 4 Model B", "cpus": 4, "mem_total_mb": 4000}}
    health = {"adapter_rss_max_mb": 400, "arm_mhz_max": 1500, "net_rtt_p50": 40}
    m = R.machine(sess, health)
    fp = R.footprint(m, health, {"ingest": {"p": {"seconds": 60, "pages": 400}}})
    assert fp["adapter_mem_share"] == 0.1
    assert fp["ingest"]["p"] == {"pages_per_min": 400.0, "pages_per_min_per_core": 100.0}
