"""metrics.resources: time split, size class, declared overrides."""
from crb import hardware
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


def _sess(model="Raspberry Pi 4 Model B Rev 1.1", mem_total=3796):
    return {"pi": {"model": model, "mem_total_mb": mem_total}, "ingest": {"vidore_v3_hr": {"pages": 1110}}}


def test_board_profiles_are_constants():
    p4 = hardware.board_of(_sess())
    assert (p4["board"], p4["ram_gb"], p4["available_mb"]) == ("Pi 4", 4, 3307)
    assert hardware.board_of(_sess(mem_total=7810))["ram_gb"] == 8
    p5 = hardware.board_of(_sess("Raspberry Pi 5 Model B Rev 1.0", 16200))
    assert (p5["board"], p5["ram_gb"], p5["available_mb"]) == ("Pi 5", 16, 15595)
    assert "Pi 4 rates" in p5["throughput_from"]
    assert hardware.board_of(_sess(mem_total=None))["ram_gb"] == 4      # missing MemTotal: smallest tier
    assert [p["label"] for p in hardware.all_profiles()] == [
        "Raspberry Pi 4, 4 GB", "Raspberry Pi 4, 8 GB", "Raspberry Pi 5, 4 GB", "Raspberry Pi 5, 8 GB", "Raspberry Pi 5, 16 GB"]


def test_rule_on_every_profile():
    for prof in hardware.all_profiles():
        retr = R.admit_retrievers(_sess(), prof, ["vidore_v3_hr", "vidore_v3_computer_science"])
        assert {n for n, v in retr.items() if v["fits"]} == {"BM25S", "Mxbai Edge 32M"}, prof["label"]
        assert all(v["fits"] is not None for v in retr.values())
        assert "ingest" in retr["GTE-ModernColBERT"]["reason"]
    small = R.admit_retrievers(_sess(), hardware.profile_for("Raspberry Pi 4 Model B", 3795), ["vidore_v3_hr"])
    assert "weights 4,834 MB > 3,307 MB" in small["ColEmbed-1B"]["reason"]
    big = R.admit_retrievers(_sess(), hardware.profile_for("Raspberry Pi 5 Model B", 16000), ["vidore_v3_hr"])
    assert "larger than ColModernVBERT" in big["ColEmbed-1B"]["reason"]
    assert "larger than Qwen3-0.6B" in big["Qwen3-8B"]["reason"]


def test_rule_when_rates_allow():
    fake = {"available_mb": 3307}
    retr = R.admit_retrievers({"ingest": {}}, fake, ["vidore_v3_hr"])
    assert retr["Mxbai Edge 32M"]["ingest_min"]["vidore_v3_hr"] == round(1110 / 58.3, 1)   # pack size fallback
    tiny = R.admit_retrievers(_sess(), {"available_mb": 1000}, ["vidore_v3_hr"])
    assert not tiny["GTE-ModernColBERT"]["fits"] and "peak RSS 1,085 MB" in tiny["GTE-ModernColBERT"]["reason"]


def test_comparable_sets():
    retr = R.admit_retrievers(_sess(), hardware.board_of(_sess()), ["vidore_v3_hr"])
    c = R.comparable_sets(retr, True)
    assert sorted(c["retrieval"]["include"]) == ["BM25S", "Mxbai Edge 32M"] and len(c["retrieval"]["exclude"]) == 19
    assert c["e2e"]["include"] == [] and len(c["e2e"]["exclude"]) == 8
    assert len(c["gold"]["include"]) == 3 and len(c["crag"]["include"]) == 8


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
