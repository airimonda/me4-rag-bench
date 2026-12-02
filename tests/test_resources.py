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


def test_size_class_ranks_small_retrievers_only():
    sc = R.size_class({"vidore_v3_hr": {"ndcg10": 50.1}}, {"retriever": "BM25", "retriever_params_m": 0})
    c = sc["packs"]["vidore_v3_hr"]
    assert all(r["params_m"] < R.SIZE_CLASS_MAX_M for r in c["rows"])
    assert c["of"] == len(c["rows"]) + 1
    assert c["rank"] == 1 + sum(r["value"] > 50.1 for r in c["rows"])
    assert "ColEmbed-3B-v2" not in {r["name"] for r in c["rows"]}


def test_size_class_needs_a_declared_size():
    assert "did not declare" in R.size_class({"vidore_v3_hr": {"ndcg10": 50}}, {})["reason"]
    big = R.size_class({"vidore_v3_hr": {"ndcg10": 50}}, {"retriever_params_m": 3000})
    assert big["packs"] == {} and "above" in big["reason"]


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
