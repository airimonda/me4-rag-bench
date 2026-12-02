"""crb probe: the pure parts (no ML libraries)."""
import json

from crb import models, probe

MEMINFO = """MemTotal:        3887104 kB
MemFree:         2035920 kB
MemAvailable:    3228000 kB
SwapTotal:       2097136 kB
HugePages_Total:       0
"""

STATUS = """Name:\tpython
VmPeak:\t 5000000 kB
VmHWM:\t 2048000 kB
VmRSS:\t 1024000 kB
"""


def test_parse_meminfo_gives_bytes():
    mi = probe.parse_meminfo(MEMINFO)
    assert mi["MemAvailable"] == 3228000 * 1024
    assert mi["SwapTotal"] == 2097136 * 1024
    assert mi["HugePages_Total"] == 0


def test_parse_status_fields():
    assert probe.parse_status_kb(STATUS, "VmHWM") == 2048000 * 1024
    assert probe.parse_status_kb(STATUS, "VmRSS") == 1024000 * 1024
    assert probe.parse_status_kb(STATUS, "VmSwap") is None


def test_select_pages_is_deterministic_and_spread():
    ids = [f"p{i:04d}" for i in range(1110)][::-1]  # unsorted input
    a, b = probe.select_pages(ids, 16), probe.select_pages(list(ids), 16)
    assert a == b and len(a) == 16 and a == sorted(a)
    assert a[0] == "p0000" and a[1] == "p0069" and len(set(a)) == 16
    assert probe.select_pages(["b", "a"], 16) == ["a", "b"]
    assert probe.select_pages([], 16) == [] and probe.select_pages(["a"], 0) == []


def test_too_big_decision_uses_the_machines_memory():
    assert probe.too_big(3_300_000_000, 3_000_000_000) is True
    assert probe.too_big(3_000_000_000, 3_000_000_000) is False
    assert probe.decide("BM25S", 10**12) == "no_model"
    assert probe.decide("Qwen3-8B", 4 * 10**9) == "too_big"
    assert probe.decide("Qwen3-8B", 64 * 10**9) is None
    assert probe.decide("Mxbai Edge 32M", 4 * 10**9) is None
    # LoRA models count base + adapter, as in models.RETRIEVERS
    assert probe.decide("ColSmol-256M", models.RETRIEVERS["ColSmol-256M"]["weight_bytes"] - 1) == "too_big"


def test_probe_json_shape_matches_the_contract(tmp_path):
    host = {"model": "Raspberry Pi 4 Model B", "machine": "aarch64", "cpus": 4,
            "mem_total_mb": 3796, "mem_available_mb": 3153, "swap_total_mb": 2047}
    entries = {n: probe.blank_entry(n) for n in models.RETRIEVERS}
    entries["BM25S"]["status"] = "no_model"
    doc = probe.build_doc(host, "vidore_v3_hr", 16, entries)
    doc = json.loads(json.dumps(doc))
    assert doc["crb_probe"] == 1 and doc["pack"] == "vidore_v3_hr" and doc["pages_sampled"] == 16
    assert set(doc["host"]) == {"model", "machine", "cpus", "mem_total_mb", "mem_available_mb", "swap_total_mb"}
    assert len(doc["models"]) == len(models.RETRIEVERS) == 21
    keys = {"hf_id", "mode", "status", "weight_bytes", "load_s", "rss_after_load_mb", "vmhwm_mb", "pages_per_min", "error"}
    for n, e in doc["models"].items():
        assert set(e) == keys and e["mode"] in ("text", "image", "none")
        assert e["weight_bytes"] == models.RETRIEVERS[n]["weight_bytes"]


def test_host_facts_have_the_documented_keys():
    h = probe.host_facts()
    assert set(h) == {"model", "machine", "cpus", "mem_total_mb", "mem_available_mb", "swap_total_mb"}


def test_run_probe_without_ml_libs_marks_small_models_unsupported_or_error(tmp_path, monkeypatch):
    monkeypatch.setenv("CRB_DATA", str(tmp_path))
    monkeypatch.setattr(probe, "host_facts", lambda: {"model": "x", "machine": "m", "cpus": 1, "mem_total_mb": 1,
                                                      "mem_available_mb": 1, "swap_total_mb": 0})
    doc = probe.run_probe(only=["BM25S", "Qwen3-8B"], out=tmp_path / "probe.json")
    assert doc["models"]["BM25S"]["status"] == "no_model"
    assert doc["models"]["Qwen3-8B"]["status"] == "too_big"
    assert json.loads((tmp_path / "probe.json").read_text())["models"].keys() == doc["models"].keys()
