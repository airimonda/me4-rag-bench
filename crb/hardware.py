"""Board profiles: fixed per-board constants for the comparability rule (no live probing).

The class runs on Raspberry Pi 4 (4 or 8 GB) and Raspberry Pi 5 (4, 8 or 16 GB). A run is matched to
one of these profiles from its board model string and MemTotal; the rule then uses only the constants
below, so every student with the same board and RAM is compared with the same published rows.

Where the numbers come from
* Per-model peak memory (VmHWM) and encode throughput: measured once on a Raspberry Pi 4 Model B,
  4 GB, Raspberry Pi OS (aarch64), torch 2.13 CPU, 2026-12-02, encoding 16 pages of vidore_v3_hr
  (text: <page>.md capped at 512 tokens; image: <page>.png), one page per call, after one warm-up
  page; float32 except where noted. Peak memory depends on the model and the software, not on the
  board, so it is used for every profile.
* Throughput was measured on a Pi 4 only. Pi 5 profiles use the Pi 4 rates, so the ingest times shown
  for a Pi 5 are upper estimates (a Pi 5 is faster). Throughput never decides comparability.
* Memory available to the system = nominal RAM - RESERVED_MB - OS_IDLE_MB, both measured on the Pi 4
  above (4096 MB nominal, MemTotal 3,795 MB; MemAvailable 3,307 MB at idle).
* Models too big to load on the measured 4 GB Pi were not measured. On a larger board they are judged
  by their checkpoint weights (crb.models) for memory; their ingest time is shown as a lower bound,
  from the largest smaller measured model of the same input mode.
* Comparability is memory only. Ingest time on the board is reported next to each model as a cost.
"""
from __future__ import annotations

from typing import Any, Mapping

MEASURED_ON = "Raspberry Pi 4 Model B, 4 GB (2026-12-02)"
RESERVED_MB = 301     # 4096 nominal - 3,795 MemTotal: firmware/GPU/CMA reservation
OS_IDLE_MB = 488      # MemTotal - MemAvailable at idle, Raspberry Pi OS

# name (crb.models / literature Table 9) -> peak RSS (MB) and pages per minute on the Pi 4
MEASURED: dict[str, dict[str, Any]] = {
    "Mxbai Edge 32M": {"vmhwm_mb": 678, "pages_per_min": 58.3},
    "GTE-ModernColBERT": {"vmhwm_mb": 1085, "pages_per_min": 9.01},
    "LFM2-350M": {"vmhwm_mb": 1835, "pages_per_min": 3.48},
    "BGE-M3": {"vmhwm_mb": 2203, "pages_per_min": 1.50},
    "Qwen3-0.6B": {"vmhwm_mb": 1615, "pages_per_min": 0.041,
                   "note": "bf16 (float32 needed 3.2 GB and did not fit the 4 GB Pi)"},
    "ColSmol-256M": {"vmhwm_mb": 2297, "pages_per_min": 0.342},
    "ColModernVBERT": {"vmhwm_mb": 2200, "pages_per_min": 0.328},
}

BOARDS: dict[str, tuple[int, ...]] = {"Pi 4": (4, 8), "Pi 5": (4, 8, 16)}

# Pages per pack, for the ingest estimate when a run does not report them.
PACK_PAGES = {"vidore_v3_hr": 1110, "vidore_v3_computer_science": 1360}


def available_mb(ram_gb: int) -> int:
    return ram_gb * 1024 - RESERVED_MB - OS_IDLE_MB


def profile_for(board_model: str | None, mem_total_mb: float | None) -> dict:
    """The profile for a run: board from the model string, RAM tier nearest to MemTotal."""
    board = "Pi 5" if board_model and "Pi 5" in board_model else "Pi 4"
    tiers = BOARDS[board]
    if mem_total_mb:
        ram = min(tiers, key=lambda t: abs(t * 1024 - RESERVED_MB - float(mem_total_mb)))
    else:
        ram = tiers[0]
    known = bool(board_model and ("Pi 4" in board_model or "Pi 5" in board_model))
    return {"board": board, "ram_gb": ram, "label": f"Raspberry {board}, {ram} GB",
            "available_mb": available_mb(ram), "matched": known,
            "throughput_from": "measured on this board type" if board == "Pi 4" else
                               "Pi 4 rates (Pi 5 not measured; its ingest times are upper estimates)",
            "measured_on": MEASURED_ON}


def all_profiles() -> list[dict]:
    return [profile_for(f"Raspberry {b} Model B", t * 1024 - RESERVED_MB) for b, ts in BOARDS.items() for t in ts]


def board_of(session: Mapping[str, Any]) -> dict:
    pi = session.get("pi") if isinstance(session.get("pi"), Mapping) else {}
    return profile_for(pi.get("model"), pi.get("mem_total_mb"))
