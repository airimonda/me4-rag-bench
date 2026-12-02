"""Exact sizes of the published retrievers (ViDoRe V3 Table 9), and the probe.json contract.

Sizes come from the checkpoints on Hugging Face, not from model names or the paper:
`params` = safetensors header parameter count (models.safetensors metadata via the HF API);
`weight_bytes` = sum of the weight files (*.safetensors / *.bin) in the repo. For LoRA models
(ColPali family) both are base model + adapter. Retrieved 2026-12-02.

The comparability rule (crb.score.resources) needs nothing else from the model side: whether a
model fits a machine is decided on that machine, from its own /proc/meminfo, and, when the student
ran `crb probe`, from peak RSS and throughput measured there.

probe.json ($CRB_DATA/probe.json, written by `crb probe`, one per machine):
{
  "crb_probe": 1,
  "time": "2026-12-02T12:00:00Z",
  "host": {"model": "Raspberry Pi 4 Model B Rev 1.1", "machine": "aarch64", "cpus": 4,
           "mem_total_mb": 3796, "mem_available_mb": 3153, "swap_total_mb": 2047},
  "pages_sampled": 16,
  "pack": "vidore_v3_hr",
  "models": {
    "<Table 9 name>": {
      "hf_id": "...", "mode": "text" | "image" | "none",
      "status": "ok" | "too_big" | "error" | "unsupported" | "no_model",
      "weight_bytes": int, "load_s": float | null,
      "rss_after_load_mb": float | null, "vmhwm_mb": float | null,
      "pages_per_min": float | null, "error": str | null
    }
  }
}
"""
from __future__ import annotations

# name (as in crb.literature Table 9) -> facts
RETRIEVERS: dict[str, dict] = {
    "BM25S": {"hf_id": None, "base_id": None, "params": 0, "weight_bytes": 0, "dtype": None, "mode": "none", "loader": None},
    "Mxbai Edge 32M": {"hf_id": "mixedbread-ai/mxbai-edge-colbert-v0-32m", "params": 31_883_904,
                       "weight_bytes": 127_535_616, "dtype": "F32", "mode": "text", "loader": "pylate"},
    "GTE-ModernColBERT": {"hf_id": "lightonai/GTE-ModernColBERT-v1", "params": 149_015_808,
                          "weight_bytes": 596_063_232, "dtype": "F32", "mode": "text", "loader": "pylate"},
    "LFM2-350M": {"hf_id": "LiquidAI/LFM2-ColBERT-350M", "params": 353_322_752,
                  "weight_bytes": 1_413_291_008, "dtype": "F32", "mode": "text", "loader": "pylate"},
    "BGE-M3": {"hf_id": "BAAI/bge-m3", "params": 567_754_752, "weight_bytes": 2_271_145_830,
               "dtype": "F32", "mode": "text", "loader": "sentence-transformers"},
    "Qwen3-0.6B": {"hf_id": "Qwen/Qwen3-Embedding-0.6B", "params": 595_776_512,
                   "weight_bytes": 1_191_553_024, "dtype": "BF16", "mode": "text", "loader": "sentence-transformers"},
    "Qwen3-8B": {"hf_id": "Qwen/Qwen3-Embedding-8B", "params": 7_567_295_488,
                 "weight_bytes": 15_134_590_976, "dtype": "BF16", "mode": "text", "loader": "sentence-transformers"},
    "Jina-v4 (text)": {"hf_id": "jinaai/jina-embeddings-v4", "params": 3_754_885_248,
                       "weight_bytes": 7_509_770_496, "dtype": "BF16", "mode": "text", "loader": "remote-code"},
    "Jina-v4 (visual)": {"hf_id": "jinaai/jina-embeddings-v4", "params": 3_754_885_248,
                         "weight_bytes": 7_509_770_496, "dtype": "BF16", "mode": "image", "loader": "remote-code"},
    "ColSmol-256M": {"hf_id": "vidore/colSmol-256M", "base_id": "vidore/ColSmolVLM-Instruct-256M-base",
                     "params": 228_173_504, "weight_bytes": 456_347_008 + 39_431_424, "dtype": "BF16",
                     "mode": "image", "loader": "colpali:ColIdefics3"},
    "ColModernVBERT": {"hf_id": "ModernVBERT/colmodernvbert", "base_id": "ModernVBERT/colmodernvbert-base",
                       "params": 252_100_736, "weight_bytes": 1_008_402_944 + 27_563_176, "dtype": "F32",
                       "mode": "image", "loader": "colpali:ColModernVBert"},
    "ColEmbed-1B": {"hf_id": "nvidia/llama-nemoretriever-colembed-1b-v1", "params": 2_416_976_384,
                    "weight_bytes": 4_833_952_768, "dtype": "BF16", "mode": "image", "loader": "remote-code"},
    "ColEmbed-3B": {"hf_id": "nvidia/llama-nemoretriever-colembed-3b-v1", "params": 4_405_458_432,
                    "weight_bytes": 8_810_916_864, "dtype": "BF16", "mode": "image", "loader": "remote-code"},
    "ColEmbed-3B-v2": {"hf_id": "nvidia/llama-nemotron-colembed-vl-3b-v2", "params": 4_405_458_432,
                       "weight_bytes": 8_810_916_864, "dtype": "BF16", "mode": "image", "loader": "remote-code"},
    "ColQwen2": {"hf_id": "vidore/colqwen2-v1.0", "base_id": "vidore/colqwen2-base", "params": 2_209_182_336,
                 "weight_bytes": 8_836_729_344 + 74_805_336, "dtype": "F32", "mode": "image", "loader": "colpali:ColQwen2"},
    "ColQwen2.5": {"hf_id": "vidore/colqwen2.5-v0.2", "base_id": "vidore/colqwen2.5-base", "params": 3_754_885_248,
                   "weight_bytes": 7_509_770_496 + 240_864_288, "dtype": "BF16", "mode": "image", "loader": "colpali:ColQwen2_5"},
    "ColPali": {"hf_id": "vidore/colpali-v1.3", "base_id": "vidore/colpaligemma-3b-pt-448-base", "params": 2_924_613_488,
                "weight_bytes": 5_849_226_976 + 79_674_360, "dtype": "BF16", "mode": "image", "loader": "colpali:ColPali"},
    "ColNomic-3B": {"hf_id": "nomic-ai/colnomic-embed-multimodal-3b", "base_id": "Qwen/Qwen2.5-VL-3B-Instruct",
                    "params": 3_754_622_976, "weight_bytes": 7_509_245_952 + 239_815_040, "dtype": "BF16",
                    "mode": "image", "loader": "colpali:ColQwen2_5"},
    "Nomic-3B": {"hf_id": "nomic-ai/nomic-embed-multimodal-3b", "base_id": "Qwen/Qwen2.5-VL-3B-Instruct",
                 "params": 3_754_622_976, "weight_bytes": 7_509_245_952 + 239_536_272, "dtype": "BF16",
                 "mode": "image", "loader": "colpali:BiQwen2_5"},
    "ColNomic-7B": {"hf_id": "nomic-ai/colnomic-embed-multimodal-7b", "base_id": "Qwen/Qwen2.5-VL-7B-Instruct",
                    "params": 8_292_166_656, "weight_bytes": 16_584_333_312 + 323_489_536, "dtype": "BF16",
                    "mode": "image", "loader": "colpali:ColQwen2_5"},
    "Nomic-7B": {"hf_id": "nomic-ai/nomic-embed-multimodal-7b", "base_id": "Qwen/Qwen2.5-VL-7B-Instruct",
                 "params": 8_292_166_656, "weight_bytes": 16_584_333_312 + 323_014_168, "dtype": "BF16",
                 "mode": "image", "loader": "colpali:BiQwen2_5"},
}

SIZE_SOURCE = ("Params and weight bytes from the Hugging Face checkpoints (safetensors metadata and "
               "file sizes; LoRA models = base + adapter), retrieved 2026-12-02.")
PROBE_FILE = "probe.json"
