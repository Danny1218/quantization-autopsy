from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
PROBES_DIR = ROOT_DIR / "probes"
RESULTS_DIR = ROOT_DIR / "results"
RAW_RESULTS_DIR = RESULTS_DIR / "raw"
PLOTS_DIR = RESULTS_DIR / "plots"
V2_PROBES_DIR = ROOT_DIR / "probes_v2_calibrated"
RESULTS_V2_DIR = ROOT_DIR / "results_v2"
RAW_RESULTS_V2_DIR = RESULTS_V2_DIR / "raw"
PLOTS_V2_DIR = RESULTS_V2_DIR / "plots"

QUANT_LEVELS = ["fp16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]
LLAMA_QUANT_TYPES = {
    "q8_0": "Q8_0",
    "q6_k": "Q6_K",
    "q5_k_m": "Q5_K_M",
    "q4_k_m": "Q4_K_M",
    "q3_k_m": "Q3_K_M",
    "q2_k": "Q2_K",
}
BITS_PER_WEIGHT = {
    "fp16": 16.0,
    "q8_0": 8.5,
    "q6_k": 6.56,
    "q5_k_m": 5.69,
    "q4_k_m": 4.85,
    "q3_k_m": 3.91,
    "q2_k": 3.35,
}

# This workspace machine has an RTX 4060 Laptop GPU with 8 GB VRAM and about
# 39 GB free on C:, below the 7B requirements in the project plan. Use the
# smaller model for all phases and keep the 7B identifiers available for users
# with larger hardware.
MODEL_NAME = "qwen2.5-3b-instruct"
MODEL_REPOS = {
    "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct-GGUF",
    "qwen2.5-3b-instruct": "Qwen/Qwen2.5-3B-Instruct-GGUF",
}
HF_MODEL_REPOS = {
    "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-3b-instruct": "Qwen/Qwen2.5-3B-Instruct",
}

SEED = 42
N_ITEMS_PER_PROBE = 100
CTX_SIZE = 8192
LOGLIK_CTX_SIZE = 512
DEFAULT_N_GPU_LAYERS = -1

LOGLIK_PROBES = {"logical_deduction", "winogrande", "blimp_grammar", "mmlu_subset"}

PROBE_NAMES = [
    "arithmetic",
    "trivia_recall",
    "multihop",
    "code_humaneval",
    "instruction_format",
    "logical_deduction",
    "winogrande",
    "blimp_grammar",
    "needle_haystack",
    "char_manipulation",
    "translation_ende",
    "mmlu_subset",
]

V2_PROBE_NAMES = [
    "arithmetic_easy",
    "arithmetic_multistep",
    "char_reverse",
    "char_count",
    "translation_ende_alias",
    "trivia_alias_checked",
    "needle_depth_stress",
    "instruction_format_strict",
    "code_humaneval",
    "blimp_grammar",
]

EXPERIMENT_PATHS = {
    "v1": {
        "probes_dir": PROBES_DIR,
        "results_dir": RESULTS_DIR,
        "raw_dir": RAW_RESULTS_DIR,
        "plots_dir": PLOTS_DIR,
        "probe_names": PROBE_NAMES,
    },
    "v2": {
        "probes_dir": V2_PROBES_DIR,
        "results_dir": RESULTS_V2_DIR,
        "raw_dir": RAW_RESULTS_V2_DIR,
        "plots_dir": PLOTS_V2_DIR,
        "probe_names": V2_PROBE_NAMES,
    },
}


def experiment_paths(
    experiment: str = "v1",
    *,
    probes_dir: Path | None = None,
    results_dir: Path | None = None,
    raw_dir: Path | None = None,
) -> dict:
    if experiment not in EXPERIMENT_PATHS:
        raise ValueError(f"unknown experiment {experiment!r}")
    base = dict(EXPERIMENT_PATHS[experiment])
    if probes_dir is not None:
        base["probes_dir"] = probes_dir
    if results_dir is not None:
        base["results_dir"] = results_dir
        base["plots_dir"] = results_dir / "plots"
        if raw_dir is None:
            base["raw_dir"] = results_dir / "raw"
    if raw_dir is not None:
        base["raw_dir"] = raw_dir
    return base


def model_path(quant: str, model_name: str = MODEL_NAME) -> Path:
    if quant not in QUANT_LEVELS:
        raise ValueError(f"unknown quant level {quant!r}")
    return MODELS_DIR / f"{model_name}-{quant}.gguf"
