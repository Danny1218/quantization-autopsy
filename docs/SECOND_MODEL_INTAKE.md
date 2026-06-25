# Second Model Intake

The primary v2 run is frozen under `results_v2/`. A transfer run needs a second small instruct model family with local GGUF files before any evidence can be produced.

## Registry Entry

Add the second-family model to `models/model_registry.local.json`. The `models/` directory is ignored by git, so this file can point at local model files without committing machine-specific paths.

Required fields:

| field | meaning |
| --- | --- |
| `display_name` | Human-readable model name for reports. |
| `family` | Model family name, different from Qwen2.5. |
| `size_label` | Approximate size, such as `3B` or `4B`. |
| `gguf_prefix` | Filename prefix before `-{quant}.gguf`. |
| `models_dir` | Directory containing GGUF files; relative paths are resolved from the repo root. |
| `quant_levels` | Must include `fp16`, `q4_k_m`, `q3_k_m`, and `q2_k` for the targeted transfer run. |
| `notes` | Any local provenance, conversion, or quantization notes. |

Example:

```json
{
  "YOUR_SECOND_MODEL": {
    "display_name": "Second Family 3B Instruct",
    "family": "SecondFamily",
    "size_label": "3B",
    "gguf_prefix": "second-family-3b-instruct",
    "models_dir": "models",
    "quant_levels": ["fp16", "q4_k_m", "q3_k_m", "q2_k"],
    "notes": "Local GGUF ladder for cross-model transfer validation."
  }
}
```

## Expected Filenames

For the example above, the transfer pipeline expects:

```text
models/second-family-3b-instruct-fp16.gguf
models/second-family-3b-instruct-q4_k_m.gguf
models/second-family-3b-instruct-q3_k_m.gguf
models/second-family-3b-instruct-q2_k.gguf
```

The exact prefix can differ, but every targeted quant level must share the same prefix pattern.

## Hardware Cautions

- FP16 3B-class GGUF files can be around 6-8 GB on disk and may not fit entirely in 8 GB VRAM with long contexts.
- `q4_k_m`, `q3_k_m`, and `q2_k` are smaller, but long-context probes can still be slow.
- If FP16 does not fit with full GPU offload, pass a lower `--ngl` value to `calibrate_transfer.py`.
- Do not run the Q4/Q3/Q2 transfer sweep until FP16 calibration reports at least five usable default headline probes.

## Dry-Run Commands

After adding the registry entry, verify local paths without loading a model:

```powershell
.\.venv\Scripts\python.exe src\model_registry.py --model-key YOUR_SECOND_MODEL
.\.venv\Scripts\python.exe src\run_transfer_targeted.py --model-key YOUR_SECOND_MODEL --dry-run
```

The dry-run should print selected probes, selected quant levels, expected GGUF paths, present/missing model status, and the output directory under `results_transfer/YOUR_SECOND_MODEL/`.

To discover local GGUF ladders before writing a registry entry:

```powershell
.\.venv\Scripts\python.exe src\discover_gguf_ladders.py --root models
.\.venv\Scripts\python.exe src\discover_gguf_ladders.py --root models --registry-template
```

Known registry prefixes, including the frozen Qwen primary model, are skipped by default. Use narrow roots first. Broad directories such as a whole user profile can take a long time to scan.

## Calibration Command

Run FP16 calibration only:

```powershell
.\.venv\Scripts\python.exe src\calibrate_transfer.py --model-key YOUR_SECOND_MODEL
```

Inspect:

```powershell
type results_transfer\YOUR_SECOND_MODEL\calibration_fp16.csv
```

If the script prints `DO_NOT_RUN_TRANSFER_SWEEP_YET`, write up the calibration failure instead of running lower quants.

## Targeted Sweep After Calibration Passes

```powershell
.\.venv\Scripts\python.exe src\run_transfer_targeted.py --model-key YOUR_SECOND_MODEL --quant q4_k_m
.\.venv\Scripts\python.exe src\run_transfer_targeted.py --model-key YOUR_SECOND_MODEL --quant q3_k_m
.\.venv\Scripts\python.exe src\run_transfer_targeted.py --model-key YOUR_SECOND_MODEL --quant q2_k
.\.venv\Scripts\python.exe src\analyze_transfer.py --model-key YOUR_SECOND_MODEL
.\.venv\Scripts\python.exe src\compare_transfer.py --model-key YOUR_SECOND_MODEL
.\.venv\Scripts\python.exe src\write_transfer_report.py --model-key YOUR_SECOND_MODEL
.\.venv\Scripts\python.exe src\decide_transfer_next_phase.py --model-key YOUR_SECOND_MODEL
```
