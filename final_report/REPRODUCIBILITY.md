# Reproducibility

This package is designed to be regenerated from local artifacts without internet access. Raw generations and local GGUF model files are intentionally ignored by git, so a fresh machine must regenerate raw outputs from local model files before re-running analyses.

## Environment Assumptions

- Windows PowerShell.
- Python 3.12 virtual environment at `.venv/`.
- Dependencies installed from `requirements.txt`.
- `llama-cpp-python` installed with a working CPU or CUDA backend.
- Local GGUF files under `models/`.

## Required Local GGUF Models

- `models/qwen2.5-3b-instruct-fp16.gguf`
- `models/qwen2.5-3b-instruct-q4_k_m.gguf`
- `models/qwen2.5-3b-instruct-q3_k_m.gguf`
- `models/qwen2.5-3b-instruct-q2_k.gguf`
- `models/smollm2-1.7b-instruct-fp16.gguf`
- `models/smollm2-1.7b-instruct-q4_k_m.gguf`
- `models/smollm2-1.7b-instruct-q3_k_m.gguf`
- `models/smollm2-1.7b-instruct-q2_k.gguf`

## Commands

V1 audit from frozen v1 outputs:

```powershell
.\.venv\Scripts\python.exe src\run_audit.py
.\.venv\Scripts\python.exe src\validate_audit.py
```

V2 Qwen analysis from existing v2 raw outputs:

```powershell
.\.venv\Scripts\python.exe src\analyze_v2.py
.\.venv\Scripts\python.exe src\write_report_v2.py
.\.venv\Scripts\python.exe src\decide_next_phase.py
```

SmolLM2 transfer analysis from existing transfer raw outputs:

```powershell
.\.venv\Scripts\python.exe src\analyze_transfer.py --model-key smollm2_1_7b_instruct
.\.venv\Scripts\python.exe src\compare_transfer.py --model-key smollm2_1_7b_instruct
.\.venv\Scripts\python.exe src\write_transfer_report.py --model-key smollm2_1_7b_instruct
.\.venv\Scripts\python.exe src\decide_transfer_next_phase.py --model-key smollm2_1_7b_instruct
```

Final report generation and claim checking:

```powershell
.\.venv\Scripts\python.exe src\write_final_report.py
.\.venv\Scripts\python.exe src\check_final_report_claims.py
```

To regenerate raw outputs locally, follow the README sections for v1, v2 calibration/sweep, and transfer calibration/sweep. Do not commit raw JSONL generations or model files.
