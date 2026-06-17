# Notes

## Hardware

- Date checked: 2026-06-16.
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU.
- VRAM: 8,188 MiB total, about 114 MiB in use at the initial check.
- CUDA driver report: CUDA 13.0, NVIDIA driver 581.80.
- Disk: about 39 GB free on `C:` at the initial check.

The original 7B plan requires a 12-24 GB GPU and at least 80 GB free disk. This run therefore uses `Qwen/Qwen2.5-3B-Instruct-GGUF` for all phases. This is a hardware-driven deviation, not a mid-experiment probe/model choice.

## Environment

- Python 3.12 venv was created.
- Core packages were installed successfully.
- `llama-cpp-python` CUDA wheel `0.3.29` was downloaded from the abetlen `cu124` release and installed successfully.
- Import check passed: `from llama_cpp import Llama`.
- llama.cpp release: `b9672`, published 2026-06-16.
- llama.cpp Windows CUDA 12.4 binaries and matching CUDA runtime DLLs were downloaded and extracted into `tools/llama.cpp`.
- `tools/llama.cpp/llama-quantize.exe --help` prints usage text and the allowed quantization table. The process returns exit code 1 for help, but there is no missing-DLL failure.
- `tools/llama.cpp-src` contains `convert_hf_to_gguf.py` and `requirements/requirements-convert_hf_to_gguf.txt`. The shallow checkout reported unrelated long-path failures under the web UI tree, but the required conversion files exist.
- Conversion-script requirements were installed. This adjusted several environment pins to llama.cpp converter-compatible versions; `requirements.txt` was regenerated from the venv and the local llama wheel line was replaced with the direct wheel URL.

## Completion Status

- Source scaffold exists for config, probe construction, model wrapper, scorers, sandbox execution, evaluation, and analysis.
- Embedded probe builders validated locally: arithmetic, instruction_format, needle_haystack, char_manipulation, translation_ende.
- Frozen probe JSONL files were generated on 2026-06-17 with `python -m src.build_probes`.
- Probe checkpoint passed: 12 JSONL files, 100 lines each, 1,200 items total, valid JSON, scorer names present, and valid loglik answer indices.
- GGUF models and quantization ladder have not yet been built.
- Evaluation, analysis, and final report are pending.
