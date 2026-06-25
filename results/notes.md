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
- GGUF ladder built for `qwen2.5-3b-instruct`: FP16 merged from the official 2-part GGUF, then Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, and Q2_K quantized from the merged FP16 source.
- CLI sanity loads passed for all 7 GGUFs with `llama-completion.exe`.
- Python wrapper smoke passed at Q4_K_M with 8192 context and chat template: `What is 2+2?` -> `4`.
- Generation smoke passed: `char_manipulation__q4_k_m.jsonl` has 100 lines. Accuracy is 11/100, which must be interpreted against the FP16 run before calling it a finding.
- Loglik smoke initially failed because llama-cpp-python's `echo=True, logprobs=1` path materialized an `n_ctx x vocab` matrix and hit a 4.64 GiB allocation. The wrapper now computes target-token logprobs directly from `llm.scores`, with loglik probes run at 512 context.
- Loglik smoke passed after the fix: `winogrande__q4_k_m.jsonl` has 100 lines and scores 70/100.
- `exact_match_int` now compares the final integer in a response rather than the first integer, so explanatory arithmetic/count responses are not automatically failed because they repeat input numbers.
- FP16 arithmetic smoke under the corrected scorer is still only 12/100. This may be an uninformative floor probe for the 3B fallback model and must be flagged after the full sweep if the final FP16 row remains below 10-12%.
- Needle-haystack was regenerated after the first full sweep attempt because the original high-context bucket exceeded the 8,192-token context window. The repaired bucket tops out below the context limit while preserving the intended 2k/4k/~8k-token structure.
- Full evaluation completed: 84 raw result files, each with 100 JSON lines, for 8,400 scored items.
- Analysis completed with `python -m src.analyze`, producing `summary.csv`, `death_order.csv`, `fragility_index.csv`, and four PNG plots under `results/plots/`.
- Final report completed in `results/REPORT.md`.

## Sweep Timing

Successful per-quant wall-clock times from `src.run_sweep` on the RTX 4060 Laptop GPU:

| quant | seconds | minutes |
|---|---:|---:|
| fp16 | 1124.7 | 18.74 |
| q8_0 | 684.7 | 11.41 |
| q6_k | 693.4 | 11.56 |
| q5_k_m | 663.5 | 11.06 |
| q4_k_m | 658.2 | 10.97 |
| q3_k_m | 685.0 | 11.42 |
| q2_k | 844.7 | 14.08 |

Total successful sweep time: 89.24 minutes.

## Calibration Notes

- FP16 HumanEval pass@1 is 75/100, above the project's 0.5 harness sanity threshold.
- FP16 needle-haystack is 100/100 with a zero-width bootstrap CI. It is therefore a ceiling probe for this 3B model and is flagged as uninformative for early degradation, though it does detect the Q2_K break.
- FP16 arithmetic is 12/100 and FP16 character manipulation is 16/100. These probes are difficult for the 3B fallback model, so their absolute baselines should be interpreted cautiously.
- The kill criterion of six or more FP16 ceiling/floor probes was not met.

## Final Headline

Arithmetic is the earliest significant collapse, dying at Q4_K_M. Code generation, needle retrieval, EN-DE translation, and trivia recall first die at Q2_K. Seven probes survive through Q2_K under the conservative non-overlapping-CI death rule.
