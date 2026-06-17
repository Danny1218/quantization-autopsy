# The Quantization Autopsy: Which Capabilities Die First?

## TL;DR

Pending full evaluation.

## Setup

- Model: Qwen/Qwen2.5-3B-Instruct, GGUF via llama.cpp.
- Ladder: FP16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, Q2_K.
- Battery: 12 probes x 100 items, deterministically scored.
- Decoding: temperature 0, seed 42, frozen prompts.

## Results

### Death Order

Pending `results/death_order.csv`.

### Degradation Curves

Pending `results/plots/degradation_grid.png` and `results/plots/death_order_heatmap.png`.

### Fragility Index

Pending `results/fragility_index.csv`.

## Statistical Notes

Bootstrap 95% confidence intervals use 10,000 bootstrap resamples over item-level correctness. Any accuracy difference whose intervals overlap is treated as not significant and is not cited as a finding.

## Limitations

Pending final run.

## Practical Recommendations

Pending final run.
