# Results Index

- `results/REPORT.md` - Original v1 pilot report.
- `results/REPORT_v1_AUDIT.md` - V1 audit report with paired degradation and calibration review.
- `results/audit/paired_significance.csv` - V1 audit paired item-level significance table.
- `results/audit/death_persistence.csv` - V1 audit death/persistence table.
- `results_v2/REPORT_v2_TARGETED.md` - Frozen calibrated Qwen2.5-3B v2 targeted report.
- `results_v2/paired_significance.csv` - Qwen v2 paired item-level significance source for headline counts.
- `results_v2/calibration_report.csv` - Qwen v2 FP16 baseline calibration report.
- `results_v2/fragility_index.csv` - Qwen v2 probe fragility ranking.
- `results_v2/plots/v2_paired_net_loss_heatmap.png` - Qwen v2 paired net-loss heatmap.
- `results_transfer/smollm2_1_7b_instruct/REPORT_TRANSFER.md` - SmolLM2 transfer report.
- `results_transfer/smollm2_1_7b_instruct/paired_significance.csv` - SmolLM2 paired significance source for headline counts.
- `results_transfer/smollm2_1_7b_instruct/calibration_report.csv` - SmolLM2 FP16 transfer calibration report.
- `results_transfer/smollm2_1_7b_instruct/fragility_index.csv` - SmolLM2 transfer fragility ranking.
- `results_transfer/comparison/smollm2_1_7b_instruct/REPORT_TRANSFER_COMPARISON.md` - Cross-model comparison report.
- `results_transfer/comparison/smollm2_1_7b_instruct/transfer_comparison.csv` - Shared-probe comparison and Q2-only status source.
- `results_transfer/comparison/smollm2_1_7b_instruct/degradation_cell_comparison.csv` - Side-by-side degradation counts by quant.
- `results_transfer/comparison/smollm2_1_7b_instruct/fragility_rank_comparison.csv` - Cross-model fragility rank comparison.
- `final_report/PUBLIC_SUMMARY.md` - Public/blog-style summary of the final result.
- `final_report/CLAIMS_AND_CAVEATS.md` - Supported and unsupported claim table.
- `final_report/CLAIM_CHECK.csv` - Final public-report claim verification table.

Final figures generated from CSVs:

- `final_report/figures/qwen_v2_paired_degradation_counts.png`
- `final_report/figures/smollm2_paired_degradation_counts.png`
- `final_report/figures/degradation_count_comparison.png`
- `final_report/figures/first_paired_degradation_by_shared_probe.png`
- `final_report/figures/fragility_rank_comparison.png`
