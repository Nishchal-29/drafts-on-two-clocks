# Optimization history

17 chronological variants are available in `benchmark/milestones.py`. `results/public_milestones.csv` and `results/final_public_benchmark_20270101T101600257989Z.json` contain exact three-trial Burst/Pressure measurements (102/102 exact). See `f12_freeze_cleanup_plan.md` for the full medians and interpretation. Earlier F.12 qualification passed 25 workloads, 20 tie targets, three fixed stress trajectories and 96 timed trials. The independent final benchmark is descriptive, not a paired significance test.

- A: v0 -> v2, static KV and continuous batching.
- B: lean 256/512 chunks, prestaging, B+ fast and graph Q1.
- C: prefix cache and graph execution.
- D: local n-gram speculation gains Burst but worsens Pressure; D.4.3 cooldown reduces stalls.
- F.1: selective final logits. F.5S: canonical cold boundaries, required for tiny FP16 tie cases. F.6/F.7: prefill captures and batched prefix foundations, not uniformly faster.
- F.9: exact-shaped verification graphs and narrower Q1. F.10: grouped decode. F.11: folded native-KV GQA and large prefill graphs; prior A/A failure. F.12: closure of remaining eager calls on qualified public trajectories and compact graph inventory, qualified for freeze.

Parked F.0/F.2 projection fusion (negligible robust gain), F.3/F.3R hybrid packing (drift and critical-path recovery), F.4.1 separate packing (opportunity and gap constraints), F.4.2 packed prefill (numerical and latency problems), F.4.3 expansion (limited net gain), F.5 cold SDPA (drift), F.8 direct-slot execution (no net gain). Preserve negative evidence rather than claim monotonic speedup. Some shared helpers remain actively imported.

Measured historical F.12 vs serial: Burst TTFT -89.56%, makespan -85.77%, throughput 7.03x; Pressure TTFT -87.38%, makespan -83.65%, worst gap -82.35%, throughput 6.11x. F.12 vs D.4.3 Burst/Pressure makespan -23.96%/-25.14%. Final F.11 Pressure makespan is 1.87% lower than F.12; F.12's prior controlled qualification, complete known graph coverage and gap improvement support selection. F.12 allocator peaks lower than D.4.3 but device residency higher; see detailed plan.

Final integrated release: 216/216 exact requests over 18 public replays. The first integrated run had graph-bank retention across variants and excess reserved memory; isolated workers resolved that harness issue. The final isolated run gives 8.93x Burst primary speedup and 5.09x Pressure primary speedup versus its serial baseline. Eight of ten internal timing/memory checks passed; the two small cross-session TTFT deviations are explicitly scoped to this run by `results/f12_release_acceptance.json`, and the original diagnostic remains failed. The measured ablation wins some end-to-end metrics under different GPU conditions; verification counters show faster graphed verification. F.12 is frozen, all 17 milestone definitions are retained, and `results/f12_cleanup_receipt.json` records 148 archived files. There is no new optimization phase.
