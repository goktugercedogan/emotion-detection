# Actual checkpoint — 7 December 2026

State: **awaiting_gpu_quota**. Colab refused GPU allocation because its usage limit was reached. The current runtime is CPU-only for audit, never training. Final test has not been consulted; selection is not locked.

| Full-data run | Completed epochs | Best selection UAR | State |
|---|---:|---:|---|
| CNN seed42 |15|37.63%|completed|
| BiLSTM seed42 |16|50.49%|completed|
| WavLM Large frozen seed42 |39|74.49%|completed|
| CNN seed123 |8|32.28%|completed|
| BiLSTM seed123 |11|51.00%|checkpointed, resume epoch12|
| WavLM Large partial seed42 |12|67.23%|checkpointed, resume epoch13|

The actual partial checkpoint was SHA256-verified and loaded on the new CPU runtime. Its object is `runs/wavlm_partial_wavlm-large_seed42/checkpoints/objects/bfe78706e7b60b826a68cfbd69b509cb3d99cb736e86e51c138f3423caa3909d.pt`. Optimizer, scheduler, FP16 scaler, RNG and epoch history are preserved. The latest progress.json was one epoch behind; the verified checkpoint is authoritative. BiLSTM seed123 last.pt SHA256:1398460e8f878e21bde22d2635ac1742aeabcb60e5673b2f90fab1dd0e1f6cdc.

Measured partial epoch median (last3):363.52 seconds, about6.1 minutes. Partial remaining GPU time is approximately45minutes–4hours depending on early stopping, excluding unavailable-GPU wait. Full-tuning pilot, seed repetitions, calibration/test, reports, portable export and local Mac GUI verification remain; no reliable overall finish time is available before the full-tuning pilot and quota recovery.

Active source: `d432095fb31f90abcdc55f803e528f07c38b7985`, preserved in Drive `environment/source.bundle`. Manifest:8441 valid English examples, train5936, selection1193, calibration498, test814. No verified speaker split leakage. Immutable checkpoint object/commit records preserve the previous verified state; historical migration evidence remains on Drive. All18 local automated checks passed before this checkpoint.

Master: https://colab.research.google.com/drive/1mY1ftF37CkrSyCcsk59tdlIY0_mM44-h

Resume settings: T4, PROFILE=core_en, RESUME=True, RUN_FROM_STAGE=01, seeds42/123/2026, unchanged config. Restore the recorded source from the Drive bundle. Old active_run.json belongs to retired host03270f313c2a; the audit ran on new hostca40bf96e0fb. Preserve and explicitly archive the stale lock only after confirming the former runtime is stopped. Never silently delete it. Restore local data/cache from durable originals. Verify the first resumed step and checkpoint.

Drive status/gpu_quota_block.json records the actual verified objects, timings and resource block. The old running ledger represents the interrupted process, not an active GPU job. No paid resource purchase or automatic future wake-up has been configured.

The user explicitly approved main containing only the title README, then the project on branch gpt/ser-english-colab-20261206. Both now exist remotely. The GitHub integration still refuses writes, so source synchronization used the signed-in Chrome editor. All59 non-status source files, including all nine notebooks and the audited resume cell, were verified against local Git blob hashes at remote commit f67dea3cbe86b54089e353895e6d55dac6e6ab58. These final two status files are committed afterward and checked separately. Native eight stage notebooks plus master are saved. The cleaned master was saved successfully and its CPU guard executed with the expected awaiting_gpu_quota message. Source Python and every master code cell passed syntax checks; prior18 behavioral checks remain recorded. Actual CSV/JSON progress, validation curves (PNG/SVG), Markdown and HTML were generated from real epoch histories on Drive reports/progress.
