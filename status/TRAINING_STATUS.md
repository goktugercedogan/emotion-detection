# Application training, test and offline inference complete — 19 December 2026

Full WavLM Large seed123 completed23 epochs with early stopping; Drive completed.json and application_training_complete.json were directly read. Best validation UAR0.7384295571816496, macro-F1 0.7314721805119301. All twelve approved full-data runs are complete. Full2026 and Partial123/2026 are omitted by the user-approved application scope, before consulting final test data.

Selection is locked to wavlm_frozen_wavlm-large_seed42 by validation UAR0.7449192030480255. Its814 held-out test examples measured accuracy0.8206388206388207, UAR0.8217690232642748 and macro-F1 0.8236929305398678. Full-set figures include rejected examples. Test coverage0.9176904176904177; accepted accuracy0.8540829986613119. Calibration temperature1.3386471457277793 and threshold0.4839439392089844 were fitted on the separate calibration split.

Stage08 completed; all12 comparator evaluations and detailed reports are saved. Offline CPU FP32 verification passed with12 original validation recordings, full socket connections forbidden, maximum probability tolerance0.05 and identical argmax required. Median7.6413s,95th percentile15.8188s on Colab CPU. Fixed probe audio was restored from saved original archives and SHA256-checked against the frozen manifest. OOD audit and final report QA completed. The final application ZIP was CRC-tested and SHA256-verified:6442dc625d4dec9888a6ea6c27c3d9a7f324b66938a0102c113c2cfc586ef7d5. It includes KULLANIM_TR.md and BASLAT_MAC.command. The Colab browser displayed the correct model, returned the expected missing-file prompt, and opened the measured report. The runtime later disconnected after all artifacts and resume evidence had been saved. Local Mac startup and microphone verification remain pending. Completed on host60d5f87cf09c, T4; Drive persistence and final stage-evidence hashes were checked. Dataset API403 was avoided by reusing the exact hash-verified frozen manifest and restored waveforms. The same cell13 continues serially after evaluation.

Final package: [wavlm_frozen_wavlm-large_seed42_application_6442dc625d4dec98.zip](https://drive.google.com/file/d/1SZ5tVy2ZeAYoKn3R2O-CqJxKyaV8k6jk/view). Drive status/application_delivery.json records the scores, omitted runs, file URL and browser checks. status/application_resume_evidence_refresh.json preserves the before/after report evidence. The native execution notebook now recognizes the delivery marker and prints the existing package instead of restarting completed training.

## Earlier session history

# T4 resume through full Large epoch 15 — 12 December 2026

The user supplied a connected Tesla T4 runtime on host `cc5124205022`. The same Colab execution notebook mounted Drive, verified a write/read probe, restored the recorded source and waveform cache, and resumed `wavlm_full_wavlm-large_seed42` from zero-based epoch 11. Real epoch12 batch1/2968 ran on T4. The serial cell13 remains the active orchestration; no stop signal was sent.

Epoch12 completed: validation UAR **70.4527%**, macro-F1 **69.1339%**. Epoch13 completed: UAR **71.2797%**, macro-F1 **70.3015%**. Epoch14 completed: UAR **71.7113%**, macro-F1 **70.7391%**. Epoch15 completed: UAR **70.7456%**, macro-F1 **69.7288%**. Each epoch printed its metrics after the durable checkpoint step and the next epoch began. The best remains epoch11 UAR **72.7530%**; four consecutive epochs failed to improve it, against patience seven. Last observed epoch16 progress was batch1301/2968; no later epoch completion was independently verified. Chrome extension access then failed; the Colab cell was not interrupted. Verify live runtime, Drive records and any later result before claiming additional progress. The held-out test remained untouched at the last observation.

## Earlier session history

# GPU quota interruption after full Large epoch 11 — 11 December 2026

The T4 runtime `4ad7cdd16719` disconnected at its maximum duration. The immediate reconnection attempt reported a Colab GPU usage limit. A new CPU runtime mounted the same Drive and independently read the full-data WavLM Large seed42 history: epoch 10 validation UAR 72.2918%, macro-F1 71.4477%; epoch 11 validation UAR **72.7530%**, macro-F1 **71.5317%**, accuracy 72.0034%. These are selection-validation results, not held-out test scores.

Epoch 11's immutable `last` record references SHA256 `db6b8bf975fbe6176f30e6be15bc9b70ef3a196d6ba137d00ba4da8fb947eb9e`, 3,792,438,624 bytes, zero-based checkpoint epoch 10, source `d432095fb31f90abcdc55f803e528f07c38b7985`. Its object size and full SHA256 were independently verified again on the CPU runtime. The interruption occurred after `last` committed and before the improved `best` record was written. Because history showed epoch11 UAR above epoch10, the verified epoch11 object was registered as an immutable `best_000011_...json` record and read back. The convenience `best.latest.json` and `progress.json` were updated and read back; progress now states `awaiting_gpu_quota`, epoch 11. The ended host lock was copied/read back to `status/retired_quota_lock_20261210T230833Z.json` and removed. Resume at epoch 12 with unchanged source/config when a GPU is allocated. Stage 07's other feasible fine-tuning repetitions and stage 08 final selection/test, reports/export/OOD/QA remain pending.

## Earlier session history

# New T4 resume and browser monitoring interruption — 11 December 2026

The user allocated a new Tesla T4 runtime on host `4ad7cdd16719`. Drive mounted and write/read verification passed. The previous host `c5ade0592dcc` lock was archived with readback at `status/retired_quota_lock_1796936657372172484.json` before removal. Immutable full Large seed42 checkpoint metadata showed seven completed epochs, latest last SHA256 `209880fcaf181b092dea4b3b5b0bebbe5c8c7b9e61810779693386763e83a3af`, 3,792,437,408 bytes, and best epoch4 SHA256 `e9bc6ee0ecc8032a315071d23e51deac4264f2e9e812548590c0d087b94d7278`. The verified resume driver restored the source/cache and reported `Resumed ... from epoch 7` before the first real epoch8 batch.

Epoch8 completed with selection-validation UAR70.4060%, macro-F1 69.1377%. Epoch9 completed with a new best UAR71.0600%, macro-F1 69.7618%. Epoch10 was running at minibatch1801/2968 at last observation. The unchanged orchestration cell13 remains intended to continue, then run the fine-tuning repetitions and stage08/finalization. Browser access then returned `Browser access requires the originating browser context`; no interrupt was sent. Later epochs and final-test status require fresh independent observation. These values are validation scores, not held-out test results.

## Earlier session history

# Overnight execution; browser monitoring interrupted — 10 December 2026

The actual T4 Colab cell10 remained running on host `c5ade0592dcc`. Full-data WavLM Large seed42 completed epochs4,5,6 with durable Drive checkpoint commits and started epoch7. Epoch4 selection-validation UAR69.3599%, macro-F1 68.0049% (new best); epoch5 UAR67.0793%, epoch6 UAR68.3126%. The epoch4 `last`/`best` immutable commits were directly read, 3,792,436,512bytes each, SHA256 `31495c7782ce21b904b136fe3d15479c286357eb169ad2d6479bb79ac003085e` and `e9bc6ee0ecc8032a315071d23e51deac4264f2e9e812548590c0d087b94d7278`. Epoch5 `last` was directly read: SHA256 `b1ee13d7ddc1c0e5c924d758f0a668b1794552d6ce3378dfd2eac040c4a2ef5c`, 3,792,436,832bytes. Epoch6 printed its metrics only after its verified checkpoint write and epoch7 started; its SHA was not separately copied to this human log. These are validation, not final-test metrics.

Last live observation of epoch7 was minibatch2301/2968. Immediately afterward browser access returned `Browser access requires the originating browser context. Open ChatGPT in the browser with the connected extension and try again.` No training interruption was sent; the already running Colab cell is intended to continue serially as long as the user's runtime stays connected and quota permits. Anything after this observation must be independently checked from Drive/Colab before claiming completed epochs or final results. The latest independently observed durable boundary is epoch6; final held-out test remained untouched at that observation.

## Earlier session history

# Resumed full Large from verified epoch3 — 10 December 2026

The user reconnected a Tesla T4 Colab runtime (`c5ade0592dcc`) and mounted the project Drive. The previous quota-terminated runtime (`5702807c8702`, PID387) was independently observed with no active session. Its stale execution lock was copied and read back at `status/retired_quota_lock_1796853194345873429.json` before removal. The new single coordinator lock records host `c5ade0592dcc`, PID1266, source `d432095fb31f90abcdc55f803e528f07c38b7985`. Drive write/read probe passed; the verified waveform cache was restored. The recorded source and all nine notebooks were read back. Actual training is running in cell10 of [the active Colab notebook](https://colab.research.google.com/drive/15lvB4bPs_cHJSMcwBM6WnCOLWEbntIfB).

Full-data WavLM Large seed42 has **three complete, durable epochs**. Epoch3 selection-validation UAR was **67.4353%**, macro-F1 **65.6928%**, accuracy **66.6387%**. Both epoch3 immutable checkpoint records have the expected source/identity and 3,792,436,192-byte objects: last SHA256 `1ca48caa80064c06d7903ec4a0f4cdc1cd594cf2c293445e64c6857e25255fd8`, best SHA256 `9aaebab6851052f5288827351e6e311fdba6a2ecfdb79c4fdbcac787be47c772`. The training loader reported `Resumed ... from epoch 3`; epoch4 first minibatch loss **0.6073274612426758**, exactly matching the cut-off run. Epoch4 is ongoing, not yet a durable epoch. GPU observed at about 6.3GB allocated. The final held-out test remains untouched.

The serial cell runs stage07, feasible partial/full seeds123 and2026, stage08 calibration/final test, then guarded reports/export/OOD/QA when prior stages complete. The ten completed full-data runs remain intact. Colab quota can end the runtime; only finished checkpoint commits count as completed epochs. No precise overnight completion guarantee is possible.

## Earlier session history

# Full Large epoch2 verified; epoch3 running — 9 December 2026

Full-data WavLM Large seed42 has2 verified epochs. Latest/best selection-validation UAR64.6127%, macro-F1 62.7644%, accuracy63.7049%; not final-test results. Epoch2 computation/validation took961.73seconds (16.03minutes), peak CUDA6335527424bytes,3 total safely skipped AMP overflow updates. Its verified-best interval from epoch1 was1551seconds (25.85minutes), including checkpoint I/O and bookkeeping. Training remains in progress; no full-mode completion is claimed.

Verified last SHA256:cdae1ccf336e0b6074ee39cd494fddee57693e1078cc4a2739a33560e54e2d59, at2026-12-08T21:36:05Z (00:36TRT on9December). Best SHA256:6d7f8d4354c62c8a4845a9e7f8ec4a536f5aaaa8cd7af1c97a032d0d0b8d81cd, at2026-12-08T21:41:16Z (00:41TRT). Immutable Drive journal:status/full_epoch2_verified_1796766212428881662.json. The next verified resume epoch is3. The live process already executed epoch3 batches; an interrupted partial epoch must replay from the saved boundary.

Colab now warns that daily free resources are nearly exhausted and runtimes will terminate soon. The GPU was still active at the latest observation. No reset or replacement training was launched. Ten full-data runs are completed:9 CNN/BiLSTM/frozen runs and partial Large seed42 (23epochs, best UAR69.6232%). Current full Large training, feasible fine-tuning repetitions, calibration/final tests, complete export/offline verification and Mac GUI checks remain unfinished. Final selection is unlocked and final test untouched.

Actual current execution remains cell7 of https://colab.research.google.com/drive/15lvB4bPs_cHJSMcwBM6WnCOLWEbntIfB on host5702807c8702; sampler PID15908. Canonical master0 is saved with verified cache restore, original-source pin and predeclared repetitions before testing. Scientific implementation remains d432095fb31f90abcdc55f803e528f07c38b7985. All74 files matched remote dceb0ce8722f6e4e81b1d7c6cb6fc9083c343c9b before this update.

A new validation-only progress report with PNG/SVG, raw per-run histories, CSV/JSON and Markdown was generated at reports/progress/snapshot_20261208T213546Z. Actual saved Drive folder: https://drive.google.com/drive/u/0/folders/1nZE1WH-MATHMEmkt360IKOJl4iSoGkYq . Its chart was opened and visually verified. Epoch2 was logged while checkpointing; its checkpoint has since been verified. Drive had86.84GB/400GB used, so storage was not blocked. Project folder: https://drive.google.com/drive/u/0/folders/14PpnjplFmXEF7KFieQ1mjMol7SEDXPfv .

## Earlier session history

# Full Large epoch1 verified; epoch2 running — 9 December 2026

Actual full-data WavLM Large seed42 has one completed epoch with both last/best checkpoint records verified. Validation UAR59.0452%, macro-F1 57.7632%, validation accuracy58.1727%; this is first-epoch model-selection validation, not a final-test result. The training forward/backward/validation portion took952.65seconds (15.9minutes). Checkpoint serialization, Drive transfer, hash and load verification add several minutes and are excluded from that CSV seconds column.315983327 parameters are trainable; peak CUDA allocation6335517184bytes. Two transient AMP overflows skipped unsafe updates and reduced the FP16 scale to16384; training continued.

Last checkpoint SHA256:261ace3a35eac74fa49cf8ab26e4cad4687cc3d0a504b53a688929dda6dc6e2d,3792435552bytes, verified2026-12-08T21:10:25Z (00:10TRT on9December). Best SHA256:8bf1b38daaedc0186fac50cfd1d9c691f690105557191cd7d9550af087b2a448, verified21:15:25Z (00:15TRT). Immutable Drive journal:status/full_epoch1_verified_1796764623634543435.json. The epoch2 first real batch ran with loss0.3908202350139618. The full-data run is not completed.

The corrected two-epoch full pilot finished at2026-12-08T20:47:05Z, verified real changes across backbone weights, and is now skipped by integrity checks. Partial Large remains completed23epochs, best UAR69.6232%; all nine baseline runs remain completed. Ten actual full-data runs are completed overall. Stage07 remains running. Final selection/calibration/test/export/GUI completion are pending; the held-out test has not been consulted.

Active actual T4 notebook: https://colab.research.google.com/drive/15lvB4bPs_cHJSMcwBM6WnCOLWEbntIfB, cell7, host5702807c8702. The controlled switch after the completed pilot is recorded in status/scheduling_boundary_1796762865860088519.json; its KeyboardInterrupt preserved completed partial/pilot work and released the old lock. No second training job was launched. Passive resource sampler PID15908 is active. Chrome access was briefly unavailable; after reconnect, the same training process was observed continuing without restart.

The canonical native master cell0 was saved and copied back exactly against analysis/colab_verified_resume.py (SHA256 b7479207dca6d041be4eeeb34f27855ae72f50ec4e204682555771fac049d473). It mounts/verifies Drive, restores the recorded implementation and checked waveform cache, resumes original training, runs feasible fine-tuning repetitions before final selection/test, and performs guarded finalization. Historical master finishing source was preserved exactly in analysis files, and duplicate finishing cells were converted to no-ops while retaining outputs. Current training source remains d432095fb31f90abcdc55f803e528f07c38b7985; no scientific settings changed. All74 tracked source files matched GitHub at523bfa687980f7ba2d300715704bb1a698b753b1 before this update.

Remaining: full seed42; feasible partial/full seeds123/2026; calibration and final tests; enhanced reports, portable export and offline checks; local Mac GUI verification. Colab estimated about50minutes allocation around00:04TRT, not guaranteed. Overall completion depends on early stopping and GPU access. Exactly nine source notebooks remain, and all code cells compile. Six cache integrity tests and the actual interruption process test passed in addition to the18 historical checks.

## Earlier session history

# Partial training completed; full pilot active — 8 December 2026

Partial WavLM Large seed42 completed23 full-data epochs at2026-12-08T20:28:11Z (23:28TRT), stopped by the declared patience7 rule. Best selection-validation UAR69.6232%, macro-F1 68.4673%, at epoch16. The saved best checkpoint is fc5765e3382c7f3b57fe8b6d10164d438fc1f6e711988b531cd685bc92d4fe6b; final last checkpoint3427c08784287822a57cf1f29eca928e049ec73d8faec1990878a5a703d6ffa4,1469990023bytes. Validation predictions and completed.json are durable. Ten actual full-data runs are now complete: nine baselines plus this partial seed42. Final test is untouched.

Corrected nonreentrant full Large pilot is running on the same actual T4/host5702807c8702. Epoch1 passed durable checkpoint validation,20.18seconds computation,6335248896bytes peak CUDA allocation,315983327 trainable parameters, no AMP overflow. Epoch2 is executing/checkpointing. This is a96-training-example feasibility run, not full-data model completion. Large checkpoint serialization/copy/readback takes minutes and dominates this pilot; full-data duration remains an estimate until measured.

Drive write/read probe passed; all8441 cached processed WAVs restored and individually verified. Current execution notebook cell6: https://colab.research.google.com/drive/15lvB4bPs_cHJSMcwBM6WnCOLWEbntIfB. Cell7 is saved as a controlled continuation to run feasible declared fine-tuning seeds123/2026 before stage08 selection/test, followed by the existing guarded reporting, offline export, OOD and QA. It has not started. Active experiment source remains d432095fb31f90abcdc55f803e528f07c38b7985; model/data/config identities are unchanged. A process test of the actual continuation block passed: interrupting its parent stopped both helper and child and released the helper lock.

Remaining: full-data full training; feasible fine-tuning repetitions; calibration and locked final tests; final reports and portable export/offline verification; local Mac GUI verification. Colab displayed about1h30m allocation around23:30TRT, not guaranteed. All73 tracked files matched GitHub blobs at677f4e4062fb952c8f04d086c3b3ca2e05aa6676 before this update.

## Earlier session history

# Active evening GPU resume — 8 December 2026

State: training. Fresh actual Tesla T4, host5702807c8702. Drive mount and write/read probe passed. All8441 processed WAVs restored from the verified immutable archive with per-file checks. The recorded source d432095fb31f90abcdc55f803e528f07c38b7985 and epoch20 checkpoint were verified before resuming. The first epoch21 loss exactly matched the morning interrupted run.

Epoch21 completed and its immutable checkpoint was verified at2026-12-08T20:12:20Z (23:12 TRT): aa08ac3695d5c82c7301f3d096c9a55ee7b509ee254eb2b63e6333f02562e55b,1469989447bytes. Validation UAR66.5075%; best remains69.6232% at epoch16. Epoch22 is executing. The mutable progress.json may lag; immutable checkpoint records are authoritative. All nine baseline runs remain complete; final test is untouched.

Execution notebook: https://colab.research.google.com/drive/15lvB4bPs_cHJSMcwBM6WnCOLWEbntIfB, appended cell6. Resume orchestration is preserved in analysis/colab_evening_resume_20261208.py. The original serial pipeline proceeds through partial/full work, then guarded evaluation/report/export. Feasible fine-tuning repetitions and Mac GUI verification remain separately unfinished. Passive real-resource sampling runs every30seconds; no idle bypass. Colab displayed an estimated1h40m of remaining allocation around23:11TRT, not a guarantee.

Exact source preservation audit: all70 tracked repository files matched GitHub blobs at5a086e11729e8194df427cc3f385b0745c650615 before this status update. The active training commit remains the earlier recorded source. No final result or export pass is claimed.

## Earlier session history

# Safe user-requested pause — 8 December 2026

State: paused_by_user. All GPU training workers stopped and the coordinator lock was released. The latest partial checkpoint was rehashed and loaded successfully, including model, optimizer, scheduler, FP16 scaler, RNG, history and feature statistics.20 full partial epochs are durable; resume epoch21. Best validation UAR69.6232% remains at epoch16. Partial epoch21 was interrupted and will replay from the saved boundary. This is an intentional pause, not a training failure.

Last checkpoint SHA256:17f8bfae7f871ccc1fac91000fbfad5e72cff237cd59ba722d5bde14fa67d50a. Immutable Drive pause record:status/user_pause_20261208_1796715516571624440.json; human-readable status/USER_PAUSE.md. The best model was also independently hashed successfully.

All nine CNN/BiLSTM/frozen WavLM baseline runs are complete. Intermediate validation results remain in reports/VALIDATION_PROGRESS_20261208.md. Partial/full completion, remaining feasible fine-tuning repetitions, calibration/final test, final portable reports/export and Mac GUI verification remain pending. Final test was not consulted.

All8441 processed WAVs were saved in an immutable1079664640-byte archive on Drive and restored into a separate fresh local directory; every file passed verification against the frozen manifest and per-file hashes. Archive SHA256:b383b41ad684a39e90c0f733964631159c608e84814afff90fe3e84a3789626f. Restore helper SHA256:a4886a9b239158bc5abe31ace0bfa40a381ab982091d58d55d5dc72e41b07d91 (Drive status/extra_scripts/processed_waveform_checkpoint_a4886a9b.py). This can shorten preparation on the next runtime. Six integrity/recovery negative-control tests passed.

Next session: allocate T4, mount Drive, restore the recorded training source d432095fb31f90abcdc55f803e528f07c38b7985, optionally run the verified processed waveform restore helper, then resume the original unchanged core_en experiment with RESUME=True. Native execution notebook:https://colab.research.google.com/drive/15lvB4bPs_cHJSMcwBM6WnCOLWEbntIfB. Canonical master remains saved. Do not run the finished baseline-only helper again unnecessarily; the pipeline verifies and skips completed models.

## Earlier session history

# Nine baseline training runs completed — 8 December 2026

State: returning to partial fine-tuning from verified epoch16. All three seeds42/123/2026 for CNN, BiLSTM and frozen WavLM Large completed with real full-data histories, validation predictions and durable checkpoints. Detailed intermediate validation table: reports/VALIDATION_PROGRESS_20261208.md and its CSV. These are not final-test results.

BiLSTM seed2026 completed15epochs (best UAR49.5796%); frozen WavLM seed2026 completed28epochs (best UAR73.7666%). The original serial pipeline resumes partial from epoch17, then the conditional full work and guarded final evaluation/report/export. Partial16best69.6232%, full feasibility/training, feasible fine-tuning repetitions, final calibration/test, portable reports/export and Mac GUI validation remain unfinished.

## Earlier session history

# Live checkpoint — 8 December 2026, after partial epoch16

State: training_declared_repetitions. Seven baseline training runs are complete. Partial WavLM has16 verified full-data epochs and a new best validation UAR69.6232%; it is intentionally paused at its verified boundary while shorter declared seed repetitions finish on the single T4. The interrupted partial epoch17 will replay from the saved optimizer/scheduler/scaler/RNG state. No training settings or data splits changed.

| Completed run | Epochs | Best validation UAR |
|---|---:|---:|
| CNN seed42 |15|37.63%|
| BiLSTM seed42 |16|50.49%|
| Frozen WavLM Large seed42 |39|74.49%|
| CNN seed123 |8|32.28%|
| BiLSTM seed123 |14|51.00%|
| Frozen WavLM Large seed123 |17|72.97%|
| CNN seed2026 |9|34.31%|

BiLSTM seed2026 is training; frozen WavLM seed2026 is next. The serial coordinator then restores the original partial/full pipeline and guarded finishing/report/export checks. Partial/full completion, feasible fine-tuning repetitions, calibration/final test, final reports, portable verification and Mac GUI verification remain. Final test has not been consulted.

Actual execution: https://colab.research.google.com/drive/15lvB4bPs_cHJSMcwBM6WnCOLWEbntIfB (cell4). The planned scheduling pause is documented in Drive status/scheduling_decision_20261208.json. Its expected KeyboardInterrupt in the previous cell is an intentional scheduling interruption, not checkpoint corruption or an OOM. New best/last object metadata and raw histories remain durable.

An intermediate real-data report was generated on Drive reports/progress/snapshot_20261208T064708Z, with actual validation curves PNG/SVG, source histories, CSV/JSON and Markdown. These are intermediate validation results, not final-test performance.

## Earlier restore and quota history

# Active resume — 8 December 2026

State: restoring_and_resuming on actual Tesla T4, host ffd21dd10ede. The GPU allocation was verified in the user's connected Colab session. The original experiment source d432095fb31f90abcdc55f803e528f07c38b7985 and the last partial checkpoint (12 completed epochs, SHA256 bfe78706e7b60b826a68cfbd69b509cb3d99cb736e86e51c138f3423caa3909d) were restored. The confirmed retired host03270f313c2a lock was archived with byte readback before removal.

Actual execution is in the already allocated runtime of [01_environment_and_repo.ipynb](https://colab.research.google.com/drive/15lvB4bPs_cHJSMcwBM6WnCOLWEbntIfB), appended cell2 running the same serial master orchestration. This avoids losing the only current GPU allocation. The canonical master remains saved at its original URL. New runtime audio/feature caches are rebuilding from frozen durable sources before epoch13. A launch is not a completed epoch.

Colab displayed approximately2hours10minutes availability at allocation; this is an estimate, not a guaranteed lease. Passive30s resource sampling is active (PID2721); no keepalive or idle bypass is used. Post-training report/export/verification source is saved in appended cell3 and guarded against unfinished training.

The seed42 CNN/BiLSTM/frozen runs and seed123 CNN remain completed. Partial/full, remaining repetitions, final calibration/test, report/export checks and local Mac GUI verification remain pending. The final test has not been consulted.

Today's orchestration source is preserved in analysis/colab_resume_20261208.py and verified by exact readback from GitHub. Durable per-session evidence: Drive status/resume_session_20261208.json, the runtime stage ledger, checkpoint object/commit records and reports/resource_history.csv.

## Historical quota checkpoint from 7 December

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
