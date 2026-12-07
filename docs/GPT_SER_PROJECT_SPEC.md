# GPT SER Project Specification

Version: 1.0 — 6 December 2026

## 1. Purpose, scope, and execution trigger

This is a comprehensive implementation and actual training assignment for GPT in ChatGPT Work. It replaces `CLAUDE_PROJE_GUNCELLEME_VE_EGITIM (1).md` and implements the approved English-only Google Colab plan from “Proje Eğitim Planı”. This specification is a future execution contract, not evidence that training, repository changes, notebooks, or browser access already exist.

**When the user later uploads this specification to Work and asks you to execute it, perform the work: inspect the repository, implement the pipeline, create/open/save/run the notebooks in the user's already-open Chrome Colab tab through the connected browser, train the models, evaluate them, export the artifacts, and integrate the selected model with the existing local GUI. Do not stop after supplying code, notebook links, a plan, or a smoke test.** During the present specification-writing task, deliver only this Markdown file; do not start training or modify the repository.

Repository: <https://github.com/goktugercedogan/emotion-detection.git>

Recognize **perceived emotion in English speech from audio alone**. Do not add transcription, text sentiment, video, diagnosis, or claims to measure a person's true internal emotional state. Preserve the six-class order everywhere:

```text
neutral, happy, sad, angry, fearful, disgust
```

English-only applies to all active datasets, manifests, preparation, training, evaluation, inference scope, and documentation of supported speech. This document and new technical artifacts are in English. Remove German datasets and pipelines from the active project: EmoDB, German SEWA, VAM, FAU Aibo, and Thorsten Emotional; remove active bilingual profiles, German evaluation tasks, and GUI claims of German support. Preserve historical German code/results as clearly marked legacy archives rather than deleting user work. No German audio may enter the new training or test manifests. Do not promise automatic language detection or rejection of every non-English input.

## 2. Autonomous Work operation and permission boundaries

The user intends to upload this file and wait for real results. Within the execution request, proceed through ordinary implementation, notebook creation, saving, execution, debugging, checkpointing, evaluation, and artifact preparation without repeatedly asking for routine confirmation. Resolve normal engineering choices using this specification and measured validation results.

1. Discover the browser tools actually available in the current Work session. Connect to the user's existing Chrome session and identify the already-open Colab tab by visible title/URL. Inspect its current notebook and execution state before acting. Do not overwrite an unrelated notebook, terminate an unrelated training job, close user tabs, or assume access merely because Chrome is open.
2. Reuse the open Colab session when appropriate. Create dedicated project notebooks in the user's Drive and open them through this connected browser. Use the actual Colab UI or an explicitly supported connected notebook interface to upload/open/save/run them. Confirm save status and record real notebook URLs. Do not invent tab IDs, browser capabilities, saved files, execution output, or access to an unavailable extension.
3. Creating valid notebooks programmatically is acceptable. Source-of-truth training functions belong in repository Python modules. Deliver the notebooks into Colab, save them, execute them there, and inspect real outputs; local notebook generation alone is not execution.
4. Handle normal runtime connection prompts and select T4 through permitted UI. Google sign-in, two-factor authentication, Drive OAuth consent, account permissions, institutional dataset signatures, and unavailable authorization require the user's own action. Never request passwords, collect authentication cookies, bypass access controls, sign forms, or send messages on the user's behalf.
5. If browser tools are absent or cannot attach, report the exact missing connection and the smallest user action needed. Continue independent code/notebook preparation. Do not silently replace browser-controlled execution with “please run these cells yourself” and call the task complete. If browser access is essential and unavailable, retain a blocked execution status.
6. Do not buy GPU credits, upgrade Colab, enable paid cloud services, or assume unlimited quota. No keep-alive tricks, automated clicking to evade idle limits, or quota evasion. Runtime duration and GPU availability must be observed, not guaranteed.
7. Never claim to monitor after Work has stopped or disconnected. While active, inspect progress at bounded intervals, resolve failures, and continue sequentially. Before a required stop, persist the state and exact resume action. A launched but unfinished job is `running`, not `completed`.
8. Keep private data, credentials, raw dataset audio, large checkpoints, and signed access documents out of Git. Do not merge, force-push, rewrite history, publish a release, expose a GUI publicly, or deploy services without separate authorization. Save local commits/branch snapshots; if authenticated push to a separate branch is authorized, record the actual pushed commit. Otherwise retain a downloadable patch or bundle and state that remote synchronization remains pending.

## 3. Repository inspection, preservation, and branch

Find the appropriate existing clone, or clone the stated repository into a dedicated project directory. Read applicable `AGENTS.md` instructions. Inspect remote, current commit, branches, dirty files, existing models, results, datasets, and notebook structure. Create a **separate branch**, for example `gpt/ser-english-colab-YYYYMMDD`, without resetting user changes. If a dirty working tree prevents isolation, use a new worktree/clone and preserve a patch of relevant changes. Never use destructive reset/clean or overwrite unrelated work.

The earlier document referenced commit `c678a8009c461e593533e63010e11adafdd1876e`. This is historical context, not proof of the current checkout. Record the actual baseline and implementation commits. Revalidate every historical finding against current code.

Inspect these files or their current equivalents before editing:

| Area | Files and questions |
|---|---|
| Setup | `README.md`, `requirements.txt`, `run_all.sh`: environment and backbone defaults |
| Data | `src/prepare_data.py`, `src/common.py`, `src/make_splits.py`, `src/experiments.py`: labels, folds, speaker identity, metadata overwrites |
| WavLM | `src/convert_wavlm.py`, `src/ssl_extract.py`, `src/ssl_heads.py`, `src/finetune_ssl.py`: backbone identity, caching, masking, memory, trainable layers |
| Baselines | `src/baseline_lstm.py`, `src/augment.py`: existing baseline and augmentation switches |
| Inference | `src/train_demo_model.py`, `src/emotion_recognizer.py`: demo split, normalization, training/inference consistency |
| GUI | `ui/server.py`, `ui/static/js/pages/demo.js`, `ui/static/js/live.js`, `src/app_gradio.py`: reuse the existing interface/API |
| Results | `results/`, `models/demo_wavlm_wls_common6.json`: retain historical provenance |

Historical issues to verify and fix where still present: demo validation presented without an independent test; mismatched silence trimming at training/inference; only five of six RAVDESS folds evaluated; inconsistent backbone defaults; implicit CPU fallback; costly full frame caches; multiple full-RAM feature copies; no speech-presence gate; uncalibrated softmax presented as confidence; inconsistent microphone/server duration limits; augmentation applied despite a disabled flag; metadata regenerated from incomplete raw downloads. Document confirmed findings and resolutions; do not describe historical observations as freshly verified facts.

Use new versioned directories, such as `configs/english_colab/`, `data/manifests/english_v1/`, `notebooks/colab/`, and `runs/english_v1/`. Do not overwrite legacy metadata, splits, models, or result tables.

## 4. Execution environment and storage

Train on **Google Colab with one NVIDIA T4**, using PyTorch CUDA and **FP16 automatic mixed precision** with gradient scaling where required. T4's nominal memory is approximately 16 GB; record the actual device and free memory. Do not assume BF16 support, unlimited runtime, persistent `/content`, or that a selected GPU was actually allocated. Require CUDA for training and check a real forward/backward pass; do not silently train on the user's laptop or CPU.

Use Colab's compatible Python/runtime instead of forcing the old external-machine Python version. Check PyTorch/torchaudio compatibility, Transformers, librosa, soundfile, NumPy, SciPy, pandas, scikit-learn, matplotlib/seaborn, PyYAML, and notebook execution dependencies. Add VAD and UMAP dependencies only if used. Avoid unnecessary replacement of a working CUDA stack. Record Python, CUDA, driver, GPU, package versions, `pip check`, source commit, and installation steps in a tested environment lock/report. Separate the lightweight local inference environment from the Colab training environment.

Example logical paths, resolved from configuration rather than hardcoded into model code:

```text
PROJECT_ROOT       /content/emotion-detection
LOCAL_DATA_ROOT    /content/ser_data
LOCAL_CACHE_ROOT   /content/ser_cache
DRIVE_ROOT         /content/drive/MyDrive/GPT_SER_PROJECT
DRIVE_ROOT/notebooks/
DRIVE_ROOT/data_archives/
DRIVE_ROOT/manifests/
DRIVE_ROOT/feature_shards/
DRIVE_ROOT/runs/<run_id>/
DRIVE_ROOT/exports/
DRIVE_ROOT/status/
```

Verify Drive mount, write/read persistence, free space, and the actual project folder before long jobs. Store dataset archives and durable manifests on Drive; extract working WAVs to Colab local disk and train there to avoid many small Drive reads. Copy only verified completed feature shards to Drive. Estimate storage for raw data, extracted audio, caches, backbone, and multiple checkpoints before downloading. Use bounded DataLoaders, shard/memmap access, and streaming statistics; do not concatenate the entire corpus into RAM. Never silently delete original data to recover space.

Persist repository changes independently of `/content`: authorized remote branch, Drive source snapshot plus commit/patch, or both. Restoration must work after a fresh runtime.

## 5. English data profiles, access, and labels

Use official sources and verify current terms, versions, download mechanisms, and actual local counts **at execution time**. The counts below are planning context from the approved plan, not a promise of current availability or post-filter training size.

| Dataset | Role and planned scope | Official source |
|---|---|---|
| CREMA-D | Core acted speech; approximately 7,442 recordings / 91 actors; six target classes | <https://github.com/CheyneyComputerScience/CREMA-D> |
| RAVDESS speech | Core acted speech; 1,440 speech recordings / 24 actors; approximately 1,056 after six-class filtering | <https://zenodo.org/records/1188976> |
| TESS | Supplementary English; approximately 2,800 recordings / 2 speakers; exclude surprise | <https://tspace.library.utoronto.ca/handle/1807/24487> |
| SAVEE | Supplementary English; approximately 480 recordings / 4 speakers; exclude surprise | <http://kahlan.eps.surrey.ac.uk/savee/> |
| ESD English | Access-dependent supplementary data; approximately 17,500 recordings / 10 English speakers before filtering; only neutral/happy/sad/angry fit | <https://github.com/HLTSingapore/Emotional-Speech-Data> |
| MSP-Podcast | Access-dependent natural English expansion; old plan references v2.0, 264,705 turns; preserve official splits | <https://www.lab-msp.com/MSP/MSP-Podcast.html> |
| IEMOCAP | Access-dependent separate four-class session benchmark | <https://sail.usc.edu/iemocap/> |
| MSP-IMPROV | Access-dependent four-class/session benchmark or controlled expansion | <https://www.lab-msp.com/MSP/MSP-Improv.html> |

Profiles:

- `core_en`: CREMA-D + RAVDESS speech. Required primary comparison on all eligible accessible records, after audit.
- `extended_en`: `core_en` plus accessible TESS/SAVEE, with source-balanced sampling and explicit low-speaker limitations. Evaluate their contribution; do not force every corpus into every split.
- `natural_en`: selected accessible English data plus MSP-Podcast if legitimately available. If unavailable, label this profile `awaiting_access`; finish accessible profiles without pretending natural speech was used.
- `research_en`: ESD English contribution and separate IEMOCAP/MSP-IMPROV benchmarks when access/resources permit. These must not prevent the required baseline deliverables.

The approved plan's 12,162 raw and approximately 11,318 six-class recordings for CREMA-D/RAVDESS/TESS/SAVEE are only reconciliation expectations. Publish downloaded, valid, excluded, deduplicated, and split counts instead of asserting these totals. TESS's two speakers and SAVEE's four speakers cannot support arbitrary four-way speaker-independent partitions. Keep such sources train-only or use a clearly separate group protocol; disclose any source restricted to training.

MEAD, CMU-MOSEI, and Expresso from the old document are deferred English research possibilities, not mandatory downloads in the T4 core plan. Do not mix multi-label, dimensional, or expressive-style labels into the six-class task. No ASR corpus becomes labeled emotion data without appropriate annotations.

Create `data_sources.yaml` with official URL, version/revision, license and terms URL, access status (`available`, `awaiting_access`, `blocked`, `not_selected`), local path, checksums, actual counts, chosen role, and exclusion reason. Record access restrictions and attribution. Repository code licenses do not automatically license audio. Do not redistribute restricted audio in a model export or Git repository.

Acquisition requirements:

- CREMA-D: retrieve actual `AudioWAV` content through Git LFS or an official documented distribution. Reject LFS pointer files. Keep intended filename labels separate from audio-perceived listener labels; any perceived-label experiment needs a versioned policy and real audio-only votes.
- RAVDESS: use `Audio_Speech_Actors_01-24.zip`; exclude song/video. Verify the provider's current checksum. The old document records MD5 `bc696df654c87fed845eb13823edef8a`; treat a discrepancy as an audit issue, not permission to ignore integrity.
- TESS/SAVEE: inspect real filename/metadata conventions, speaker identifiers, licensing, and counts. Validate parsers against actual examples, including surprise exclusions.
- ESD: select only documented English speaker IDs, confirm language in metadata, and respect its data access requirements. Exclude surprise; do not download/use the other language in the new pipeline.
- MSP/IEMOCAP/MSP-IMPROV: use authorized distributions, preserve official protocol metadata, and request only the specific missing user access step. No unverified mirrors or hidden-test score fabrication.

Canonical mapping: NEU/neutral → neutral; HAP/happiness/joy → happy; SAD/sadness → sad; ANG/anger → angry; FEA/fear → fearful; DIS/disgust → disgust. Validate corpus-specific semantics rather than blindly matching substrings. Exclude calm, boredom, surprise, contempt, other, and frustration from the main task. Only the declared IEMOCAP four-class protocol may merge excitement into happy; never automatically map frustration to angry. Preserve original labels, annotation uncertainty, intended/perceived labels, and label-policy version. Do not invent vote distributions from a scalar confidence.

## 6. Manifest, leakage prevention, and scientific protocol

Required manifest fields (null is acceptable when genuinely unavailable):

```text
sample_id, corpus, corpus_version, language, speaker_id, group_id,
session_id, source_recording_id, source_path, channel, start_s, end_s,
sample_rate, duration_s, original_label, canonical_label, label_policy,
annotation_confidence, intended_label, perceived_label, split, fold,
source_sha256, canonical_pcm_sha256, duplicate_group_id,
exclusion_reason, license_id, preprocessing_version
```

Namespace speaker IDs by corpus; reconcile known shared identities across corpora. Audit exact file hashes, canonical decoded PCM duplicates, and suspicious near-duplicates. Keep duplicates, augmentations, all windows of an utterance, and linked recording/session groups in a single partition. Unknown speaker identities are a documented limitation, not permission for random file-level splitting.

For core data without official splits, target **70% training / 15% model-selection validation / 5% calibration / 10% final test**, by speaker/group. Ratios are targets subordinate to speaker independence and class support. This explicitly separates calibration from selection and resolves the incomplete ratio illustration in the earlier plan. Freeze and checksum the actual manifests before experiments. Use the same split IDs across CNN, BiLSTM, and WavLM. Additional data must never introduce any held-out speaker or duplicate into training.

Preserve official MSP Train/Dev/Test partitions. Split Dev by group into selection and calibration only where feasible; record official speaker overlap/unknown-identity limitations rather than claiming stronger independence. Report Test1/Test2 separately if supplied; hidden Test3 labels remain unavailable. IEMOCAP/MSP-IMPROV use declared session-held-out protocols and their own four-class tables. Never compare four-class scores directly with six-class scores.

Select architecture, hyperparameters, early stopping, pooling, augmentation, and final model on selection validation only. Fit temperature and rejection thresholds on calibration only. Lock choices before final test. Do not search on the test set or choose the best seed by test performance. Evaluate all declared comparator models after their settings are frozen; distinguish comparator evaluation from final model selection.

Primary selection metric: core six-class validation UAR; secondary macro-F1, then lower validation loss as a declared tie-breaker. For an expansion experiment, a predeclared equal-corpus UAR can be added, with exact included corpora/class coverage. Missing classes must be visible as N/A and support counts, not silently counted as successful zero-error classes. Report pooled and per-corpus metrics separately. Three seeds are planned: **42, 123, 2026**. Complete seed 42 for all mandatory models first, then repeat comparable feasible models. Resource-blocked repetitions must be identified; a single seed is not a completed three-seed comparison.

## 7. Shared audio processing and feature analysis

Implement one versioned `AudioProcessor` used by preparation, evaluation, CLI, and GUI. Dataset adapters determine channel semantics: ordinary stereo may be mixed to mono, but separate-speaker channels must not be mixed together. Decode safely, validate finite values, duration, clipping, corruption, and silence; resample to **16 kHz mono**. Use a tested VAD, for example a pinned Silero VAD version, to find speech boundaries with margin. Retain internal pauses and audit low-energy sad speech for over-trimming. VAD is not an infallible music/noise or language classifier.

Use a maximum **8-second training window** initially. For long utterances, use deterministic evaluation windows and a declared duration-weighted logit aggregation at utterance level. Random training crops must be reproducible and recorded. Do not silently keep only the first part of every recording. All windows remain with their source group. Inherited utterance labels on windows are weak labels; report this. Evaluate utterances, not artificially inflated independent windows.

Use model-appropriate waveform normalization consistently; compute feature scaling statistics from train only. Never fit normalization on validation/calibration/test. Save statistics and preprocessing version with the model. Cache keys include audio/manifest hash, backbone/revision, layer/pooling selection, label/preprocessing config, and subset scope. A 200-sample smoke cache must never masquerade as full-corpus features.

Produce real, labeled audio-processing figures: waveform, STFT magnitude/dB spectrogram, 128-band Log-Mel, 40-coefficient MFCC, pitch with voiced/unvoiced handling, RMS energy, and zero-crossing rate. Save window/hop/FFT/frequency/pitch configuration. Illustrate several emotions using permitted records and consistent axes/scales. Do not interpret corpus-dependent loudness or pitch as a universal causal signature of emotion.

Augmentation is train-only: modest noise, gain, room response, optional speed changes (initially ±10%), and explicitly controlled SpecAugment. Listen/check that augmentation does not destroy labels. Keep evaluation noise sources separate from augmentation sources. Do not cache one clean frozen embedding and claim waveform augmentation was applied during head training; cache identified augmented views or run the backbone online. Record augmentation-disabled controls.

## 8. Models, backbone integrity, and feasible T4 training

Train fresh heads on the new split. Never initialize a benchmark head from the old demo if it may have seen current test speakers.

| Model | Input and required implementation |
|---|---|
| CNN | Log-Mel time-frequency input; compact convolution blocks, normalization/dropout, masked or length-aware pooling, six-class head |
| BiLSTM | MFCC sequence; explicit padding lengths/packed sequences or masks, bidirectional recurrent layers, masked pooling, six-class head |
| WavLM frozen | Verified WavLM Large backbone in eval/no-gradient mode; mask-aware per-layer mean/std pooling, trainable Weighted Layer Sum (WLS), MLP head |
| WavLM partial | Waveform forward; unfreeze last two transformer blocks initially plus head; test actual gradients and list trainable parameters |
| WavLM full | Conditional feasibility experiment; genuine end-to-end training of all declared backbone layers and head, with verified gradients |

For frozen WavLM, retain the old mean/std + WLS + MLP design where correct. Determine hidden-state count and dimension from the loaded config, not a hardcoded 25-layer assumption. WLS uses learned normalized layer weights; publish them. Pooling excludes padding. Store compact pooled per-layer shards; do not default to full frame caches of every layer. Train-only feature statistics must be reusable at inference.

The old document states that the legacy demo head depends on the original converted backbone, not an interchangeable model ID. Inspect `src/convert_wavlm.py` and the head metadata. Historical source:

<https://huggingface.co/s3prl/converted_ckpts/resolve/main/wavlm_large.pt>

Historical source SHA-256:

```text
6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f
```

Verify actual download/conversion keys, numerical checks, weights/config hashes, and revision. Use the correct legacy backbone only for legacy compatibility tests. A newly trained model may use a pinned, verified Microsoft WavLM release; it needs a new head/cache/statistics. **WavLM Base Plus is an explicit fallback**, not a silent substitute: <https://huggingface.co/microsoft/wavlm-base-plus>. Name backbone variants separately in every table and bundle. Unknown pretrained emotion-specific data overlap invalidates an unqualified fair benchmark claim.

Starting recipe, adjustable on validation and resource measurements:

| Setting | Initial value |
|---|---|
| Precision/device | CUDA FP16 AMP; numerically sensitive reductions/loss in FP32 as appropriate |
| Optimizer/loss | AdamW / cross-entropy; class weighting or source-balanced sampling justified from train counts |
| Effective batch | 32; choose measured microbatch and accumulate gradients |
| Head LR | 1e-3 frozen; consider 1e-4 for fine-tuning |
| Backbone LR | 1e-5 initially for partial/full |
| Weight decay / clipping | 0.01 / norm 1.0 initially |
| Epoch cap / patience | 50 / 7; monitor validation UAR, save best and last |
| Seeds | 42, 123, 2026 |
| Fine-tune memory | Gradient checkpointing where supported, duration bucketing, bounded workers |

Record scheduler/warmup and full configuration. Use a measured pilot to estimate throughput, epoch duration, peak VRAM/RAM, storage, and total planned GPU time. Smoke tests use 50–200 train samples and separate run IDs; overfit a tiny train subset to verify backward/learning. After passing, use **all eligible training records in the selected profile** (`limit: null`), not a permanently reduced pilot. Runtime limits justify checkpointed sessions or clearly reported unavailable experiments, not silent data deletion.

Feasibility ladder:

1. Complete CNN, BiLSTM, and WavLM frozen on the accessible core data.
2. Test partial Large on a bounded training pilot; tune microbatch, accumulation, bucketing, and checkpointing. Continue real partial training when stable.
3. Test full Large only after measuring memory and time. If it fails, record OOM/nonfinite/throughput evidence, recover safely, and try reasonable memory adjustments. Do not loop indefinitely on the same failing setup.
4. If Large partial/full remains infeasible on the allocated T4/runtime, test Base Plus frozen/partial/full as feasible with a fresh head and separate experiment identity. A full Base Plus result does not count as full Large.
5. Log attempted configs, failure traces, resource measurements, and resume path. Mark modes `not_feasible_on_current_runtime`, `awaiting_gpu_quota`, or `blocked` as appropriate. Never claim an unexecuted mode was trained. Partial/full modes are conditional; frozen plus baseline success must remain deliverable.

Partial/full training must run the differentiable waveform→backbone→pooling→head graph. Cached frozen pooled features cannot train the backbone. Verify `requires_grad`, parameter counts, gradients, and changed weights; any intentionally frozen backbone components must be disclosed and the mode named accurately. Fine-tuning is not guaranteed to improve scores; the validated winner may be frozen.

Use controlled ablations as feasible: augmentation on/off, source balancing, WLS versus simple pooling, supplemental data contribution, and partial versus frozen. Change one causal factor at a time when attributing a gain. Do not compare a legacy eight-class score to a new six-class score as an improvement.

## 9. Eight notebooks and one master execution path

Create **exactly eight stage notebooks** under `notebooks/colab/`, plus a ninth, lightweight master orchestrator. The master is additional to the promised eight, not a replacement for one of them.

| File | Responsibilities and exit evidence |
|---|---|
| `01_environment_and_repo.ipynb` | Drive/GPU checks, branch/source restoration, dependencies, environment report, manifest of notebook URLs |
| `02_data_acquisition_and_audit.ipynb` | Authorized downloads, English filtering, adapters, hashes, deduplication, immutable group splits, audit report |
| `03_audio_features_and_eda.ipynb` | Shared preprocessing, real EDA/feature figures, train-only scalers, resumable frozen feature shards as needed |
| `04_train_cnn.ipynb` | Smoke then full CNN runs, checkpoints, histories, validation selection |
| `05_train_bilstm.ipynb` | Smoke then full BiLSTM runs on the same split, histories and checkpoints |
| `06_train_wavlm_frozen.ipynb` | Backbone integrity, complete frozen extraction/head training, WLS weights, full run evidence |
| `07_train_wavlm_finetuning.ipynb` | Resource pilots, real partial/full modes where feasible, Base Plus fallback and explicit mode statuses |
| `08_evaluation_calibration_and_gui_export.ipynb` | Validation-based model selection, calibration, locked test evaluation, metrics/figures/report, export and GUI handoff evidence |
| `00_master_execution.ipynb` | Ordered orchestration of stages 01–08, progress ledger, safe resume, final artifact index |

Each stage must run independently after a common bootstrap: mount Drive, restore/check source commit, load config and ledger, verify prerequisites, and recreate ephemeral local data/cache if needed. Do not depend on variables left in another notebook's kernel. Separate setup, configuration, work, and verification cells. Save `.ipynb` files both in source snapshots and Drive; save executed notebooks/logs with the corresponding run. Verify critical saves by reopening or reading the durable copy. Avoid huge embedded audio or output blobs that make notebooks unusable.

**Master orchestration contract:** implement a shared Python stage runner and a machine-readable dependency graph. The master invokes stages serially in one Colab runtime using those same modules, or executes stage notebooks sequentially using a tested `nbclient`/equivalent mechanism with explicit paths, parameters, logs, and no undocumented shared-kernel assumptions. Prefer the shared stage runner for long jobs; save corresponding stage execution evidence and notebook outputs. No attempt to orchestrate eight independent tabs with simultaneous training jobs on one GPU. Browser automation opens/saves the notebooks and runs/monitors the master; inspect failed stage notebooks when debugging. Do not claim opening a Colab link executes its notebook.

Provide master configuration controls `PROFILE`, `SEEDS`, `RESUME`, `RUN_FROM_STAGE`, `TRAINING_MODES`, and `DRIVE_ROOT`. Defaults run mandatory core training and feasible fine-tuning, not `smoke_only`. On Run all, execute the graph in order without requiring manual copying between notebooks. Authentication or runtime restarts may still require an unavoidable user action; record and continue after it. Avoid automatic package restarts in the middle of unsaved training.

Maintain `execution_state.json` with stage/run/seed IDs, state, source/config/manifest hashes, durable outputs, timestamps, last verified checkpoint, errors, and next action. Stage states: `pending`, `running`, `completed`, `failed`, `blocked`, `skipped_with_reason`. Only skip completed compatible stages after checking their artifact existence/checksums. A changed config/split/backbone invalidates dependent outputs. Use a single-run lock with explicit stale-lock recovery to prevent duplicate Run all jobs. Propagate nonzero exit status and stop dependent stages on failure; independent work may continue. Write completion markers only after durable outputs pass validation.

At execution time, record the actual Colab/Drive URLs for all eight notebooks and the master in `NOTEBOOK_INDEX.md`. Placeholder URLs are not deliverables.

## 10. Durable checkpoints and runtime recovery

Save at least every epoch and at bounded step/time intervals during long epochs, initially every 10–15 minutes as measured overhead permits. Keep best, last, and one prior known-good checkpoint per active run. Persist extraction shard completion after each verified shard. Distinguish inference weights from a complete resumable training checkpoint.

Checkpoint contents:

```text
model and head weights; backbone identity/revision/hash; trainable scope;
optimizer; scheduler; AMP GradScaler; epoch and global/optimizer step;
best validation score; early-stopping counter; history;
Python/NumPy/CPU/CUDA RNG states; sampler/data-order state;
config; seed; class order; preprocessing/scaler parameters;
manifest/split/cache hashes; source commit; environment metadata
```

Write a local temporary file, flush/close, copy to a temporary Drive target, validate size/hash and a load check, then promote it and update a durable checkpoint index. Do not assume mounted Drive offers fully transactional POSIX renames. Keep the previous verified version until the new version is confirmed. Corrupt/incomplete checkpoints are excluded from resume selection. Persist logs and ledger frequently enough that a dead `/content` runtime does not erase the audit trail.

Resume must restore a matching configuration and dataset identity, scaler/optimizer/scheduler and progress, not just load weights and restart learning rates. Save only at safe gradient-accumulation boundaries, or preserve accumulated gradients explicitly. If exact mid-epoch DataLoader/sampler recovery is unsupported, restart that epoch from its verified boundary, disclose duplicated work, and never claim bitwise continuation. Test a controlled interrupt/restart before the main long run; compare resumed behavior and artifact compatibility.

After disconnect: reconnect through permitted browser controls, verify T4 allocation, mount Drive, restore the implementation commit and environment, stage local audio/cache, run the master in resume mode, and verify the first resumed step. Do not rerun successful downloads/extraction/training unnecessarily. If quota is unavailable, persist an `awaiting_gpu_quota` report with last completed epoch, completed seeds/models, pending jobs, exact notebook URL, and resume settings. No promise of an automatic future wake-up unless an actual supported mechanism is configured with user authorization.

## 11. Metrics, calibration, uncertainty, and statistical reporting

Save utterance-level predictions with sample/group IDs, true labels, logits, uncalibrated/calibrated probabilities, predicted labels, quality flags, and abstention decisions. All metrics must be reproducible from these files and the frozen split. Preserve privacy/license limits in public reports.

Required metrics for each executed comparator and per corpus where supported:

- Accuracy (also called WAR when appropriately defined), UAR/balanced accuracy, macro-F1, weighted-F1, per-class precision/recall/F1/support, raw and row-normalized confusion matrices.
- One-vs-rest ROC-AUC and average precision/PR-AUC, per class and clearly defined macro/micro summaries. Use probabilities/scores, not hard predicted labels. Missing positives/negatives imply N/A; publish coverage and averaging policy.
- NLL, multiclass Brier score with its exact normalization, ECE with binning definition, and reliability diagrams before/after calibration.
- Coverage and selective risk/accuracy/UAR for abstention, plus full-set metrics and rejected/error counts. Do not hide hard cases by reporting accepted-only performance as overall accuracy.
- Mean, standard deviation, and individual seed results for completed repeated runs. Use 95% confidence intervals via speaker/session-cluster bootstrap; do not count correlated windows as independent samples. Where meaningful, use paired group bootstrap for model differences. Record resampling seed/count and small-group limitations.
- GPU time, peak allocated/reserved VRAM, peak RAM where measurable, throughput, checkpoint/cache size, and measured local inference p50/p95 latency over a declared sample set.

Select the final model from validation, freeze it, then fit scalar temperature on the separate calibration partition. Reference method: <https://proceedings.mlr.press/v70/guo17a.html>. A positive scalar temperature does not change argmax rankings; do not present it as an accuracy gain. Choose probability/margin/entropy rejection thresholds using calibration/validation, never final test. Without sufficient calibration data, state the limitation and label scores as uncalibrated rather than inventing confidence.

No speech should return `No speech detected` before emotion classification. Insufficient speech or uncertain output should return an appropriate `Insufficient speech` or `Uncertain` state. Initial speech-duration thresholds (roughly one second, recommending 3–8 seconds to the user) are hypotheses to validate. Measure false accepts on silence, noise, music, short/corrupt/clipped recordings, and domain-shift examples. VAD and confidence alone do not guarantee out-of-domain detection. Report weaknesses honestly.

## 12. Required visualizations and report

Generate charts from **real data and actual training logs**, display them in Colab, and save at least PNG plus underlying CSV/JSON to Drive. Save vector versions where useful. Include titles, units, label order, split, corpus/profile, model/backbone, seed, and sample counts. Do not use synthetic illustrative curves as measured results.

| Category | Required plots |
|---|---|
| Dataset audit | Counts by corpus/class/split; speaker/session counts; duration histograms; exclusions/duplicate summary; imbalance tables |
| Audio processing | Waveform, STFT, Log-Mel, MFCC, pitch, RMS, ZCR for representative permitted English samples |
| Learning | Train/validation loss, accuracy, UAR, macro-F1 by epoch; learning rate; best epoch and early-stop marker |
| Classification | Raw/normalized confusion matrices; per-class precision/recall/F1/support; ROC and PR curves |
| Comparison | CNN/BiLSTM/WavLM frozen/actually executed fine-tune scores with seed/error bars; per-corpus comparison; resource-performance tradeoff |
| Representation | t-SNE or UMAP of a fixed declared embedding sample, colored by emotion and separately by corpus; WLS layer weights |
| Reliability | Before/after temperature reliability plots; confidence/entropy distributions; coverage-risk curves; quality failure summary |
| Resources | Epoch/run times, throughput, peak VRAM and measured memory history where available; checkpoint/resume events |

Fit visualization-only projections separately from model selection; record sample selection and projection seed. Do not infer classifier quality from attractive t-SNE clusters. Report undefined/skipped plots with reasons; do not draw ROC curves for unsupported classes. Embedding subsampling for plotting is permitted and must not reduce the training set.

Produce `RESULTS_REPORT.md` and a portable HTML results page with linked real figures, tables, configuration/protocol, dataset access status, comparisons, calibration, failure examples, resource measurements, limitations, and reproduction/resume instructions. The GUI's Project Results page should read these actual artifacts. A worse fine-tuned result and an infeasible full mode are valid findings, not reasons to fabricate an improvement.

## 13. Existing local GUI and portable export

Reuse the repository's current local GUI and API, adapting it instead of introducing an unrelated frontend. Keep the existing presentation available through a separate presentation/results route. The main page should have English-speech scope, audio upload, microphone recording initiated by the user, a player/duration, one Analyze action, progress/error states, predicted emotion or abstention state, optional other scores, and a Project Results link. Preserve the established UI language unless there is a reason to change it; remove bilingual speech-support claims.

Use the same preprocessing and class order as training. Load a specific exported model ID/checksum, not whichever folder is newest. Bundle architecture configuration, weights, backbone/config or a validated offline-compatible reference/package, feature normalization, label map, calibration/rejection parameters, VAD assets where permitted, preprocessing version, source commit, and checksums. Verify operation without a runtime download if claiming offline presentation readiness. Keep restricted audio out of the bundle.

Run the GUI locally on `127.0.0.1` (reuse the current port, historically 8765). No public tunnel is required. Training remains on Colab; the laptop is used only for source work and bounded inference/GUI checks. If WavLM Large is too heavy locally, measure and offer an explicitly named feasible trained alternative; do not substitute a different model while displaying the winner's metrics. GPU FP16 training does not imply CPU FP16 inference: export/test a supported CPU FP32 mode and optional supported Apple acceleration after correctness checks.

Validate upload→analysis→result, microphone permission rejection, bad/short/no-speech inputs, long-recording window policy, stale-result clearing, error/retry, cancellation/response ordering, and concurrent-request limits. Enforce file/decoded-duration limits and explain them before upload. Default to no persistent user recording storage. Show uncalibrated outputs as model scores; calibrated probabilities are still not a guarantee of correctness.

If the Work session cannot access the user's local GUI machine, complete and verify the export and integration code as far as accessible, provide the exact local launcher and remaining check, and mark local GUI verification pending. A Colab loopback address is not proof that the user's laptop GUI works.

## 14. Implementation interface and verification

Reuse suitable existing modules. If missing, implement a coherent CLI/stage runner for doctor, download, prepare, audit, features, train, calibrate, evaluate, report, export, and serve. Names below are **proposed interfaces to implement and test, not commands asserted to exist now**:

```text
python -m ser.doctor --config configs/english_colab/core_en.yaml
python -m ser.pipeline --stage 02 --config configs/english_colab/core_en.yaml --resume
python -m ser.pipeline --all --config configs/english_colab/core_en.yaml --resume
python -m ser.train --config configs/english_colab/cnn.yaml --seed 42 --resume
python -m ser.train --config configs/english_colab/bilstm.yaml --seed 42 --resume
python -m ser.train --config configs/english_colab/wavlm_frozen.yaml --seed 42 --resume
python -m ser.train --config configs/english_colab/wavlm_partial.yaml --seed 42 --resume
python -m ser.train --config configs/english_colab/wavlm_full.yaml --seed 42 --resume
python -m ser.evaluate --run <verified_run_id> --split test
python -m ser.serve --bundle <verified_export_path> --host 127.0.0.1
```

Replace placeholders in actual status reports with real paths. Validate `--help`, config parsing, run identity, explicit resume semantics, and useful failure exit codes before claiming the interface is ready. Provide configs for smoke, core/extended/natural profiles, each mandatory model, and feasible fine-tune variants. Keep sample limits null for full training and explicit for smoke. Set `languages: [en]`; forbid non-English active manifest rows. Record selected/required versus access-dependent sources without silently changing a named profile.

Meaningful required checks:

1. Real metadata examples validate dataset filename/label/speaker/channel parsers, English-only selection, missing labels, and LFS pointer detection.
2. Train/validation/calibration/test speaker/session/duplicate intersections are empty wherever independence is claimed; official protocol exceptions are explicitly reported.
3. Shared preprocessing produces equivalent model input in training and GUI; scalers fit train only; invalid cache hashes are rejected.
4. Tiny-train-set learning, finite FP16 loss/gradients, correct frozen/partial/full parameter updates, and safe OOM recovery are demonstrated.
5. Save/load/resume survives a controlled interruption, checks integrity, restores training state, and refuses incompatible artifacts.
6. Metrics independently recompute from predictions; class order, absent classes, confidence intervals, and utterance aggregation are correct.
7. The master can resume in a fresh runtime without hidden cross-notebook variables and without duplicate jobs.
8. Exported model produces numerically consistent predictions within a documented tolerance; the accessible local GUI is tested, or its exact verification gap is reported.

## 15. Deliverables and evidence layout

Deliver real paths/URLs and an artifact index, not an empty directory tree:

```text
NOTEBOOK_INDEX.md                 eight notebooks + master, actual Colab/Drive URLs
REPO_CHANGELOG.md                 branch, commits, changes, preserved legacy work
data_sources.yaml                 source/version/license/access status
manifests/                        versioned records, splits, exclusions, audit
environment/                      runtime details, tested lock/setup, source snapshot
runs/<run_id>/config.yaml
runs/<run_id>/environment.json
runs/<run_id>/history.csv
runs/<run_id>/checkpoints/         best, last, previous known-good, integrity index
runs/<run_id>/predictions/         validation/calibration/test as appropriate
runs/<run_id>/metrics/             JSON/CSV, per-class/corpus/seed and intervals
runs/<run_id>/figures/             real PNG and underlying chart data
reports/RESULTS_REPORT.md
reports/index.html
exports/<model_id>/                portable validated model/GUI assets and checksums
status/execution_state.json
status/TRAINING_STATUS.md
status/RESUME_GUIDE.md
```

`TRAINING_STATUS.md` must state actual completed models/profiles/seeds/epochs, best checkpoint, last verified Drive write, measured GPU resources/time, remaining work, failed attempts, dataset permissions, notebook URLs, exact resume action, and local GUI status. Update it after milestones and before stopping. Keep an experiment registry with planned versus executed modes; a config file is not a trained model. Provide one local GUI launcher/reproduction guide and a restoration guide for a new Colab runtime. Share compact result summaries and important blockers while working; avoid claiming completion based solely on saved code.

## 16. Completion and blocked criteria

**Core training complete** requires all of the following:

- Verified English-only, versioned, leakage-audited accessible core data; reproducible split and label policy.
- Eight real saved stage notebooks plus the master; actual Colab execution evidence and successful resume test.
- Actual full eligible-data CNN, BiLSTM, and WavLM frozen training completed at least for seed 42, with best/last durable checkpoints, histories, predictions, independent test metrics, and real figures.
- Feasibility assessment and documented attempts/decisions for partial/full WavLM; feasible modes are actually trained, infeasible ones explicitly named with evidence.
- Calibration/uncertainty evaluation or an explicitly identified data blocker; no manufactured calibrated confidence.
- A selected validated export, real results report, source preservation, branch/source snapshot, and exact reproduction/resume instructions.

**Overall complete** additionally requires the planned three-seed comparisons for feasible mandatory models, all mandatory reports/checks, and verified integration with the existing local GUI. Optional access-dependent corpora or demonstrably infeasible Large full fine-tuning do not block the core deliverable; they remain visible as unavailable/not feasible. Do not label the overall work complete while a required seed, core model, report, or local verification is pending. Distinguish `core_complete_with_limitations` from `complete`.

**Blocked** means an explicit dependency prevents a specific remaining task: absent browser connection, Google authorization, unavailable GPU quota, inaccessible required source, insufficient durable storage, or a reproducible technical failure after reasonable fixes. Record the affected stage, evidence, attempts, preserved work, exact user action or resource needed, and resume command/URL. Continue unaffected work. Do not use “blocked” simply because training is long, implementation is unfinished, or another result did not improve. A bounded session ending during a recoverable job is a checkpointed handoff, not successful completion. If core data cannot be acquired lawfully, do not invent a replacement corpus under the same profile name.

No target accuracy is promised. Report negative results, missing experiments, access limitations, finite Colab resources, and local inference constraints plainly. Success means real reproducible training and honest scientific evaluation, with the existing GUI using the actual exported model.

## 17. Start order when execution is requested

1. Inspect the connected browser and existing Colab state; inspect/preserve the repository and create the separate branch.
2. Create the notebook/source structure and master orchestration, save to Drive, verify T4/FP16 and durable storage.
3. Acquire authorized English core data, audit/filter/deduplicate, freeze group splits, implement shared audio processing and EDA.
4. Pass bounded smoke/backward/resume checks, then complete full-data CNN, BiLSTM, and frozen WavLM runs.
5. Assess/train feasible partial/full modes with the documented T4 fallback ladder; continue planned seeds and controlled expansions as resources permit.
6. Lock model choices on validation, calibrate separately, run final test evaluation and generate all real figures/reports.
7. Export the selected model, integrate/test the existing local GUI where accessible, and deliver the complete evidence index or an exact checkpointed blocked/handoff report.

This specification was prepared without starting training, modifying the repository, or claiming a connected Colab session had been verified. The execution agent must verify current code, official data terms, available tools, and runtime conditions before performing the assignment.
