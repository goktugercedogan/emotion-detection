# Intermediate validation results — 8 December 2026

All nine baseline runs completed on the full eligible English core data. These are best selection-validation checkpoint scores, not final-test estimates. Final calibration/test and export are still pending; feasible fine-tuning remains running. No model was selected by test performance.

| Model | Seed | Epochs | Best selection UAR |
|---|---:|---:|---:|
| cnn |42|15|37.63%|
| cnn |123|8|32.28%|
| cnn |2026|9|34.31%|
| bilstm |42|16|50.49%|
| bilstm |123|14|51.00%|
| bilstm |2026|15|49.58%|
| wavlm_frozen |42|39|74.49%|
| wavlm_frozen |123|17|72.97%|
| wavlm_frozen |2026|28|73.77%|

| Model | Three-seed mean ± sample SD (validation percentage points) |
|---|---:|
| cnn |34.74 ± 2.70|
| bilstm |50.36 ± 0.72|
| wavlm_frozen |73.74 ± 0.76|

Partial WavLM Large seed42:16 verified epochs, best validation UAR69.6232%; temporarily paused to finish shorter repetitions and then resumed from epoch17. This is not a completed fine-tuning run and is excluded from the baseline three-seed aggregates. Full fine-tuning remains conditional/pending.

Training source:d432095fb31f90abcdc55f803e528f07c38b7985, with preserved compatibility records for older completed baseline checkpoints. Actual histories, predictions for selection, completed markers and immutable model checkpoints remain on Drive. Frozen core manifest:5936 train,1193 selection,498 calibration,814 test; six English emotion classes.

No confidence intervals, calibration performance or final-test scores are inferred from these validation values.
