# Observed Colab notebook index

Nine native notebooks were saved. The master has executed real CUDA training and resumes verified Drive checkpoints. Stage notebooks share its source modules; opening a stage URL alone does not execute it. See status/TRAINING_STATUS.md for measured progress.

| Notebook | Actual Colab URL |
|---|---|
|00_master_execution|https://colab.research.google.com/drive/1mY1ftF37CkrSyCcsk59tdlIY0_mM44-h|
|01_environment_and_repo|https://colab.research.google.com/drive/15lvB4bPs_cHJSMcwBM6WnCOLWEbntIfB|
|02_data_acquisition_and_audit|https://colab.research.google.com/drive/1jpE5M10QNe2UsiL1DrhUV7Ix9qxBVdyd|
|03_audio_features_and_eda|https://colab.research.google.com/drive/1nZDiV357F6wlxXt79CGStKiZQGuo9Jwp|
|04_train_cnn|https://colab.research.google.com/drive/1xLEeR7yM6DpALMb5Kc36nmMPlurmSnyJ|
|05_train_bilstm|https://colab.research.google.com/drive/1NirCtrTxoP4fGhrUzO4CcGPBvEomsr50|
|06_train_wavlm_frozen|https://colab.research.google.com/drive/1pSqiNblw2Qp26RBM2Rw8lOB1Gv3uaQ3T|
|07_train_wavlm_finetuning|https://colab.research.google.com/drive/1OJ78_tWKhHKWvfaEYKen9KuCPAf7V4jN|
|08_evaluation_calibration_and_gui_export|https://colab.research.google.com/drive/1HJRe40mJ6huIZqpDLMbNmRI19JcP3R1m|

All nine native notebook URLs were observed and saved through Colab. Native UI copies have combined code cells; source .ipynb files retain separate configuration/setup/work/verification cells. The master retains real execution output and recovery cells. Stage-level execution evidence is recorded in Drive status/execution_state.json and runs/ artifacts.
