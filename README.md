# CELM-Cardio — code and results

[![DOI](https://zenodo.org/badge/DOI/110.5281/zenodo.25739913.svg)](https://doi.org/10.5281/zenodo.25739913)

Code, data splits, trained models and per-image results for:

> **CELM-Cardio: A Heterogeneous CNN Ensemble for Cardiomegaly Classification on Chest Radiographs with Leakage-Controlled Evaluation and External Validation**
> International Journal of Intelligent Engineering and Systems (revised manuscript, Paper ID 20267257).

The primary analysis of the article (Tables 1–6, Sections 4.1–4.9) comes from one pre-specified training run (seed 42) whose outputs are stored in `results/`; models, splits and predictions of that run are unchanged from v1.0. Version v1.1 adds verification and analysis scripts, the robustness experiments with repeated training seeds (Section 4.10, Tables 7–9) and the radiologist validation of the automated CTR (Section 4.8). See `CHANGELOG.md`.

## Datasets (not included)

The radiographs are **not redistributed**; obtain them from their providers under their own terms of use.

| Dataset | Role | Source | Copy used |
|---|---|---|---|
| NIH ChestX-ray14 | development and internal test | https://nihcc.app.box.com/v/ChestXray-NIHCC | Kaggle `khanfashee/nih-chest-x-ray-14-224x224-resized` (224 × 224, `Data_Entry_2017.csv`) |
| CheXpert | external test only (frozen models) | https://stanfordmlgroup.github.io/competitions/chexpert/ | Kaggle `ashery/chexpert` (CheXpert-v1.0-small, `train.csv`) |

Cardiomegaly images are those whose `Finding Labels` equals exactly `Cardiomegaly` (1,094 images, all `Image Index` values unique); controls are 3,000 `No Finding` images sampled with seed 42.

## Contents

```
notebook/CELM_Cardio.ipynb        full pipeline (Google Colab)
results/
  experiment_config.json          seeds, split, hyperparameters, checkpoint rule, FPPR weights, TTA, selection
  split_manifest.csv              image → patient → partition (train / val / meta / test)
  val_acc_fppr.json               validation accuracy of each checkpoint, FPPR weights, epochs
  predictions_{val,meta,test}.csv per-image labels, patient IDs and probabilities of all 14 configurations
                                  (meta: nested out-of-fold predictions for XGBoost, columns *_oof)
  predictions_chexpert_{A,B}.csv  per-image labels, patient IDs, projection and probabilities on CheXpert
  ctr_measurements.csv            automated MHD, MTD, CTR and QC flag/reason per image (test, meta, CheXpert B)
  environment.txt                 library versions (pip freeze)
models/xgb_*.pkl                  frozen XGBoost meta-learners
scripts/                          verification and analysis scripts (v1.1)
stats/                            outputs of the scripts (v1.1)
  meta_selection.csv              meta AUC, meta Brier, rank and Youden threshold of all 14 candidates
  meta_fold_manifest.csv          outer and inner patient-grouped fold of every meta image
  test_metrics.csv                test metrics with patient-cluster bootstrap CIs, at 0.5 and at the frozen threshold
  paired_comparisons_cluster_bootstrap.csv   ΔAUC, Δaccuracy, Δsensitivity, Δspecificity; unadjusted and Holm p
  ctr_matched.json                CTR vs model on exactly the same QC-passed images (NIH test, CheXpert B, by projection)
  external_cohorts.json           CheXpert cohort strata, overlap, per-projection AUC, TTA effect
  xgb_nested_cv_audit.json        re-run of the nested CV; differences from the released predictions
  frozen_external_check.json      CheXpert predictions vs frozen fusion weights and meta-learners
  preprocessing_check.json        preprocessing ranges, checkpoint input layers, re-prediction check
tables/                           Tables 1, 3, 4 and 5 rebuilt from the files above;
                                  Tables 7–9 of the robustness analysis (v1.1)
figures/                          figures of the article
notebook/CELM_Cardio_v9_seeds.ipynb     robustness run: seeds 42, 1, 2; retuned EfficientNetB4; ConvNeXt-Tiny;
                                        two-backbone ensemble; inference cost (Google Colab, resumable)
notebook/CELM_Cardio_v9_chexpert.ipynb  frozen per-seed models evaluated on CheXpert cohorts A and B
results_v9/                       outputs of the robustness run
  predictions_test_seed{42,1,2}.csv     per-image NIH test probabilities of every configuration, per seed
  backbones_by_seed.csv, selection_by_seed.csv, configs_by_seed.csv, comparisons_by_seed.csv,
  extra_comparisons_by_seed.csv, seed_variability.csv   per-seed metrics and paired tests
  efficiency.csv                  parameters, file size and inference time (T4 GPU / Colab CPU)
  config_v9.json, environment_v9.json, logs/   configuration, library versions, training logs
results_v9_chexpert/              per-seed CheXpert results (DeLong, Holm within seed), NIH recheck
radiologist/                      radiologist validation of the automated CTR (Section 4.8)
  sample_key.csv                  the 100 sampled images: code, source, file, projection, label, automated CTR, QC
  sampling_summary.csv            sampling strata (source × projection × label × CTR band)
  radiologist_reading1.csv        blinded reading: MHD, MTD, CTR, measurable yes/no, visual impression, reason
  radiologist_reading1_points.csv landmark coordinates and reading time per image
  agreement.json, paired_ctr.csv, merged_all.csv   outputs of scripts/radiologist_agreement.py
tools/Pengukur_CTR_radiolog.html  offline measurement tool used by the radiologist (open in a browser)
```

The backbone checkpoints (`eff_v7.keras`, `den_v7.keras`, `res_v7.keras`) are attached to GitHub release v1.0 (Releases → v1.0). Segmentation masks were not stored; `ctr_measurements.csv` holds the measurements and QC flags.

## Protocol in brief

- **Split:** patient-level, stratified by whether the patient has any Cardiomegaly image; 60/10/15/15% for train/validation/meta/test; no patient in two partitions.
- **Backbones:** EfficientNetB4, DenseNet121, ResNet50V2 (ImageNet). Input 224 × 224 RGB, 0–255, then the `preprocess_input` of each Keras application module (EfficientNet: identity, rescaling inside the model; DenseNet: ÷255 and ImageNet mean/std; ResNetV2: [−1, 1]).
- **Training:** Phase 1 head only (≤15 epochs), Phase 2 all layers (≤60 epochs, cosine decay); class-weighted focal loss (γ = 2, α = 0.25, class weights 0.687/1.840); checkpoint = best validation accuracy over both phases; epochs numbered cumulatively.
- **Fusion:** Mean and FPPR (validation-accuracy weights); XGBoost on the meta partition with nested patient-grouped CV (outer 5, inner 4 folds, seed 42).
- **Selection:** highest meta AUC (ties: lower meta Brier) → FPPR + TTA, threshold 0.3998 (Youden J on meta). Test used once.
- **Statistics:** patient-cluster bootstrap (2,000 resamples, seed 42) for all NIH CIs and paired tests; DeLong only on CheXpert (one image per patient); Holm within families F1 (final vs 13 others), F2 (fusion ablation), F3 (TTA effect).

## Reproducing the reported tables (no images needed)

```bash
pip install -r requirements.txt
python scripts/stats_v2.py --results results --out stats            # selection, Table 4 metrics, paired tests, CTR, CheXpert
python scripts/make_tables.py --results results --stats stats --out tables   # Tables 1, 3, 4, 5
python scripts/xgb_nested_cv.py --results results --out stats       # nested-CV audit + fold manifest
python scripts/verify_frozen_external.py --results results --models models --out stats
# optional, needs the .keras files from release v1.0 (and, for re-prediction, test images):
python scripts/check_preprocessing.py --models models --images <folder with test PNGs> --results results --out stats/preprocessing_check.json
```

`stats_v2.py` takes about 5–10 minutes on a CPU (2,000 bootstrap resamples × 14 configurations).

## Reproducing the robustness and radiologist analyses (no images needed)

```bash
python scripts/robust_tables.py results_v9 results_v9_chexpert tables     # Tables 7 and 8
python scripts/extra_cmp.py results_v9                                    # additional paired comparisons per seed
python scripts/radiologist_agreement.py radiologist/radiologist_reading1.csv radiologist/sample_key.csv
python scripts/radiologist_fig.py                                         # Figure 10 (run where agreement.json is)
```

Table 9 is `results_v9/efficiency.csv` (`tables/table9_inference_cost.csv`); the article reports the float32 weight size (parameters × 4 bytes), the CSV also lists the saved file size.

The radiologist was blinded to the automated CTR, the model output and the label; the reader is not named in the article or here. The radiographs themselves are not redistributed: `sample_key.csv` gives the dataset file name of each sampled image.

## Retraining

Open `notebook/CELM_Cardio.ipynb` in Google Colab (GPU), upload a Kaggle API token when prompted and run all cells. GPU training is not bit-wise deterministic, so retrained models can differ slightly; the stored predictions reproduce every table exactly. The robustness notebook `notebook/CELM_Cardio_v9_seeds.ipynb` saves its state to Google Drive after every epoch and resumes after a Colab disconnection; its seed-42 run is an independent replicate, not a reproduction of the primary run (different library versions, TF 2.22 / Keras 3.15).

## Citation

Please cite the article above. Contact: Eko Mulyanto Yuniarno (corresponding author), Institut Teknologi Sepuluh Nopember.
