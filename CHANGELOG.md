# Changelog

## v1.1 — response to the second and third reviews (IJIES, Paper ID 20267257)
- `scripts/check_preprocessing.py`: numerical check of the Keras preprocessing actually used and of the input layers of the trained checkpoints; optional re-prediction of test images.
- `scripts/stats_v2.py`: model selection on the meta partition and all test-set comparisons with a **patient-cluster bootstrap** (replaces image-level DeLong/McNemar on NIH data); Holm families F1–F3; CTR comparisons on exactly matched cases; CheXpert cohort composition and overlap.
- `scripts/xgb_nested_cv.py`: re-runs the nested, patient-grouped XGBoost procedure, writes the fold manifest and checks the released out-of-fold and test predictions.
- `scripts/verify_frozen_external.py`: checks that the CheXpert predictions come from the frozen NIH fusion weights and meta-learners.
- `scripts/make_tables.py`: rebuilds Tables 1, 3, 4 and 5.
- `stats/`, `tables/`: outputs of the scripts above.
- `figures/fig1_architecture.png`, `figures/fig3_protocol.png`: redrawn Figures 1 and 3.
- `notebook/CELM_Cardio_v9_seeds.ipynb`, `results_v9/`: robustness analysis — every backbone retrained with seeds 42, 1 and 2 on the same patient split; retuned EfficientNetB4 (batch normalisation frozen in Phase 2, initial fine-tuning learning rate 1e-4); two-backbone ensemble (DenseNet121 + ResNet50V2); ConvNeXt-Tiny comparator; inference time and model size.
- `notebook/CELM_Cardio_v9_chexpert.ipynb`, `results_v9_chexpert/`: the per-seed models evaluated, frozen, on CheXpert cohorts A and B.
- `scripts/robust_tables.py`, `scripts/extra_cmp.py`; `tables/table7_seeds.csv`, `tables/table8_paired_by_seed.csv`, `tables/table9_inference_cost.csv`.
- `radiologist/`, `scripts/radiologist_agreement.py`, `scripts/radiologist_fig.py`, `tools/Pengukur_CTR_radiolog.html`: blinded radiologist measurement of the CTR on 100 stratified images and its agreement with the automated CTR; `figures/fig10_ctr_radiologist_agreement.png`.
- `figures/fig3_protocol.png`: protocol diagram with the radiologist validation step.
- The primary run (`results/`, `models/`, split) is unchanged from v1.0; all primary results of the article still come from it.
