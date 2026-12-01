# HAF: Heterogeneous Aligned Fusion for Survival Classification with Missing Modalities

This repository contains the PyTorch implementation of **"Heterogeneous Aligned Fusion for Survival Classification with Missing Modalities"**.

## 📖 Overview

Accurate survival prediction is essential for guiding personalized treatment in head and neck cancer. Heterogeneous biomedical data, from histopathology to clinical and laboratory measurements, offer complementary prognostic value but differ in dimensionality, reside in incompatible feature spaces, and are frequently missing.

**HAF** is a three-stage framework for survival prediction under heterogeneous and incomplete multimodal inputs. It jointly uses all seven modalities of the HANCOCK cohort:

1. **Whole-slide images (WSI)** of the primary tumor
2. **Tissue microarrays (TMA)** with 8 stains (CD163, CD3, CD56, CD68, CD8, HE, MHC1, PD-L1)
3. **Clinical** data
4. **Pathological** data
5. **Blood** test results
6. **ICD codes**
7. **TMA cell density**

### Key Components
* **Detached prognostic supervision:** WSI and TMA are encoded by gated-attention MIL branches trained with their own prognostic loss, and detached from the fusion head to obtain stable representations.
* **Global alignment:** lightweight per-modality layers project all modalities into a shared space, trained with an SVD-based loss that pushes each patient's modality embeddings toward a rank-1 structure while keeping patients distinguishable.
* **Monotonic robust fusion:** during training, a random subset of modalities is zeroed and a hinge term encourages the prediction with all modalities to be at least as good as with the subset.

## 📂 Repository Structure

```text
HAF/
├── data_prep/
│   ├── extract_tma_uni.py  # UNI features of the TMA core images
│   └── build_data.py       # Per-patient h5 files and label table from HANCOCK features
├── dataset.py          # Dataset reading the per-patient h5 files
├── model.py            # HAF model and losses
├── train.py            # 10-fold cross-validation training and evaluation
├── eval_missing.py     # Test-time evaluation with randomly missing modalities
├── requirements.txt
└── README.md
```

## 💾 Data

HAF uses the [HANCOCK](https://hancock.research.fau.eu/) multimodal head and neck cancer dataset (763 patients, CC BY 4.0). Prepare the following inputs:

| Input | Source |
|---|---|
| Tabular features | `clinical.csv`, `pathological.csv`, `blood.csv`, `icd_codes.csv`, `tma_cell_density.csv` from the [`features`](https://github.com/ankilab/HANCOCK_MultimodalDataset/tree/main/features) directory of the official HANCOCK repository |
| Outcome | `targets.csv` from the same directory (`survival_status` column) |
| WSI features | "Pre-extracted UNI Encodings of the Primary Tumor and Lymph Node Whole Slide Images" from the [HANCOCK download page](https://hancock.research.fau.eu/download): [UNI](https://huggingface.co/MahmoodLab/UNI) features (1024-dim) of 2048×2048 patches extracted with [CLAM](https://github.com/mahmoodlab/CLAM), one h5 file per slide |
| TMA features | "Pre-extracted Tumor Center Cores from Tissue Microarrays" from the [HANCOCK download page](https://hancock.research.fau.eu/download), encoded with [UNI](https://huggingface.co/MahmoodLab/UNI) by `data_prep/extract_tma_uni.py` (one 1024-dim vector per core image, one npz archive per stain) |

Encode the TMA cores (requires access to the gated UNI model on Hugging Face), then build one h5 file per patient and the label table:

```bash
python data_prep/extract_tma_uni.py --cores <tumor-center TMA cores> --out tma_features
python data_prep/build_data.py --tabular HANCOCK_MultimodalDataset/features \
  --wsi <UNI encodings>/WSI_PrimaryTumor --tma tma_features \
  --target HANCOCK_MultimodalDataset/features/targets.csv --out data
```

Categorical variables are imputed with the mode and one-hot encoded, numerical variables are imputed with the mean and min-max scaled. Patients with a primary-tumor WSI and at least one TMA stain are kept; training uses the patients that have all 14 channels.

## 🚀 Usage

```bash
pip install -r requirements.txt   # plus timm>=0.9.8 and pillow for extract_tma_uni.py

# 10-fold cross-validation (stratified; each held-out fold is split in half into validation and test)
python train.py --data_root data --csv_path data/survival_dataset.csv --results_dir results

# evaluate the trained folds with each modality dropped at test time with probability p
python eval_missing.py --data_root data --csv_path data/survival_dataset.csv --results_dir results \
  --drop_prob 0.0 0.1 0.2 0.3 0.4 0.5
```

`train.py` writes one checkpoint, split file and training log per fold, and `summary.csv` with the test AUC and accuracy of every fold. `eval_missing.py` writes `missing_modality.csv`.

## 📝 Citation

If you use the HANCOCK data, please cite:

```bibtex
@article{doerrich2025hancock,
  title={A multimodal dataset for precision oncology in head and neck cancer},
  author={D{\"o}rrich, Marion and Balk, Matthias and Heusinger, Tatjana and Beyer, Sandra and Mirbagheri, Hamed and Fischer, David J. and Kanso, Hassan and Matek, Christian and Hartmann, Arndt and Iro, Heinrich and Eckstein, Markus and Gostian, Antoniu-Oreste and Kist, Andreas M.},
  journal={Nature Communications},
  volume={16},
  pages={7163},
  year={2025},
  doi={10.1038/s41467-025-62386-6}
}
```
