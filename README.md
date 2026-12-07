# Component-Adaptive and Lesion-Level Supervision for Improved Small Structure Segmentation in Brain MRI

[![arXiv](https://img.shields.io/badge/arXiv-2604.08015-b31b1b)](https://arxiv.org/abs/2604.08015)
[![Weights](https://img.shields.io/badge/weights-Zenodo-1682d4)](https://doi.org/10.5281/zenodo.24591106)
[![comploss](https://img.shields.io/pypi/v/comploss?label=comploss)](https://pypi.org/project/comploss/)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-3776ab)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

Code, results and LaTeX sources to reproduce the paper. **CATMIL** is an nnU-Net loss that helps the
model find small multiple sclerosis (MS) lesions. To use it in your own project, install
[comploss](https://github.com/luumsk/comploss) (`pip install comploss`); this repository pins the
version used for the paper.

<p align="center"><img src="figures/teaser/fig_teaser.png" width="100%" alt="A 13-voxel MS lesion, marked on a whole FLAIR slice and zoomed in, is missed by nnU-Net trained with Dice + CE but found when CAT and MIL terms are added; missed lesions per scan fall from 4.95 to 2.57."></p>

**Changing only the loss lets the same nnU-Net find small MS lesions it used to miss.** A real
MSLesSeg test lesion, shown on the whole slice and zoomed in (red: missed voxels, green: found voxels; found in 0 of 5 DiceCE and 5 of 5
CATMIL fold models), and the mean number of missed lesions per scan on the MSLesSeg test set.

## Main findings

- **Changing only the loss halves the number of missed lesions.** CATMIL adds two terms to the
  standard Dice + cross-entropy loss: a multiple instance learning (MIL) term that penalises every
  lesion the model misses completely, and a component-adaptive Tversky (CAT) term that gives each
  lesion equal weight, whatever its size. The network, data and training schedule stay the same,
  and Dice stays the same.
- **The gain holds for lesions that clinicians count, and on a second dataset.** Lesions of at least
  3 mm, the size used in the 2024 McDonald criteria, are found more often on MSLesSeg and on the
  independent 3D-MR-MS dataset. The gain repeats on 47 further patients from cross-validation.
- **Most of the gain comes from the term that penalises missed lesions.** A Dice-type loss barely
  notices a small lesion, because it holds few voxels. The MIL term treats each lesion as one unit,
  so missing it costs as much as missing a large one.
- **The price is extra small false positives.** CATMIL predicts many tiny components, most of them
  next to a real lesion. Removing components under 5 voxels fixes most of this on MSLesSeg, but
  3D-MR-MS needs a larger filter, so the size must fit the data. A reader can dismiss a false alarm
  but cannot review a lesion that is never shown, which makes CATMIL a candidate second reader.

| Test set (patients) | Metric | **CATMIL** | DiceCE (nnU-Net) | Best other loss |
| --- | --- | --- | --- | --- |
| MSLesSeg (6) | Recall, lesions ≥ 3 mm ↑ | **0.944** | 0.870 | 0.910 |
| | Missed lesions per scan ↓ | **2.57** | 4.95 | 3.65 |
| | Dice ↑ | **0.783** | 0.780 | 0.780 |
| | Lesion F1 ↑ | 0.757 | 0.843 | **0.846** |
| 3D-MR-MS (6) | Recall, lesions ≥ 3 mm ↑ | **0.894** | 0.830 | 0.863 |
| | Missed lesions per scan ↓ | **16.9** | 22.0 | 19.1 |
| | Dice ↑ | 0.718 | 0.730 | **0.734** |
| | Lesion F1 ↑ | 0.471 | **0.668** | 0.639 |

Mean over five fold models, no post-processing. Other losses: Tversky, FocalTversky, CC-DiceCE; all
values, CIs and the filtered results are in the paper and [results/](results/).

## Comparison with related work

Earlier lesion-wise losses give each lesion equal weight, but they still score how well a lesion is
outlined, not whether it is found. They are also tested within one dataset. CATMIL adds a term for
finding each lesion and checks the gain on a second MS dataset, at the 3 mm size used in clinical reading.

| Work | Data · disease | Lesion found or not | nnU-Net | Tested on another dataset | Clinical lesion size |
| --- | --- | --- | --- | --- | --- |
| [ALL-Net](https://github.com/tinymilky/ALL-Net) (Zhang et al., 2021) | Brain MRI · MS | Partly | ❌ | ❌ | ❌ |
| [Blob loss](https://github.com/neuronflow/blob_loss) (Kofler et al., 2023) | MRI, CT, microscopy · MS and 4 other tasks | ❌ | ❌ | ❌ | ❌ |
| [CC-DiceCE](https://github.com/TIO-IKIM/Learning-to-Look-Closer) (Bouteille et al., 2026) | Brain MRI · lacunes, microbleeds, metastases, WMH, glioma | ❌ | ✅ | ❌ | ❌ |
| [ICI loss](https://github.com/BrainImageAnalysis/ICI-loss) (Rachmadi et al., 2024) | Brain MRI · stroke | Partly | ❌ | ❌ | ❌ |
| **CATMIL (this work)** | **Brain MRI · MS** | ✅ | ✅ | ✅ | ✅ |

✅ covered, ❌ not covered. Partly: detection is learned on lesions redrawn as fixed-size spheres or
cubes. Clinical lesion size: recall reported for lesions ≥ 3 mm. Full references are in the paper.

## Repository layout

| Folder | Contents |
| --- | --- |
| [`slsseg/`](slsseg/) | nnU-Net v2 copy with the paper's trainers |
| [`evaluation/`](evaluation/) | Voxel-, lesion- and size-level metrics |
| [`analysis/`](analysis/) | One script per table, figure or analysis |
| [`scripts/`](scripts/) | Shell pipeline: preprocess, train, predict, evaluate |
| [`results/`](results/) | Per-fold metrics, statistics, lesion tables (CSV) |
| [`notebooks/`](notebooks/) | Data exploration and visualisation |
| [`paper/`](paper/) | LaTeX sources: arXiv and journal versions |

## Data

[MSLesSeg](https://doi.org/10.1038/s41597-025-05250-y) and
[3D-MR-MS](https://doi.org/10.1007/s12021-017-9348-7) are not redistributed; download them from their
authors. Convert them to the
[nnU-Net v2 format](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md) as
`Dataset333_MSLesSeg` and `Dataset666_LjubljanaMS`. All data live outside the repository under
`SLS_DATA_ROOT`; [`scripts/config.sh`](scripts/config.sh) derives the nnU-Net folders from it:

```
$SLS_DATA_ROOT/
  nnUNet_raw/  nnUNet_preprocessed/  nnUNet_results/
  SmallLesionMRI/MSLesSeg/final_checkpoints/<MODEL>/fold_<k>/     test-set predictions
  SmallLesionMRI/LjubljanaMS/final_checkpoints/<MODEL>/fold_<k>/
```

## Pretrained weights

All MSLesSeg models of the paper are on [Zenodo](https://doi.org/10.5281/zenodo.24591106) (CC BY 4.0):
7 losses and 4 architectures × 5 folds, plus the 4 loss-weight models. The 3D-MR-MS models are
available on request, because that dataset's licence (CC BY-NC-ND) may not allow sharing derived
models. Install each zip with `nnUNetv2_install_pretrained_model_from_zip <file.zip>`, which places it here:

```
$nnUNet_results/Dataset333_MSLesSeg/
  nnUNetTrainerCATMIL__nnUNetPlans__3d_fullres/
    dataset.json  plans.json  fold_0/ ... fold_4/   (checkpoint_final.pth in each fold)
```

## Installation

Needs Python ≥ 3.10; training needs a CUDA GPU.

```bash
git clone https://github.com/luumsk/SmallLesionMRI.git && cd SmallLesionMRI
python -m venv .venv && source .venv/bin/activate
pip install torch                  # paper: torch 2.0.1 + CUDA 11.8; tested up to 2.15
pip install -r requirements.txt    # slsseg (nnunetv2 2.1.1), comploss 0.1.1, analysis packages
export SLS_DATA_ROOT=/path/to/data
```

The UMamba baselines also need `mamba-ssm` and `causal-conv1d`. Retraining matches the paper up to
normal GPU nondeterminism.

## Reproducing the results

Run everything from the repository root.

```bash
# 1. Preprocess (dataset 333 = MSLesSeg, 666 = 3D-MR-MS)
nnUNetv2_plan_and_preprocess -d 333 --verify_dataset_integrity

# 2. Train every loss and architecture, 5 folds each (150 epochs, as in the paper)
bash scripts/train.sh              # one model: nnUNetv2_train 333 3d_fullres 0 -tr nnUNetTrainerCATMIL

# 3. Predict the test sets with probabilities (or install the Zenodo weights first)
bash scripts/predict.sh

# 4. Evaluate all models and build the paper tables
bash scripts/multiscale_eval.sh                        # -> results/per_fold_rerun/
python analysis/stats_significance.py results/per_fold_rerun results/lesion_tables/lesions.csv results/stats
python analysis/make_tables.py results/per_fold_rerun  # -> results/tables/

# 5. Lesion-level analyses and figures (see the table below)
python analysis/build_lesion_tables.py results/lesion_tables
python analysis/lesion_extent.py results/lesion_tables/lesion_extent.csv
python analysis/error_analysis.py results/lesion_tables results/error_analysis

# 6. Build the paper
bash paper/arxiv/compile.sh        # -> paper/arxiv/submission/v02/
bash paper/journal/compile.sh      # needs the MDPI template in paper/MDPI_template_ACS/
```

| Result in the paper | Script | Output |
| --- | --- | --- |
| Loss comparison, both test sets, PP5 | [`make_tables.py`](analysis/make_tables.py) | `results/tables/` |
| CAT / MIL and loss-weight ablations | [`make_tables.py`](analysis/make_tables.py), [`ablation_fn_count.py`](analysis/ablation_fn_count.py) | `results/tables/`, `results/analyses_2026-11/` |
| Paired differences with bootstrap CIs | [`stats_significance.py`](analysis/stats_significance.py) | `results/stats/` |
| Recall by clinical size (3 mm) | [`lesion_extent.py`](analysis/lesion_extent.py), [`error_analysis.py`](analysis/error_analysis.py) | `results/error_analysis/` |
| Recall–size curves, lesion fate, probabilities, gallery | [`plot_lesion_figures.py`](analysis/plot_lesion_figures.py) | `paper/arxiv/figures/` |
| Missed lesions per case | [`plot_fn_per_case_paired.py`](analysis/plot_fn_per_case_paired.py) | `paper/arxiv/figures/` |
| Operating curves | [`operating_curves.py`](analysis/operating_curves.py) | `results/operating_curves/` |
| 3D-MR-MS after PP5 | [`pp5_3dmrms_twolevel.py`](analysis/pp5_3dmrms_twolevel.py) | `results/analyses_2026-11/` |
| Cross-validation patients | [`oof_evaluation.py`](analysis/oof_evaluation.py) | `results/analyses_2026-11/` |
| Architecture vs loss | [`architecture_vs_loss.py`](analysis/architecture_vs_loss.py), [`architecture_vs_loss_twolevel.py`](analysis/architecture_vs_loss_twolevel.py) | `results/analyses_2026-11/` |
| Periventricular lesion indicator | [`periventricular_flip.py`](analysis/periventricular_flip.py), [`pv_independence_check.py`](analysis/pv_independence_check.py) | `results/periventricular/` |
| Test-case lesion profile | [`combine_lesion_profile.py`](analysis/combine_lesion_profile.py) | `results/lesion_profile/` |
| Supplementary Tables S1–S3 | [`export_supplementary.py`](analysis/export_supplementary.py) | `paper/journal/supplementary/` |

Each script's docstring gives its arguments. PP5: predicted components under 5 voxels removed.
Tag [`arxiv-v5`](https://github.com/luumsk/SmallLesionMRI/tree/arxiv-v5) holds the code of the arXiv
v5 submission, [`journal-v1`](https://github.com/luumsk/SmallLesionMRI/tree/journal-v1) that of the
journal submission.

## Citation

> M. S. K. Luu, E. N. Pavlovskiy, B. N. Tuchinov. Component-Adaptive and Lesion-Level Supervision for
> Improved Small Structure Segmentation in Brain MRI. arXiv:2604.08015, 2026.

```bibtex
@article{luu2026catmil,
  title   = {Component-Adaptive and Lesion-Level Supervision for Improved Small Structure Segmentation in Brain MRI},
  author  = {Luu, Minh Sao Khue and Pavlovskiy, Evgeniy N. and Tuchinov, Bair N.},
  journal = {arXiv preprint arXiv:2604.08015},
  year    = {2026},
  url     = {https://arxiv.org/abs/2604.08015}
}
```

GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff).

## License

Code: [MIT](LICENSE). `slsseg/` is a modified copy of [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)
and stays under its [Apache 2.0 licence](https://github.com/MIC-DKFZ/nnUNet/blob/master/LICENSE); the
baselines use [MONAI](https://github.com/Project-MONAI/MONAI) and
[U-Mamba](https://github.com/bowang-lab/U-Mamba). The datasets keep their own licences.
For research use only, not for clinical use.
