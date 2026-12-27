# Knowledge distillation for censored genomic survival analysis: a reproduction study

A reproduction and critical re-analysis of:

> Wei et al., *Data tells the truth: A knowledge distillation method for genomic survival analysis by handling censoring*, Fundamental Research 6 (2026) 432–440.
> [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12869744/) · [Project page](https://datatellstruth.github.io/) · [Authors' code](https://github.com/HiangX/KD)

The idea: a linear Cox **teacher** is fitted on uncensored patients only, and an MLP **student** is then trained on all patients, guided by the teacher.

## What is in this repository

The models and training functions belong to the authors and are **not redistributed here**. This repository holds the scripts written around them, and the results.

| Script | Purpose |
|---|---|
| `run_kd_acc.py` | Resumable KD run on TCGA-ACC |
| `run_kdka_acc.py` | Resumable KDKA run (adds knowledge abduction from oncogenes) |
| `download_tcga.py` | Fetch 18 further TCGA cohorts from UCSC Xena |
| `run_kd_multi.py` | KD on each of those cohorts |
| `baselines.py` | Independent implementations of the six comparison methods |
| `build_oncogene_location.py` | Oncogene positions for cohorts other than ACC |
| `download_clinical.py` | Age, gender and stage from cBioPortal |
| `multi_cancer_clinical_correlation.py` | Leave-one-cancer-out training and clinical correlation |
| `gsea_analysis.py` | Pathway enrichment of the teacher's gene weights |

## Results

C-index, mean of 25 runs. Read the [limitations](#limitations) before comparing numbers.

### TCGA-ACC (79 patients, 28 with an observed event, 16 in the test fold)

| Method | C-index |
|---|---|
| KD (two separate runs) | 0.914 / 0.926 |
| KDKA | 0.915 |
| DeepSurv | 0.905 |
| Cox-Net | 0.903 |
| AFT | 0.899 |
| Meta-learning | 0.891 |
| DeepHit | 0.841 |
| Survival tree | 0.722 |

KD is not clearly better than the simpler baselines here: its lead over DeepSurv (0.009 to 0.021) is of the same order as the difference between the two KD runs (0.012). The gain from KDKA is negligible.

### Across cancer types

- **Trained and tested within each cohort:** mean C-index **0.717** over 18 cohorts (ACC included, PCPG excluded because its test fold has a single event). The paper reports 0.713.
- **Leave-one-cancer-out:** mean **0.548**, range 0.445–0.653, over 18 cohorts and 2,121 shared genes.

Full tables are in [`results/`](results/).

## Limitations

These matter more than the headline numbers.

1. **Teacher leakage.** The teacher is fitted on every uncensored patient, including those in the test fold, and its checkpoint is chosen by C-index on all patients.
2. **Epoch selection on the test fold.** KD, KDKA, Cox-Net, DeepSurv, DeepHit and meta-learning report their best test epoch. AFT and the survival tree do not.
3. **One test fold.** The 25 runs differ in initialisation and batching, not in the data split, so their variance says nothing about generalisation.
4. **Unequal preprocessing.** KD standardises features; the deep baselines and meta-learning do not.
5. **Risk sets in the released training code.** `do_pair_learning_distill` builds the student's Cox risk sets from the teacher's predicted risk instead of survival time, using the comparison that would apply to time. As far as I can tell from reading the code, this reverses the usual ordering. I have not tested the effect of changing it or confirmed the intent with the authors.

So agreement with the paper's average should not be read as independent confirmation. The leave-one-cancer-out experiment involves no epoch selection on the held-out cohort and scores much lower, although it also differs in other ways (fewer genes, a different loss, a harder task).

## Running it

The scripts run from the root of the authors' repository, which provides the `KD` package and the ACC data.

```bash
git clone https://github.com/HiangX/KD.git
git clone https://github.com/atenaahmadi/kd-survival-reanalysis.git
cp kd-survival-reanalysis/scripts/*.py KD/
pip install -r kd-survival-reanalysis/requirements.txt
cd KD

python run_kd_acc.py          # repeat until it prints DONE
python run_kdka_acc.py        # repeat until it prints DONE
python baselines.py

python download_tcga.py
python run_kd_multi.py        # repeat until all cohorts are complete
python download_clinical.py
python multi_cancer_clinical_correlation.py
python build_oncogene_location.py
python gsea_analysis.py
```

UCSC Xena has renamed files between GDC releases. If a download fails, check the current file names on the Xena hub.

## Data

All data are public: TCGA through [UCSC Xena](https://xenabrowser.net/) and [cBioPortal](https://www.cbioportal.org/). No patient-level data are included in this repository.
