# gc_qsar_pipeline

**Computational pipeline for Year 1 of GRα-selective drug discovery**
Submitted to support a research proposal in AI for Drug Discovery at Imperial College London.

---

## Dataset: NURA

**NUclear Receptor Activity (NURA)** — Valsecchi et al., *Toxicol. Appl. Pharmacol.*, 2020.

### Instructions
Access via data/nura.csv is not possible due to data sharing restrictions. Please follow these steps to obtain the dataset:
1. Go to: https://zenodo.org/record/3999420
2. Download `NURA.csv` and place it at `data/nura.csv` relative to the repository root.

---

## Environment setup

Requires Python 3.8+.

```bash
pip install -r requirements.txt
```

```bash
# Run the full pipeline
python run_all.py
```
---

## Results

| Model | PR AUC | MCC | Reference |
|-------|--------|-----|-----------|
| SVM (Tanimoto, ECFP4) | 0.938 | 0.779 | This work |
| RF (RDKit descriptors, VIF-reduced) | 0.931 | 0.718 | This work |
| SVM baseline | 0.80 | — | 2 |
| RF baseline (NER = 97.9%) | — | — | 3* |

\* Ref. 3 reports NER (non-error rate), not PR AUC — direct comparison is not possible.

Figures saved to `results/`:
- `results/pr_curves.png` — Precision-recall curves for both models with baseline
- `results/feature_importance.png` — Top 20 descriptors by Gini importance with permutation error bars

---

## References

1. C. Valsecchi, F. Grisoni, G. Moro, F. Ruggiu, M. Santagati, E. Benfenati and G. Schneider, *Toxicol. Appl. Pharmacol.*, 2020, **407**, 115244, DOI: 10.1016/j.taap.2020.115244.

2. R. Ramaprasad, D. L. Bhatt, P. Wang and M. Viswanathan, *Briefings Bioinf.*, 2022, **23**, bbab444, DOI: 10.1093/bib/bbab444.

3. C. Valsecchi, F. Grisoni, V. Consonni, R. Todeschini and E. Benfenati, *J. Chemom.*, 2022, **36**, e3325, DOI: 10.1002/cem.3325.
