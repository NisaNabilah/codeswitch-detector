# Metrics summary

All figures below were generated from stratified 80/20 test splits (random seed 42).

| Model | Dataset | EN P/R/F1 | MS P/R/F1 | CS P/R/F1 | Accuracy |
|---|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | Synthetic | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000 |
| TF-IDF + Logistic Regression | Real | 0.905/0.950/0.927 | 0.919/0.950/0.934 | 0.891/0.817/0.852 | 0.906 |
| TF-IDF + Linear SVM | Synthetic | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000 |
| TF-IDF + Linear SVM | Real | 0.915/0.900/0.908 | 0.934/0.950/0.942 | 0.850/0.850/0.850 | 0.900 |
| mBERT | Synthetic | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000 |
| mBERT | Real | 0.982/0.933/0.957 | 0.984/1.000/0.992 | 0.935/0.967/0.951 | 0.967 |
