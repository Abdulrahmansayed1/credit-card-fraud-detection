# Credit Card Fraud Detection

![The pipeline running end to end](https://github.com/user-attachments/assets/e4c6a2e1-59e4-492e-915c-a90826f182e4)

*The pipeline running end to end, sped up. The full 63-second video is [here](https://github.com/user-attachments/assets/d7bc2c6a-4fd7-4170-b6dc-c57a24110881) and in the repo as [`demo.mp4`](demo.mp4).*

End-to-end machine learning project for detecting fraudulent credit card transactions on the real Kaggle dataset (`mlg-ulb/creditcardfraud`, ~0.17% fraud rate).

Built as my DEPI (Digital Egypt Pioneers) capstone project.

## Pipeline

1. **Load & inspect** — dataset snapshot, class imbalance analysis, deduplication
2. **EDA** — class distribution, amount/time analysis, correlation dashboard
3. **Preprocessing** — scaling `Amount` and `Time`, stratified 80/20 split, SMOTE on the training set only
4. **Training** — 8 models: Logistic Regression, Decision Tree, Random Forest (SMOTE + class-weight), Gradient Boosting, SVM-RBF, Isolation Forest, and more
5. **Hyperparameter tuning** — RandomizedSearchCV on Random Forest
6. **Comparison** — all models ranked on PR-AUC, F1, Recall, Precision, ROC-AUC
7. **Visualizations** — ROC/PR curves, confusion matrices
8. **Feature importance** — model-based and permutation importance
9. **Threshold optimization** — picks the operating threshold for best F1
10. **Final report** — saves trained models with joblib

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **RF Tuned** | 0.9992 | 0.729 | 0.8211 | 0.7723 | 0.9778 | **0.8162** |
| RF (SMOTE) | 0.999 | 0.65 | 0.8211 | 0.7256 | 0.9774 | 0.8134 |
| Gradient Boosting | 0.9906 | 0.135 | 0.8526 | 0.2331 | 0.9727 | 0.76 |
| RF (Class Weight) | 0.9993 | 0.8202 | 0.7684 | 0.7935 | 0.9543 | 0.7388 |
| LR (Class Weight) | 0.9758 | 0.0575 | 0.8737 | 0.1079 | 0.9655 | 0.6539 |
| Decision Tree | 0.9952 | 0.2277 | 0.7789 | 0.3524 | 0.8887 | 0.538 |
| SVM-RBF | 0.995 | 0.2162 | 0.7579 | 0.3364 | 0.9709 | 0.4081 |
| Isolation Forest | 0.9975 | 0.2632 | 0.2632 | 0.2632 | 0.933 | 0.1856 |

With ~0.17% fraud, predicting "all legitimate" already gives 99.8% accuracy, so the primary metrics are **PR-AUC** and **Recall**, not accuracy. The tuned Random Forest catches 82.1% of fraud at 72.9% precision (PR-AUC 0.816). The script also optimises the decision threshold for F1 rather than using the default 0.5.

Full numbers: [model_comparison.csv](model_comparison.csv)

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
pip install xgboost lightgbm imbalanced-learn shap  # optional but recommended
```

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), set its path in the CONFIGURATION section of `fraud_detection.py`, then:

```bash
python fraud_detection.py
```

## Files

- `fraud_detection.py` — the complete pipeline (single script, sectioned 1–10)
- `model_comparison.csv` — final metrics for all models
- `demo.mp4` — 63-second walkthrough of the pipeline running (the video at the top of this page)

## About

Abdulrahman Sayed Khalaf — final-year Computer Science & AI student, Minia National University.
