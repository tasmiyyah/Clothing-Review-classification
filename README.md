# Women's Clothing Review → Department Classifier

NLP semester project: **multiclass text classification** with a deployed **Streamlit** app.
Given a customer review, the model predicts which store department the product belongs to
(**Tops, Dresses, Bottoms, Intimate, Jackets, Trend**).

| | |
|---|---|
| **Live app** | `<paste your Streamlit Community Cloud link here>` |
| **GitHub repo** | `<paste this repository's link here>` |
| **Dataset** | [Women's E-Commerce Clothing Reviews (Kaggle)](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) |
| **Input column** | `Title` + `Review Text` |
| **Target column** | `Department Name` (6 classes, 22,623 usable reviews) |

## Results (held-out 20% test set, 4,525 reviews)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| **Linear SVM (selected)** | **0.846** | 0.652 | 0.645 | **0.644** |
| Logistic Regression | 0.835 | 0.630 | 0.645 | 0.637 |
| Multinomial Naive Bayes | 0.790 | 0.678 | 0.500 | 0.538 |
| Decision Tree | 0.718 | 0.513 | 0.520 | 0.516 |

Best model selected by **macro-F1** because the classes are imbalanced (Tops 44%, Trend 0.5%).
The saved model is the selected Linear SVM wrapped in probability calibration so the app can show
confidence scores. Its final test metrics are in `models/metadata.json` (accuracy 0.847, macro-F1 0.636).
The table above shows the four tuned models compared before calibration.

**Known limitation:** the tiny *Trend* class (about 120 reviews) is never predicted correctly, and *Intimate* is
often confused with *Tops*. See the error analysis in the notebook.

## Repository layout

```
├── notebooks/NLP_Multiclass_Text_Classification.ipynb   # full workflow, already executed
├── app.py                  # Streamlit web app
├── text_utils.py           # text cleaning, shared by notebook and app
├── data/womens_clothing_reviews.csv
├── models/model.joblib, vectorizer.joblib, metadata.json
├── reports/                # confusion matrices, comparison chart/table, HTML copy of notebook
├── requirements.txt        # what the deployed app needs
└── requirements-notebook.txt
```

## Run locally

```bash
pip install -r requirements-notebook.txt
streamlit run app.py                                        # web app (uses saved model, no retraining)
jupyter notebook notebooks/NLP_Multiclass_Text_Classification.ipynb   # re-run training (about 1 minute)
```

## Pipeline

1. Load data, show info and class distribution, check missing values and duplicates.
2. Clean text: lower-case, strip HTML/URLs/punctuation/digits, remove stop words (keeping negations), Porter stemming.
3. Stratified 80/20 train/test split.
4. TF-IDF (unigrams + bigrams), compared against Bag-of-Words.
5. Train and tune four models with 3-fold CV (Naive Bayes, Logistic Regression, Linear SVM, Decision Tree).
6. Evaluate with accuracy, precision, recall, F1 and confusion matrices; pick the best by macro-F1.
7. Save model and vectoriser with `joblib`; serve through Streamlit.

## Deploy (Streamlit Community Cloud, free)

1. Push this folder to a **public** GitHub repository (see commands below).
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app**.
3. Choose your repo, branch `main`, main file path `app.py`, then **Deploy**.
4. Copy the `*.streamlit.app` link into the table at the top of this README.

```bash
git init
git add .
git commit -m "NLP multiclass text classification project"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

Note: `scikit-learn` is pinned to the version used for training (`1.9.1`) so the saved model loads correctly.
