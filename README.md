# 🚦 RoadGuard AI — Road Accident Severity Triage

Post-crash emergency severity triage application that classifies road traffic accidents into **Slight Injury**, **Serious Injury**, or **Fatal Injury** using crash-scene, driver, vehicle, road, and environmental report inputs.

---

## Problem Framing & Dataset

Emergency dispatchers need rapid severity estimates at report time without waiting for post-accident clinical outcomes. RoadGuard AI frames severity triage as a 3-class supervised classification task over pre-triage crash attributes, excluding post-accident `Casualty_*` fields and `>20%` sparse attributes.

- **Dataset**: `data/RTA_Dataset.csv` — `12,316` records, `32` raw columns.
- **Target Distribution (`Accident_severity`)**:
  - `Slight Injury` (`0`): `10,415` (`84.56%`)
  - `Serious Injury` (`1`): `1,743` (`14.15%`)
  - `Fatal Injury` (`2`): `158` (`1.28%`)
- **Primary Metric — Macro F1-Score**: Because `Slight Injury` accounts for `84.56%` of all rows, raw accuracy rewards predicting the majority class. Macro F1 averages precision/recall balance equally across all three severity tiers so rare `Serious Injury` and `Fatal Injury` performance determines the winning model.

---

## Engineering Highlights

- **Leak-Free Modeling Pipeline**: Stratified 80/20 train/test split (`9,852` train / `2,464` test) runs before fitting any imputer or encoder; `sklearn.pipeline.Pipeline` + `ColumnTransformer` (`SimpleImputer` + frequency-thresholded `OneHotEncoder`) is fit strictly inside each fold of 5-fold `StratifiedKFold` cross-validation.
- **Zero Train-Serve Skew**: Both training ([notebooks/roadguard_eda_and_modeling.ipynb](notebooks/roadguard_eda_and_modeling.ipynb)) and the Streamlit web app ([app.py](app.py)) share the stateless `src/preprocessing.py` module (`prepare_training_data` and `prepare_single_input`).
- **Targeted Data Cleaning**: Fixes `other`/`Other` and `unknown`/`Unknown` casing, corrupted `?` characters in capacity ranges (`11?40Q` → `11-40Q`), `statioNot a Pedestrianry` → `stationary`, truncated `Road_allignment` suffixes (`terrain and`), whitespace anomalies, and maps `Unknown` driver age (`0`) and driving experience (`-1`) as distinct ordinal tiers.
- **Automated Test Coverage**: `51` passing unit and integration tests in `tests/test_preprocessing.py` validate string cleaning, boundary hours, missing-field `ValueError` handling, and end-to-end cleanliness across all `12,316` dataset rows.

---

## Verified Model Benchmark

Evaluated with 5-fold `StratifiedKFold` CV on `X_train` (`9,852` rows) and verified on the held-out `X_test` split (`2,464` rows):

| Model | CV Macro F1 (5-Fold) | Test Macro F1 | Test Weighted F1 | Test Accuracy |
| :--- | ---: | ---: | ---: | ---: |
| **Random Forest (Balanced)** *(Champion)* | **0.5281** | **0.5383** | **0.8095** | **0.8149** |
| XGBoost (Balanced Weights) | 0.4879 | 0.5044 | 0.7914 | 0.7833 |

The winning **Random Forest** pipeline is exported locally to `models/roadguard_pipeline.joblib` (`7.53 MB`, gitignored) in the notebook; when deploying without the binary artifact, `app.py` trains the identical pipeline natively on first startup and caches it via `@st.cache_resource`.

---

## Repository Structure

```text
roadguard-ai/
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   └── RTA_Dataset.csv
├── models/
│   └── ui_options.json
├── notebooks/
│   └── roadguard_eda_and_modeling.ipynb
├── src/
│   ├── __init__.py
│   └── preprocessing.py
├── tests/
│   └── test_preprocessing.py
├── README.md
├── app.py
├── requirements.txt
└── styles.css
```

---

## Quickstart (Local)

```bash
# 1. Create & activate a virtual environment (Python 3.13 recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit and dataset integration tests
pytest -q

# 4. Launch the Streamlit triage app
streamlit run app.py
```

---

## Streamlit Community Cloud Deployment

1. Push the repository to GitHub (confirming `data/RTA_Dataset.csv`, `models/ui_options.json`, `.streamlit/config.toml`, `requirements.txt`, `app.py`, `styles.css`, and `src/` are tracked — `models/*.joblib` stays gitignored to avoid large binary uploads and `scikit-learn` pickle version mismatch).
2. In [Streamlit Community Cloud](https://share.streamlit.io/), click **Create app** and select your repository (`roadguard-ai-triage`) and branch (`main`).
3. Set **Main file path** to `app.py` and click **Deploy** — `.streamlit/config.toml` applies the light-mode theme automatically, and `app.py` trains and caches the exact champion Random Forest pipeline via `@st.cache_resource` on first launch whenever `models/roadguard_pipeline.joblib` is absent.

---

## Team Members

- Ahmed Saad Helal
- Mohamed Abo El-Hagag
- Sherif Abdel-Moaty
- Mostafa Mahmoud
- Sameh Essam
- Hassan Abdel-Magid
