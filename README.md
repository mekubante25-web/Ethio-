# Ethiopia Drought Dashboard

Streamlit dashboard with four pages: Overview Dashboard, Drought Prediction,
Crop Recommendation and Agricultural Actions.

## Repository structure

```
your-repo/
├── app.py
├── train_model.py        (optional in the repo, needed to create outputs/)
├── requirements.txt
├── README.md
├── .gitignore
└── outputs/
    ├── drought_weather_model.joblib
    ├── model_metadata.json
    └── dashboard_stats.json
```

## Step 1: Train the weather-only model

1. Put your dataset next to `train_model.py` and set `DATA_PATH` and `SHEET_NAME` at the top.
2. Run `pip install pandas numpy scikit-learn xgboost joblib openpyxl`.
3. Run `python train_model.py` (works in Colab too).
4. It creates the `outputs/` folder and prints the exact `scikit-learn` and
   `xgboost` versions. Paste them into `requirements.txt`.

## Step 2: Test locally (optional)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Step 3: Upload to GitHub

Upload `app.py`, `requirements.txt`, `README.md`, `.gitignore` and the whole
`outputs/` folder. The web upload limit is 25 MB per file and GitHub's hard
limit is 100 MB. If the `.joblib` file is too large, retrain with fewer trees.
The dataset itself is not needed in the repo.

## Step 4: Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**, pick the repository and branch.
3. Set **Main file path** to `app.py` and click **Deploy**.

## Notes

- Scores measure agreement with the labels in the dataset, not verified drought events.
- Crop and action recommendations are rule-based and editable in `app.py`
  (`CROP_INFO`, `CATEGORY_CROPS`, `ACTIONS_BY_CATEGORY`, `PHASE_ACTIONS`).
  Confirm them with agronomists and local extension offices.
