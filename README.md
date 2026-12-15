# Air Quality Classification System

A Streamlit + Scikit-learn educational project using the supplied 500-row Kaggle CSV.

## Features

- Dataset overview and data-quality checks
- Interactive histograms, correlation heatmap and class distribution
- Four trained models: Logistic Regression, Decision Tree, Random Forest and KNN
- Stratified 80/20 test evaluation and training-set cross-validation
- Real model-backed prediction form
- Separate rule-based comparison and clear methodology/limitations

## Important scientific note

The CSV contains 500 rows and 10 numeric input columns, but no target column, timestamps, location, verified measurement units or averaging-period metadata. The app therefore creates **experimental labels** using a documented WHO 2021 guideline-based limiting-pollutant rule. Units and 24-hour averaging periods are assumptions, not verified facts. This is **not an official WHO AQI calculator** and is not suitable for health, regulatory or emergency decisions.

The project uses these assumed 24-hour units: PM2.5, PM10, NO2 and SO2 in µg/m³; CO in mg/m³. For each pollutant, values are grouped into four project categories: at/below the WHO AQG level = Good; above AQG up to Interim Target 2 = Moderate; above IT2 up to IT1 = Poor; above IT1 = Very Poor. The worst pollutant category becomes the row label. Negative readings are retained in the raw CSV and counted as zero only for label assignment.

Under this rule, the supplied dataset has no Good examples (the current label counts are generated at training time and shown in the app). As a result, the trained classifier cannot predict Good. The rule-based comparison can still return Good for new inputs. Model scores measure reproduction of generated labels, not real-world air-quality prediction skill.

WHO references:
- https://www.who.int/publications/b/59593
- https://www.ncbi.nlm.nih.gov/books/NBK574582/table/fm-ch1.tab1/

## Open the website immediately (offline)

For the simplest browser version, double-click `index.html`. It is a self-contained website and works without installing Python or connecting to the internet. It embeds the trained Decision Tree model and the supplied dataset for browser-based charts and predictions.

For the full Python/Streamlit application (recommended for development and online deployment), use the steps below.

## Run on Windows

1. Install Python 3.10 or newer.
2. Extract the ZIP file.
3. Open the extracted `air_quality_project` folder.
4. Double-click `run_windows.bat` (or follow the commands below).

Manual commands in Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The browser should open automatically. If it does not, open the local URL printed in the terminal (usually `http://localhost:8501`).

## Run on macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Deploy online with Streamlit Community Cloud

1. Upload the complete project folder to a GitHub repository.
2. Open Streamlit Community Cloud and create a new app from that repository.
3. Set the main file path to `app.py`.
4. Deploy. The `requirements.txt` file provides the dependencies.

Keep `dataset/air_quality_dataset.csv`, `src/`, `models/air_quality_model.joblib` and `models/training_report.json` in the repository. If you change the CSV or labeling method, run `python train_model.py` again and commit the refreshed model/report files.

## Project structure

```text
air_quality_project/
├── app.py
├── index.html                 # standalone offline browser website
├── build_static_site.py       # rebuild index.html after retraining
├── train_model.py
├── requirements.txt
├── README.md
├── run_windows.bat
├── run_mac_linux.sh
├── dataset/
│   └── air_quality_dataset.csv
├── models/
│   ├── air_quality_model.joblib
│   └── training_report.json
└── src/
    ├── __init__.py
    └── preprocessing.py
```
