from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.preprocessing import FEATURES, CATEGORIES, THRESHOLDS, load_dataset, add_experimental_labels, rule_prediction

DATA_PATH = ROOT / "dataset" / "air_quality_dataset.csv"
MODEL_PATH = ROOT / "models" / "air_quality_model.joblib"
REPORT_PATH = ROOT / "models" / "training_report.json"

st.set_page_config(page_title="Air Quality Classification System", page_icon="🌿", layout="wide")

st.markdown("""
<style>
:root { color-scheme: light; }
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1450px;}
[data-testid="stSidebar"] {background: #12303B;}
[data-testid="stSidebar"] * {color: #eef5f5 !important;}
.hero {background: linear-gradient(115deg,#12303B,#1F7A8C);padding:28px 30px;border-radius:18px;color:white;margin-bottom:18px;}
.hero h1 {color:white;font-size:2.1rem;margin:0 0 8px 0;}
.hero p {color:#e4f0f1;margin:0;}
.notice {background:#fff6dd;border-left:5px solid #d9a400;padding:13px 16px;border-radius:8px;margin:12px 0 18px 0;color:#263b40;}
.small-note {color:#627780;font-size:.88rem;}
div[data-testid="stMetric"] {background:#fff;border:1px solid #dbe5e4;padding:14px 16px;border-radius:12px;}
.result-good {background:#e6f4ec;border-left:6px solid #2e8b57;padding:16px;border-radius:10px;}
.result-mid {background:#fff6dd;border-left:6px solid #d9a400;padding:16px;border-radius:10px;}
.result-high {background:#fdecee;border-left:6px solid #a3243b;padding:16px;border-radius:10px;}
</style>
""", unsafe_allow_html=True)

@st.cache_data

def get_data():
    return load_dataset(DATA_PATH)

@st.cache_resource

def get_bundle():
    if not MODEL_PATH.exists() or not REPORT_PATH.exists():
        from train_model import main
        main()
    return joblib.load(MODEL_PATH)

@st.cache_data

def get_report():
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))

try:
    raw_df = get_data()
    bundle = get_bundle()
    report = get_report()
except Exception as exc:
    st.error(f"Project could not load: {exc}")
    st.stop()

labeled_df = add_experimental_labels(raw_df)
class_counts = labeled_df["AirQualityCategory"].value_counts().reindex(CATEGORIES, fill_value=0)

with st.sidebar:
    st.markdown("## 🌿 AIR QUALITY")
    st.caption("CLASSIFICATION SYSTEM")
    page = st.radio("Navigation", [
        "Home Dashboard", "Dataset Overview", "Data Visualization",
        "Model Performance", "Air Quality Prediction", "Methodology & Limitations"
    ], label_visibility="collapsed")
    st.divider()
    st.caption("Experimental WHO 2021 guideline-based labels")
    st.caption("Dataset: 500 records · 10 features")

st.markdown('<div class="hero"><h1>Air Quality Classification System</h1><p>Explore pollutant data, review trained machine-learning models, and estimate an experimental air-quality category.</p></div>', unsafe_allow_html=True)
st.markdown('<div class="notice"><b>Important:</b> Dataset units and averaging periods are not verified. This application uses explicit assumptions to create experimental labels. It is not an official WHO AQI calculator and must not be used for health or emergency decisions.</div>', unsafe_allow_html=True)

if page == "Home Dashboard":
    st.subheader("Project overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Dataset records", f"{len(raw_df):,}")
    c2.metric("Input features", len(FEATURES))
    c3.metric("Selected model", bundle["model_name"])
    c4.metric("Test macro F1", f'{report["models"][bundle["model_name"]]["f1_macro"]:.3f}')
    st.caption("The test score measures agreement with assumption-generated labels, not real-world forecasting accuracy.")
    st.subheader("Experimental categories")
    cols = st.columns(4)
    descriptions = [
        "All five included pollutants are at or below the WHO 24-hour guideline value.",
        "At least one included pollutant is above its guideline value but no higher than Interim Target 2.",
        "At least one included pollutant is above Interim Target 2 but no higher than Interim Target 1.",
        "At least one included pollutant is above Interim Target 1."
    ]
    for i, (col, cat, desc) in enumerate(zip(cols, CATEGORIES, descriptions)):
        col.metric(cat, int(class_counts[cat]))
        col.caption(desc)
    if class_counts["Good"] == 0:
        st.warning("No training rows are labelled Good. The trained classifier has not learned this class and cannot predict it. The rule-based result can still show Good for a new input.")
    st.subheader("What the system does")
    st.write("The application uses ten columns from the uploaded CSV. Five pollutants (PM2.5, PM10, NO2, SO2 and CO) determine experimental labels through a documented limiting-pollutant rule. Four Scikit-learn algorithms are trained and compared; the selected model is connected to the prediction form.")

elif page == "Dataset Overview":
    st.subheader("Dataset summary")
    a,b,c,d = st.columns(4)
    a.metric("Rows", len(raw_df)); b.metric("Columns", len(FEATURES))
    c.metric("Missing values", int(raw_df.isna().sum().sum()))
    d.metric("Duplicate rows", int(raw_df.duplicated().sum()))
    st.subheader("Dataset preview")
    st.dataframe(raw_df.head(12), use_container_width=True)
    st.subheader("Descriptive statistics")
    st.dataframe(raw_df.describe().T.rename(columns={"50%":"Median"}).round(3), use_container_width=True)
    st.subheader("Data quality checks")
    q1,q2,q3,q4 = st.columns(4)
    q1.metric("Negative readings", report["negative_readings"])
    q2.metric("PM10 below PM2.5", report["pm10_below_pm25_rows"])
    q3.metric("NO2 above NOx", report["no2_above_nox_rows"])
    q4.metric("Missing values", report["missing_values"])
    st.warning("These are data-quality flags, not proof of the dataset's origin. PM10/PM2.5 comparisons only make sense when units and measurement basis are comparable. NOx may also be defined differently by different data sources.")
    st.download_button("Download dataset CSV", raw_df.to_csv(index=False).encode("utf-8"), "air_quality_dataset.csv", "text/csv")

elif page == "Data Visualization":
    st.subheader("Explore pollutant distributions")
    selected = st.selectbox("Choose a feature", FEATURES)
    fig = px.histogram(raw_df, x=selected, nbins=24, title=f"Distribution of {selected}", color_discrete_sequence=["#1F7A8C"])
    fig.update_layout(bargap=0.08, height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Feature correlation")
    corr = raw_df.corr(numeric_only=True)
    heat = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale="Tealrose", text=np.round(corr.values,2), texttemplate="%{text}"))
    heat.update_layout(height=620, margin=dict(l=10,r=10,t=30,b=10))
    st.plotly_chart(heat, use_container_width=True)
    st.subheader("Experimental label distribution")
    counts_df = class_counts.rename_axis("Category").reset_index(name="Records")
    fig2 = px.bar(counts_df, x="Category", y="Records", color="Category", category_orders={"Category": CATEGORIES}, color_discrete_map={"Good":"#2E8B57","Moderate":"#D9A400","Poor":"#D9631E","Very Poor":"#A3243B"}, text="Records")
    fig2.update_layout(showlegend=False, height=360)
    st.plotly_chart(fig2, use_container_width=True)

elif page == "Model Performance":
    st.subheader("Actual model evaluation")
    st.info("Metrics below are calculated from a stratified 80/20 holdout test split. The target labels are generated by the documented pollutant rule, so high scores indicate rule reproduction rather than independent real-world prediction skill.")
    rows=[]
    for name, m in report["models"].items():
        rows.append({"Model":name,"CV macro F1 (mean)":m["cv_f1_macro_mean"],"CV macro F1 (std)":m["cv_f1_macro_std"],"Test accuracy":m["accuracy"],"Test precision":m["precision_macro"],"Test recall":m["recall_macro"],"Test macro F1":m["f1_macro"]})
    metrics_df = pd.DataFrame(rows).sort_values("CV macro F1 (mean)", ascending=False)
    st.dataframe(metrics_df.style.format({c:"{:.3f}" for c in metrics_df.columns if c!="Model"}), use_container_width=True)
    st.success(f"Selected model by training cross-validation macro F1: {bundle['model_name']}")
    model_choice = st.selectbox("Confusion matrix model", list(report["models"].keys()), index=list(report["models"].keys()).index(bundle["model_name"]))
    m = report["models"][model_choice]
    cm = np.array(m["confusion_matrix"])
    labels = m["test_labels"]
    fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale="Teal", labels=dict(x="Predicted",y="Actual",color="Count"), title=f"{model_choice} — test confusion matrix")
    fig.update_layout(height=430)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Holdout rows: {report['test_rows']} · Training rows: {report['train_rows']} · Majority-class baseline accuracy: {report['baseline_accuracy']:.3f}")
    if class_counts["Good"] == 0:
        st.warning("Good has zero examples in the labelled dataset. No supervised model can learn to predict this class from this training set.")

elif page == "Air Quality Prediction":
    st.subheader("Enter environmental readings")
    st.write("Starting values are the dataset medians. The displayed units are assumptions, not verified dataset metadata.")
    med = bundle["training_median"]
    vals = {}
    left,right = st.columns(2)
    for i, feature in enumerate(FEATURES):
        col = left if i % 2 == 0 else right
        unit = THRESHOLDS[feature]["unit"] if feature in THRESHOLDS else ("unit unknown" if feature=="VOCs" else "assumed unit")
        vals[feature] = col.number_input(f"{feature} ({unit})", value=float(med[feature]), format="%.4f", key=f"input_{feature}")
    if st.button("Predict air quality", type="primary", use_container_width=True):
        input_df = pd.DataFrame([[vals[f] for f in FEATURES]], columns=FEATURES)
        predicted = str(bundle["model"].predict(input_df)[0])
        rule_class, limiting, per_pollutant = rule_prediction(vals)
        st.markdown("### Machine-learning model result")
        color_class = "result-good" if predicted == "Good" else "result-mid" if predicted == "Moderate" else "result-high"
        st.markdown(f'<div class="{color_class}"><h2 style="margin:0">{predicted.upper()}</h2><b>Model:</b> {bundle["model_name"]}</div>', unsafe_allow_html=True)
        st.markdown("### Rule-based comparison")
        st.write(f"The direct experimental pollutant rule gives **{rule_class}**, with **{limiting}** as the limiting pollutant.")
        compare = pd.DataFrame([{"Pollutant":p,"Rule category":cat,"Input value":vals[p]} for p,cat in per_pollutant.items()])
        st.dataframe(compare, use_container_width=True, hide_index=True)
        if predicted == rule_class:
            st.success("The trained model agrees with the direct rule for this input.")
        else:
            st.warning("The model and direct rule differ. The model approximates the rule; review the rule-based comparison as well.")
        unseen = []
        for f in FEATURES:
            if vals[f] < float(bundle["training_min"][f]) or vals[f] > float(bundle["training_max"][f]):
                unseen.append(f)
        if unseen:
            st.warning("These values are outside the dataset's observed range; model output is an extrapolation: " + ", ".join(unseen))
        if vals["PM10"] < vals["PM2.5"]:
            st.warning("PM10 is below PM2.5. If both measurements use the same units and measurement basis, this is an inconsistency.")
        if vals["NO2"] > vals["NOx"]:
            st.warning("NO2 is above NOx. Check the dataset's NOx definition and units before interpreting this comparison.")
        if "Good" not in bundle["classes_present"]:
            st.info("The model was trained without any Good examples, so it cannot predict Good. The direct rule can still return Good for a new input.")
        st.caption("No confidence percentage is shown because model probabilities have not been calibrated or validated.")

else:
    st.subheader("Methodology and limitations")
    st.write("The source CSV has no target column. This project creates experimental labels from five pollutant columns and then trains classifiers to reproduce those labels.")
    st.subheader("WHO 2021 24-hour reference values used")
    table=[]
    for pollutant, t in THRESHOLDS.items():
        table.append({"Pollutant":pollutant,"Assumed unit":t["unit"],"Good: up to AQG":t["aqg"],"Moderate: up to IT2":t["it2"],"Poor: up to IT1":t["it1"],"Very Poor":f"> {t['it1']}"})
    st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
    st.markdown("**Four-class mapping used by this project:** Good = at/below AQG; Moderate = above AQG up to IT2; Poor = above IT2 up to IT1; Very Poor = above IT1. The highest/worst category among the five pollutants becomes the row label.")
    st.subheader("Assumptions")
    st.markdown("- PM2.5, PM10, NO2 and SO2 are assumed to be in µg/m³.\n- CO is assumed to be in mg/m³.\n- Each row is treated as a 24-hour mean.\n- Negative pollutant values are retained in the raw dataset but treated as zero only while assigning experimental labels.\n- NOx, VOCs, CO2, CH4 and Temperature are model inputs but do not directly determine the rule-based label.")
    st.subheader("Important limitations")
    st.markdown("- Dataset units, averaging periods, location and timestamps are not documented.\n- The four category names and mapping are a project-defined interpretation, not an official WHO AQI scale.\n- WHO 24-hour guideline values refer to specific statistical averaging conventions; a single unverified row may not satisfy those conventions.\n- The target labels are derived from model inputs, creating a rule-reproduction task and potential target leakage in interpretation.\n- No Good examples exist in this dataset under the selected rule, so the classifier cannot learn that class.\n- The dataset is small (500 rows) and contains flagged inconsistencies.\n- This application is educational and must not be used for medical, regulatory or emergency decisions.")
    st.subheader("References")
    st.markdown("- [WHO Global Air Quality Guidelines (2021)](https://www.who.int/publications/b/59593)\n- [WHO 2021 guideline and interim-target summary table](https://www.ncbi.nlm.nih.gov/books/NBK574582/table/fm-ch1.tab1/)")

st.divider()
st.caption("Air Quality Classification System · Educational machine-learning project · Experimental outputs only")
