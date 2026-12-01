import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

OUT = Path(__file__).parent / "outputs"
if not OUT.exists():  # files uploaded directly to the repo root
    OUT = Path(__file__).parent
MODEL_PATH = OUT / "drought_weather_model.joblib"
META_PATH = OUT / "model_metadata.json"
STATS_PATH = OUT / "dashboard_stats.json"
LOW_CONFIDENCE = 0.60

st.set_page_config(page_title="Ethiopia Drought Dashboard", page_icon="🌾", layout="wide")

WEATHER_LABELS = {
    "Rainfall_mm": "Rainfall (mm)", "Max_Temp_C": "Max temperature (°C)",
    "Min_Temp_C": "Min temperature (°C)", "Humidity_pct": "Humidity (%)",
    "Evapotranspiration_mm": "Evapotranspiration (mm)", "Soil_Moisture_pct": "Soil moisture (%)",
}

# ------------------------------------------------------------------ knowledge base
# Rule-based starting suggestions (edit freely). Not learned by the model.
CROP_INFO = {
    "Pearl millet": ("Very high", "Short", "Thrives in hot, low-rainfall areas with low input needs."),
    "Sorghum": ("High", "Medium", "Deep roots and a strong ability to pause growth during dry spells."),
    "Short-duration sorghum": ("High", "Short", "Matures quickly, so it can escape a late-season drought."),
    "Cowpea": ("High", "Short", "Fast-growing legume that also improves soil nitrogen."),
    "Chickpea": ("Medium-High", "Medium", "Can use residual soil moisture; suits cooler, drier seasons."),
    "Early-maturing maize": ("Medium", "Short-Medium", "Finishes before late dry spells; still sensitive at flowering."),
    "Teff": ("Medium", "Short-Medium", "Flexible planting window and an important local staple."),
    "Barley": ("Medium", "Short-Medium", "Matures earlier than wheat, so it is less exposed to late drought."),
    "Maize": ("Low-Medium", "Medium-Long", "High water demand, especially around flowering."),
    "Wheat": ("Low-Medium", "Medium", "Needs reliable moisture during grain filling."),
    "Common bean": ("Low-Medium", "Short", "Short season but sensitive to heat and water stress."),
}
CATEGORY_CROPS = {
    "No Drought": ["Teff", "Maize", "Wheat", "Barley", "Sorghum", "Common bean"],
    "Moderate Drought": ["Sorghum", "Pearl millet", "Early-maturing maize", "Cowpea", "Chickpea"],
    "Severe Drought": ["Short-duration sorghum", "Pearl millet", "Cowpea"],
}
ACTIONS_BY_CATEGORY = {
    "No Drought": [
        "Use locally recommended planting dates and certified, suitable seed.",
        "Maintain soil fertility with locally appropriate organic and mineral inputs.",
        "Use contour farming, residue retention and other soil-conservation practices.",
        "Monitor rainfall and soil moisture during the growing season.",
        "Use integrated pest and disease management.",
    ],
    "Moderate Drought": [
        "Prefer locally tested, early-maturing or drought-tolerant varieties.",
        "Conserve soil moisture with mulch, residue cover and minimum soil disturbance.",
        "Harvest and store runoff using locally approved water-harvesting methods.",
        "Adjust planting decisions to verified onset-of-rain information.",
        "Prioritize limited supplemental irrigation for critical crop growth stages.",
        "Monitor crop condition and local drought advisories frequently.",
    ],
    "Severe Drought": [
        "Consult local extension staff before planting; avoid committing scarce seed and inputs without a rainfall outlook.",
        "Plant only short-duration, locally proven drought-tolerant crops where conditions remain viable.",
        "Protect remaining soil moisture with mulch and avoid unnecessary soil disturbance.",
        "Prioritize water for household and livestock needs; irrigate only under a safe local water plan.",
        "Consider replanting or alternative livelihood decisions only with local extension guidance.",
        "Monitor food security, livestock condition and official early-warning information; seek support when needed.",
    ],
}
PHASE_ACTIONS = {
    "Prevention (before the season)": [
        ("Water harvesting", "Build ponds, check dams, terraces and tied ridges to capture runoff."),
        ("Drought-tolerant seed", "Choose early-maturing, locally tested varieties and keep a reserve of seed."),
        ("Soil health", "Add organic matter and compost to raise water-holding capacity."),
        ("Crop diversification", "Mix cereals with legumes and spread planting dates to reduce risk."),
        ("Early-warning use", "Follow national seasonal forecasts and plan planting around the rainfall outlook."),
        ("Crop insurance and savings", "Join index-based insurance or village savings groups where available."),
    ],
    "Mitigation (during a drought)": [
        ("Mulching and residue cover", "Reduce evaporation and keep the soil cooler."),
        ("Efficient irrigation", "Use drip or targeted irrigation at critical growth stages if water is available."),
        ("Weed control", "Remove weeds early so they do not compete for scarce moisture."),
        ("Livestock management", "Destock weaker animals early and secure fodder and water."),
        ("Water priorities", "Reserve water for people and animals before crops."),
        ("Seek support", "Contact extension offices and relief programs early."),
    ],
    "Recovery (after a drought)": [
        ("Re-establish cover", "Plant fast-growing cover crops or short-season crops to protect soil."),
        ("Restore soil", "Rebuild fertility with compost, manure and legume rotations."),
        ("Rebuild seed stocks", "Use community seed banks and certified seed suppliers."),
        ("Repair water structures", "Desilt ponds, repair terraces and recharge shallow wells."),
        ("Review and learn", "Record what worked, and adjust varieties and planting dates for next season."),
    ],
}


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if not (MODEL_PATH.exists() and META_PATH.exists()):
        return None, None
    return joblib.load(MODEL_PATH), json.loads(META_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_stats():
    return json.loads(STATS_PATH.read_text(encoding="utf-8")) if STATS_PATH.exists() else None


def fmt(value, suffix=""):
    return "n/a" if value is None else f"{value:,.1f}{suffix}"


# ------------------------------------------------------------------ pages
def page_overview():
    st.title("📊 Overview Dashboard")
    st.write(
        "**Agricultural Drought Risk Prediction and Recommendation System for Ethiopia.** "
        "This system predicts drought risk (No, Moderate or Severe) from weather data and "
        "gives crop and management recommendations to help farmers and planners respond."
    )
    stats = load_stats()
    if stats is None:
        st.info("`outputs/dashboard_stats.json` not found. Run `train_model.py` and add the outputs folder.")
        return

    labels, pct = stats["labels"], stats["class_pct"]
    means = stats["weather_means_by_category"]
    best = next(m for m in stats["model_metrics"] if m["Model"] == stats["best_model"])
    regions = stats.get("region_by_category")

    r1 = st.columns(4)
    r1[0].metric("Total records", f"{stats['total_records']:,}")
    r1[1].metric("Regions covered", len(regions) if regions else "n/a")
    r1[2].metric("Best model", stats["best_model"])
    r1[3].metric("Test macro F1", f"{best['Test_Macro_F1']:.2f}")

    r2 = st.columns(4)
    for col, label in zip(r2[:3], labels):
        col.metric(f"{label} share", f"{pct.get(label, 0):.1f}%")
    r2[3].metric("Avg rainfall, Severe", fmt(means["Rainfall_mm"].get("Severe Drought"), " mm"))

    st.subheader("Drought statistics")
    left, right = st.columns(2)
    left.markdown("**Records per drought category**")
    left.bar_chart(pd.DataFrame({"Records": pd.Series(stats["class_counts"]).reindex(labels)}))

    var = right.selectbox("Average weather by drought category", list(means),
                          format_func=lambda v: WEATHER_LABELS.get(v, v))
    right.bar_chart(pd.DataFrame({WEATHER_LABELS.get(var, var): pd.Series(means[var]).reindex(labels)}))

    if regions:
        st.markdown("**Drought categories by region**")
        st.bar_chart(pd.DataFrame(regions).T.reindex(columns=labels).fillna(0))

    st.subheader("Model performance")
    c1, c2 = st.columns(2)
    c1.dataframe(pd.DataFrame(stats["model_metrics"]).set_index("Model").round(3))
    imp = pd.DataFrame(stats["feature_importance"]).set_index("Feature")
    c2.markdown("**Most important weather inputs**")
    c2.bar_chart(imp)
    st.caption("Scores measure agreement with the labels in the training dataset, not independently verified drought events.")


def page_prediction():
    st.title("🌦️ Drought Prediction")
    st.write("Enter current weather and soil-moisture readings to predict the drought risk.")
    model, meta = load_model()
    if model is None:
        st.error("Model files not found in `outputs/`. Run `train_model.py` first.")
        return

    with st.form("predict"):
        a, b, c = st.columns(3)
        rain = a.number_input("Rainfall (mm)", 0.0, 5000.0, 600.0, 10.0)
        tmax = b.number_input("Max temperature (°C)", -10.0, 55.0, 30.0, 0.5)
        tmin = c.number_input("Min temperature (°C)", -10.0, 45.0, 15.0, 0.5)
        d, e, f = st.columns(3)
        hum = d.number_input("Humidity (%)", 0.0, 100.0, 50.0, 1.0)
        et = e.number_input("Evapotranspiration (mm)", 0.0, 30.0, 5.0, 0.1)
        soil = f.number_input("Soil moisture (%)", 0.0, 100.0, 25.0, 1.0)
        go = st.form_submit_button("Predict drought risk")

    if not go:
        return
    if tmax < tmin:
        st.error("Max temperature must be greater than or equal to min temperature.")
        return

    row = pd.DataFrame([{
        "Rainfall_mm": rain, "Max_Temp_C": tmax, "Min_Temp_C": tmin, "Humidity_pct": hum,
        "Evapotranspiration_mm": et, "Soil_Moisture_pct": soil,
        "Mean_Temp_C": (tmax + tmin) / 2, "Temperature_Range_C": tmax - tmin,
    }])
    proba = model.predict_proba(row[meta["features"]])[0]
    labels = meta["risk_labels"]
    risk, conf = labels[int(proba.argmax())], float(proba.max())
    st.session_state["last_risk"] = risk

    st.divider()
    banner = {"Severe Drought": st.error, "Moderate Drought": st.warning}.get(risk, st.success)
    banner(f"Predicted risk: **{risk}**")
    m1, m2 = st.columns([1, 2])
    m1.metric("Confidence", f"{conf:.0%}")
    m2.bar_chart(pd.DataFrame({"Probability": proba}, index=labels))
    if conf < LOW_CONFIDENCE:
        st.info("Low confidence: the model is unsure. Confirm with local experts.")
    st.success("Open **Crop Recommendation** and **Agricultural Actions** in the sidebar for suggestions based on this result.")


def page_crops():
    st.title("🌱 Crop Recommendation")
    st.write("Suitable crops for each drought condition. Your latest prediction is selected automatically.")
    cats = list(CATEGORY_CROPS)
    last = st.session_state.get("last_risk")
    if last:
        st.info(f"Showing crops for your latest prediction: **{last}**. You can change it below.")
    risk = st.radio("Drought condition", cats, horizontal=True,
                    index=cats.index(last) if last in cats else 1)

    cols = st.columns(3)
    for i, name in enumerate(CATEGORY_CROPS[risk]):
        tol, season, note = CROP_INFO[name]
        with cols[i % 3].container(border=True):
            st.markdown(f"### {name}")
            st.write(f"**Drought tolerance:** {tol}")
            st.write(f"**Season length:** {season}")
            st.caption(note)

    with st.expander("Compare all crops"):
        table = pd.DataFrame(CROP_INFO, index=["Drought tolerance", "Season length", "Notes"]).T
        table["Recommended for"] = [
            ", ".join(c for c, crops in CATEGORY_CROPS.items() if n in crops) for n in table.index]
        st.dataframe(table)
    st.caption("General guidance only. Check local varieties, altitude, soil, planting calendar and seed availability with your extension office.")


def page_actions():
    st.title("🚜 Agricultural Actions")
    st.write("Drought prevention and mitigation recommendations.")
    tab_risk, *phase_tabs = st.tabs(["By risk level", *PHASE_ACTIONS])

    with tab_risk:
        cats = list(ACTIONS_BY_CATEGORY)
        last = st.session_state.get("last_risk")
        risk = st.radio("Drought condition", cats, horizontal=True, key="actions_risk",
                        index=cats.index(last) if last in cats else 1)
        for i, action in enumerate(ACTIONS_BY_CATEGORY[risk], 1):
            st.write(f"{i}. {action}")

    for tab, (phase, items) in zip(phase_tabs, PHASE_ACTIONS.items()):
        with tab:
            for title, text in items:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.write(text)
    st.caption("Rule-based suggestions, not field-validated prescriptions. Confirm with agronomists and local extension offices.")


# ------------------------------------------------------------------ navigation
PAGES = {
    "📊 Overview Dashboard": page_overview,
    "🌦️ Drought Prediction": page_prediction,
    "🌱 Crop Recommendation": page_crops,
    "🚜 Agricultural Actions": page_actions,
}
choice = st.sidebar.radio("Navigation", list(PAGES))
_, _meta = load_model()
if _meta:
    st.sidebar.caption(f"Model: {_meta['best_model_name']}")
    saved = _meta.get("software_versions", {}).get("scikit_learn")
    if saved and saved != sklearn.__version__:
        st.sidebar.warning(f"Model trained with scikit-learn {saved}; this app runs {sklearn.__version__}. Pin the same version.")
PAGES[choice]()
