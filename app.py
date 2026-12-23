import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODELS = Path(__file__).parent / "models"
CITIES = {"Los Angeles": (34.05, -118.24), "San Francisco": (37.77, -122.42),
          "San Diego": (32.72, -117.16), "Sacramento": (38.58, -121.49), "Fresno": (36.74, -119.79)}
LABELS = {"MedInc": "💵 Median income ($10,000s)", "HouseAge": "🏗️ House age (years)",
          "AveRooms": "🚪 Average rooms", "AveBedrms": "🛏️ Average bedrooms",
          "Population": "👥 Neighbourhood population", "AveOccup": "🏡 People per household"}

st.set_page_config(page_title="California House Price Predictor", page_icon="🏠", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 3.5rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg,#0f766e,#1d4ed8); color:#fff; padding:28px 32px; border-radius:18px; margin-bottom:18px;}
.hero h1 {color:#fff; margin:0; padding:0; font-size:2.1rem;}
.hero p {margin:8px 0 0; opacity:.9;}
.price {background: linear-gradient(135deg,#065f46,#0f766e); color:#fff; border-radius:18px; padding:24px; text-align:center;}
.price .big {font-size:2.8rem; font-weight:800; line-height:1.2;}
.price .small {opacity:.85; font-size:.95rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load():
    return (joblib.load(MODELS / "model.joblib"),
            json.loads((MODELS / "meta.json").read_text()),
            pd.read_csv(MODELS / "results.csv"))


model, meta, results = load()
best = results.set_index("Model").loc[meta["best"]]

st.markdown("""<div class="hero"><h1>🏠 California House Price Predictor</h1>
<p>Machine learning estimates from 1990 census data. These are not current market prices.</p></div>""",
            unsafe_allow_html=True)

a, b, c = st.columns(3)
a.metric("Model", meta["best"], border=True)
b.metric("Test R²", f"{best['Test R2']:.3f}", border=True)
c.metric("Average error (MAE)", f"${best['Test MAE'] * 100000:,.0f}", border=True)


def predict(rows):
    return model.predict(pd.DataFrame(rows)[meta["features"]])


predict_tab, compare_tab, about_tab = st.tabs(["🔮 Predict", "📊 Model comparison", "ℹ️ About"])

with predict_tab:
    left, right = st.columns([1, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("Neighbourhood details")
        city = st.selectbox("📍 Location", list(CITIES))
        values = {"Latitude": CITIES[city][0], "Longitude": CITIES[city][1]}
        for col, label in LABELS.items():
            lo, mid, hi = meta["ranges"][col]
            values[col] = st.slider(label, float(lo), float(hi), float(mid))
    price = float(predict([values])[0])
    low, high = max(price + meta["low"], 0), max(price + meta["high"], 0)
    with right:
        st.markdown(f"""<div class="price"><div class="small">Estimated median house value in {city}</div>
<div class="big">${price * 100000:,.0f}</div>
<div class="small">Typical range ${low * 100000:,.0f} to ${high * 100000:,.0f}</div></div>""",
                    unsafe_allow_html=True)
        st.caption("About 80% of cross-validation errors fell within a range of this width.")
        st.map(pd.DataFrame({"lat": [values["Latitude"]], "lon": [values["Longitude"]]}),
               zoom=8, size=2500, color="#ef4444", height=330)

    st.subheader("What if income changes?")
    lo, _, hi = meta["ranges"]["MedInc"]
    incomes = [lo + (hi - lo) * i / 40 for i in range(41)]
    curve = predict([{**values, "MedInc": x} for x in incomes]) * 100000
    st.line_chart(pd.DataFrame({"Median income ($10,000s)": incomes, "Estimated value ($)": curve}),
                  x="Median income ($10,000s)", y="Estimated value ($)")

with compare_tab:
    st.write(f"**{meta['best']}** was selected using 5-fold cross-validation.")
    x, y = st.columns(2)
    x.markdown("**Test RMSE** (lower is better)")
    x.bar_chart(results, x="Model", y="Test RMSE")
    y.markdown("**Test R²** (higher is better)")
    y.bar_chart(results, x="Model", y="Test R2")
    st.dataframe(results.round(3), hide_index=True, width="stretch")

with about_tab:
    st.markdown("""
- **Data:** scikit-learn California Housing (1990 US census)
- **Method:** 80/20 split, hyperparameter tuning with 5-fold cross-validation
- **Limitations:** old data, house values capped near $500,000, five preset locations

Built by **Rishita Singh** · [GitHub](https://github.com/rishPhoneix/house-price-ml)
""")