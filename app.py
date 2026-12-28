import json
import random
from pathlib import Path

import folium
import joblib
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

MODELS = Path(__file__).parent / "models"
CITIES = {"Los Angeles": (34.05, -118.24), "San Francisco": (37.77, -122.42),
          "San Diego": (32.72, -117.16), "Sacramento": (38.58, -121.49), "Fresno": (36.74, -119.79)}
CUSTOM = "Custom location"
LABELS = {"MedInc": "💵 Median income ($10,000s)", "HouseAge": "🏗️ House age (years)",
          "AveRooms": "🚪 Average rooms", "AveBedrms": "🛏️ Average bedrooms",
          "Population": "👥 Neighbourhood population", "AveOccup": "🏡 People per household"}
LIMITS = {"MedInc": (0.5, 15.0), "HouseAge": (1.0, 52.0), "AveRooms": (1.0, 20.0),
          "AveBedrms": (0.5, 5.0), "Population": (3.0, 40000.0), "AveOccup": (1.0, 10.0)}

st.set_page_config(page_title="California House Price Predictor", page_icon="🏠", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 3.2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#0f766e,#1d4ed8); color:#fff; padding:26px 32px; border-radius:20px;
       display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:16px;
       box-shadow:0 10px 30px rgba(15,118,110,.25); margin-bottom:18px;}
.hero h1 {color:#fff; margin:0; padding:0; font-size:1.8rem;}
.hero p {margin:6px 0 0; opacity:.9;}
.hero .big {font-size:2.7rem; font-weight:800; line-height:1.15;}
.meter {height:14px; border-radius:10px; background:linear-gradient(90deg,#22c55e,#eab308,#ef4444); position:relative; margin:6px 0 4px;}
.meter span {position:absolute; top:-6px; width:6px; height:26px; margin-left:-3px; border-radius:4px; background:#0f172a; transition:left .6s;}
[data-testid="stMetric"] {background:#fff; box-shadow:0 4px 14px rgba(15,23,42,.06);}
/* sidebar */
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0f172a,#134e4a);}
[data-testid="stSidebar"] label p, [data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {color:#f1f5f9;}
[data-testid="stSidebar"] [data-testid="stIconMaterial"] {color:#f1f5f9;}
[data-testid="stSidebar"] button {background:#fff; border:0; border-radius:12px; transition:transform .15s;}
[data-testid="stSidebar"] button:hover {transform:translateY(-2px); box-shadow:0 6px 16px rgba(0,0,0,.3);}
[data-testid="stSidebar"] button p {color:#0f172a; font-weight:600;}
.side-title {color:#fff; font-weight:700; font-size:1.05rem; padding:10px 14px; border-radius:12px;
             background:linear-gradient(90deg,#0d9488,#2563eb); margin:6px 0;}
/* headings */
.block-container h3 {background:linear-gradient(90deg,#ccfbf1,rgba(204,251,241,0)); border-left:6px solid #0f766e;
                     border-radius:10px; padding:10px 16px; font-size:1.25rem; margin-bottom:8px;}
/* tabs */
[data-baseweb="tab-list"], [role="tablist"] {gap:6px; flex-wrap:wrap;}
[role="tab"] {background:#fff; border-radius:999px; padding:6px 16px; box-shadow:0 2px 8px rgba(15,23,42,.08);}
[role="tab"][aria-selected="true"] {background:#0f766e;}
[role="tab"][aria-selected="true"] p {color:#fff;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load():
    return (joblib.load(MODELS / "models.joblib"),
            json.loads((MODELS / "meta.json").read_text()),
            pd.read_csv(MODELS / "results.csv"))


models, meta, results = load()
names = list(results["Model"])

# A map click is applied here, before the sidebar widgets are created
st.session_state.setdefault("lat", 34.05)
st.session_state.setdefault("lon", -118.24)
if "clicked" in st.session_state:
    st.session_state.lat, st.session_state.lon = st.session_state.pop("clicked")
    st.session_state.city = CUSTOM

PRESETS = {"🏚️ Budget": (2.0, 40, 4.2, 1.1, 1500, 3.4), "🏡 Family": (4.5, 25, 5.8, 1.05, 1200, 3.0),
           "🏰 Premium": (8.5, 20, 7.0, 1.05, 900, 2.7)}


def clamp(x, low, high):
    return float(min(max(x, low), high))


def apply_preset(preset):
    for col, x in zip(LABELS, preset):
        lo, _, hi = meta["ranges"][col]
        st.session_state["s_" + col] = clamp(x, lo, hi)
        st.session_state["n_" + col] = clamp(x, *LIMITS[col])


for col in LABELS:
    lo, mid, hi = meta["ranges"][col]
    st.session_state.setdefault("s_" + col, float(mid))
    st.session_state.setdefault("n_" + col, clamp(round(mid, 2), *LIMITS[col]))

with st.sidebar:
    st.markdown('<div class="side-title">✨ Quick start</div>', unsafe_allow_html=True)
    for name, preset in PRESETS.items():
        st.button(name, on_click=apply_preset, args=(preset,), width="stretch")
    st.markdown('<div class="side-title">⚙️ Your inputs</div>', unsafe_allow_html=True)
    chosen = st.selectbox("🤖 Model", names, index=names.index(meta["best"]),
                          format_func=lambda n: f"{n} (recommended)" if n == meta["best"] else n)
    city = st.selectbox("📍 Location", [*CITIES, CUSTOM], key="city")
    if city == CUSTOM:
        lat = st.number_input("Latitude", 32.5, 42.0, key="lat", format="%.4f")
        lon = st.number_input("Longitude", -124.4, -114.3, key="lon", format="%.4f")
    else:
        lat, lon = CITIES[city]
    mode = st.radio("Data entry", ["Sliders", "Type my own values"])
    values = {"Latitude": lat, "Longitude": lon}
    for col, label in LABELS.items():
        lo, mid, hi = meta["ranges"][col]
        if mode == "Sliders":
            values[col] = st.slider(label, float(lo), float(hi), key="s_" + col)
        else:
            smallest, largest = LIMITS[col]
            values[col] = st.number_input(label, smallest, largest, key="n_" + col)
            if not lo <= values[col] <= hi:
                st.warning(f"Unusual value (most data lies between {lo:.2f} and {hi:.2f}).")


def predict(rows, name=chosen):
    """Predicted values in dollars."""
    return models[name].predict(pd.DataFrame(rows)[meta["features"]]) * 100000


price = float(predict([values])[0])
low, high = (max(price + e * 100000, 0) for e in meta["bands"][chosen])
place = "your location" if city == CUSTOM else city
score = results.set_index("Model").loc[chosen]

st.markdown(f"""<div class="hero"><div><h1>🏠 California House Price Predictor</h1>
<p>Machine learning estimates from 1990 census data, not current market prices.</p></div>
<div><div>Estimated median value in {place}</div><div class="big">${price:,.0f}</div>
<div>Typical range ${low:,.0f} to ${high:,.0f}</div></div></div>""", unsafe_allow_html=True)
position = clamp((price - 50000) / 450000 * 100, 0, 100)
st.markdown(f"""<div class="meter"><span style="left:{position}%"></span></div>
<div style="display:flex;justify-content:space-between;font-size:.85rem;opacity:.7">
<span>$50k · affordable</span><span>expensive · $500k</span></div>""", unsafe_allow_html=True)

st.session_state.setdefault("saved", [])
if st.button("💾 Save this estimate to compare"):
    st.session_state.saved.append({"Location": place, "Model": chosen, "Estimate ($)": round(price),
                                   **{LABELS[c].split(" ", 1)[1]: values[c] for c in LABELS}})
    st.toast("Saved. See the My estimates tab.", icon="✅")
st.caption("On a phone, tap » at the top left to change the inputs.")

a, b, c = st.columns(3)
a.metric("Model", chosen, border=True)
b.metric("Test R²", f"{score['Test R2']:.3f}", border=True)
c.metric("Average error (MAE)", f"${score['Test MAE'] * 100000:,.0f}", border=True)

map_tab, game_tab, saved_tab, insight_tab, compare_tab, about_tab = st.tabs(
    ["🗺️ Map", "🎮 Guess the price", "💾 My estimates", "🔍 Insights", "📊 Models", "ℹ️ About"])

def carto_key():
    """Read from Streamlit secrets, so the key is never stored in the code."""
    try:
        return st.secrets["CARTO_KEY"]
    except (KeyError, FileNotFoundError):
        return ""


with map_tab:
    st.subheader("Pick a spot on the map")
    st.write("**Click anywhere in California** to get an estimate. Use **+** and **−** to zoom.")
    m = folium.Map(location=[lat, lon], zoom_start=11, min_zoom=5, tiles=None, scrollWheelZoom=False)
    if carto_key():
        folium.TileLayer(
            "https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png?key=" + carto_key(),
            attr="© OpenStreetMap contributors, © CARTO", name="Streets").add_to(m)
    else:  # without a key, use a street map that does not need one
        folium.TileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles © Esri", name="Streets").add_to(m)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri", name="Satellite", show=False).add_to(m)
    folium.Marker([lat, lon], tooltip=f"${price:,.0f}",
                  icon=folium.Icon(color="red", icon="home", prefix="fa")).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    out = st_folium(m, height=500, use_container_width=True, returned_objects=["last_clicked"])
    click = (out or {}).get("last_clicked")
    if click:
        point = (round(click["lat"], 4), round(click["lng"], 4))
        if point != st.session_state.get("last_point"):
            st.session_state.last_point = point
            if 32.5 <= point[0] <= 42.0 and -124.4 <= point[1] <= -114.3:
                st.session_state.clicked = point
                st.rerun()
            st.warning("That point is outside California.")

def new_round():
    house = {c: round(random.uniform(meta["ranges"][c][0], meta["ranges"][c][2]), 1) for c in LABELS}
    city_name = random.choice(list(CITIES))
    st.session_state.game = (city_name, house)
    st.session_state.revealed = False


with game_tab:
    st.subheader("Can you beat the model?")
    if "game" not in st.session_state:
        new_round()
    city_name, house = st.session_state.game
    st.write(f"A neighbourhood in **{city_name}**:")
    st.dataframe(pd.DataFrame([{LABELS[c]: house[c] for c in LABELS}]), hide_index=True)
    guess = st.slider("Your guess ($)", 50000, 500000, 200000, 5000)
    one, two = st.columns(2)
    if one.button("🎯 Reveal", type="primary", width="stretch"):
        st.session_state.revealed = True
        fresh = True
    else:
        fresh = False
    two.button("🔄 New house", on_click=new_round, width="stretch")
    if st.session_state.revealed:
        spot = dict(zip(["Latitude", "Longitude"], CITIES[city_name]))
        answer = float(predict([{**house, **spot}], meta["best"])[0])
        off = abs(guess - answer) / answer
        st.success(f"The model estimates **${answer:,.0f}**. You were {off:.0%} away.")
        if fresh and off <= 0.10:
            st.balloons()
        st.caption("This is the recommended model's estimate, not a real sale price.")

with saved_tab:
    if st.session_state.saved:
        table = pd.DataFrame(st.session_state.saved)
        table.index = range(1, len(table) + 1)
        st.dataframe(table, width="stretch")
        st.bar_chart(table.assign(Estimate=[f"#{i}" for i in table.index]), x="Estimate", y="Estimate ($)")
        left, right = st.columns(2)
        left.download_button("⬇️ Download CSV", table.to_csv(), "my_estimates.csv", "text/csv", width="stretch")
        right.button("🗑️ Clear", on_click=st.session_state.saved.clear, width="stretch")
    else:
        st.info("Press **Save this estimate** above, change some inputs, then save again to compare.")

with insight_tab:
    left, right = st.columns(2)
    with left:
        st.subheader("Same house, different city")
        rows = [{**values, "Latitude": p, "Longitude": q} for p, q in CITIES.values()]
        st.bar_chart(pd.DataFrame({"City": list(CITIES), "Estimate ($)": predict(rows)}),
                     x="City", y="Estimate ($)", horizontal=True)
    with right:
        st.subheader("Which inputs matter here?")
        swings = []
        for col, label in LABELS.items():
            lo, _, hi = meta["ranges"][col]
            ends = predict([{**values, col: lo}, {**values, col: hi}])
            swings.append({"Input": label.split(" ", 1)[1], "Price swing ($)": abs(ends[1] - ends[0])})
        st.bar_chart(pd.DataFrame(swings), x="Input", y="Price swing ($)", horizontal=True)
        st.caption("Difference between a very low and very high value, with everything else unchanged.")
    st.subheader("What if income changes?")
    lo, _, hi = meta["ranges"]["MedInc"]
    incomes = [lo + (hi - lo) * i / 40 for i in range(41)]
    curves = pd.DataFrame({n: predict([{**values, "MedInc": x} for x in incomes], n) for n in names})
    curves["Median income ($10,000s)"] = incomes
    st.line_chart(curves, x="Median income ($10,000s)", y=names, y_label="Estimated value ($)")

with compare_tab:
    st.write(f"**{meta['best']}** is recommended, based on 5-fold cross-validation.")
    st.subheader("Your inputs, every model")
    st.bar_chart(pd.DataFrame({"Model": names, "Estimate ($)": [predict([values], n)[0] for n in names]}),
                 x="Model", y="Estimate ($)")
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
- **Limitations:** old data, house values capped near $500,000, estimates are less reliable for unusual inputs

Built by **Rishita Singh** · [GitHub](https://github.com/rishPhoneix/house-price-ml)
""")