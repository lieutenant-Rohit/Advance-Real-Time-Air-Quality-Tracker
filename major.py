import streamlit as st
import requests
from gtts import gTTS
import pygame
import os
import tempfile
import base64
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.graph_objects as go
import io

# ─── Init ───────────────────────────────────────────────────────────────────
pygame.mixer.init()
st.set_page_config(page_title="Real-Time Air Quality Tracker", layout="wide")

API_KEY = "686d487ae00c37f15964bc0bcba6b953"

st.session_state.setdefault("speech_on", True)
st.session_state.setdefault("spoken_main", False)
st.session_state.setdefault("greeted", False)
st.session_state.setdefault("last_city", "")
st.session_state.setdefault("last_predicted", "")

# ─── Speech ──────────────────────────────────────────────────────────────────
def speak(text, lang="en"):
    if not st.session_state.speech_on:
        return
    temp_path = None
    try:
        tts = gTTS(text=text, lang=lang, slow=False)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
            temp_path = fp.name
            tts.save(temp_path)
        pygame.mixer.music.load(temp_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(30)
        pygame.mixer.music.unload()
    except Exception as e:
        st.warning(f"Speech error: {e}")
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

# ─── Helpers ─────────────────────────────────────────────────────────────────
def get_base64_of_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

AQI_LABELS = {
    1: ("Good", "#2e7d32"),
    2: ("Fair", "#9e9d24"),
    3: ("Moderate", "#f57f17"),
    4: ("Poor", "#e65100"),
    5: ("Very Poor", "#b71c1c"),
}

POLLUTANT_THRESHOLDS = {
    "pm2_5":  [(0, 12, "Good"), (12.1, 35, "Moderate"), (35.1, 55, "Unhealthy"), (55.1, 1e6, "Hazardous")],
    "pm10":   [(0, 54, "Good"), (55, 154, "Moderate"), (155, 1e6, "Unhealthy")],
    "co":     [(0, 4000, "Safe"), (4001, 1e6, "High")],
    "no2":    [(0, 50, "Safe"), (51, 1e6, "High")],
}

def get_quality(pollutant, value):
    for low, high, label in POLLUTANT_THRESHOLDS.get(pollutant, []):
        if low <= value <= high:
            return label
    return "Unknown"

def pollutant_details(label):
    info = {
        "PM2.5": ("Can penetrate lungs and bloodstream.", "Asthma, lung cancer.", "Use air purifiers, stay indoors."),
        "PM10":  ("Irritates nose and throat.", "Allergies, bronchitis.", "Keep windows closed, clean indoor air."),
        "CO":    ("Reduces oxygen supply to tissues.", "Headaches, dizziness, death at high levels.", "Ventilate rooms, avoid smoke."),
        "NO2":   ("Inflames airways and reduces lung function.", "Asthma, respiratory infections.", "Use air-purifying plants, reduce vehicle use."),
    }
    return info.get(label, ("—", "—", "—"))

def recommended_plants():
    return [
        ("Areca Palm", "Releases moisture and removes toxins from air."),
        ("Snake Plant", "Produces oxygen at night and filters benzene."),
        ("Money Plant", "Filters formaldehyde, benzene, and CO."),
    ]

def pollutant_summary(pollutant, value):
    thresholds = {
        "PM2.5": [(0, 12, "Good and safe"), (12, 35, "Moderate"), (35, 55, "Unhealthy"), (55, 1e6, "Hazardous")],
        "PM10":  [(0, 54, "Good and safe"), (54, 154, "Moderate"), (154, 1e6, "Unhealthy")],
        "CO":    [(0, 4000, "Safe"), (4000, 1e6, "High")],
        "NO2":   [(0, 50, "Safe"), (50, 1e6, "High")],
    }
    for low, high, label in thresholds.get(pollutant, []):
        if low <= value <= high:
            return f"{pollutant} level is {label}."
    return f"{pollutant} level is unknown."

def predict_next_hours(series, future=12):
    X = np.arange(len(series)).reshape(-1, 1)
    y = np.array(series).reshape(-1, 1)
    model = LinearRegression().fit(X, y)
    X_future = np.arange(len(series), len(series) + future).reshape(-1, 1)
    return model.predict(X_future).flatten()

# ─── Smart Alert Banner ───────────────────────────────────────────────────────
def show_alerts(aqi, comp):
    alerts = []
    if aqi >= 4:
        alerts.append(("🚨 Danger", f"AQI is {AQI_LABELS[aqi][0]} ({aqi}/5). Avoid all outdoor activity.", "#b71c1c"))
    elif aqi == 3:
        alerts.append(("⚠️ Caution", "Air quality is Moderate. Sensitive groups should limit exposure.", "#e65100"))
    if comp.get("pm2_5", 0) > 55:
        alerts.append(("🔴 PM2.5 Alert", f"PM2.5 is {comp['pm2_5']:.1f} μg/m³ — Hazardous! Wear N95 mask.", "#880e4f"))
    if comp.get("co", 0) > 4000:
        alerts.append(("🔴 CO Alert", f"CO is {comp['co']:.0f} μg/m³ — Dangerous! Ventilate immediately.", "#4a148c"))
    for title, msg, color in alerts:
        st.markdown(
            f"<div style='background:{color};color:white;padding:0.7rem 1rem;"
            f"border-radius:8px;margin:6px 0;font-size:14px;'>"
            f"<b>{title}:</b> {msg}</div>",
            unsafe_allow_html=True,
        )
    return alerts

# ─── AQI Gauge ────────────────────────────────────────────────────────────────
def render_aqi_gauge(aqi):
    color = AQI_LABELS[aqi][1]
    label = AQI_LABELS[aqi][0]
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=aqi,
        number={"suffix": "/5", "font": {"size": 36}},
        title={"text": f"AQI: {label}", "font": {"size": 18}},
        gauge={
            "axis": {"range": [1, 5], "tickvals": [1, 2, 3, 4, 5],
                     "ticktext": ["Good", "Fair", "Mod.", "Poor", "V.Poor"]},
            "bar": {"color": color},
            "steps": [
                {"range": [1, 2], "color": "#c8e6c9"},
                {"range": [2, 3], "color": "#fff9c4"},
                {"range": [3, 4], "color": "#ffe0b2"},
                {"range": [4, 5], "color": "#ffcdd2"},
            ],
            "threshold": {"line": {"color": "black", "width": 4}, "thickness": 0.75, "value": aqi},
        },
    ))
    fig.update_layout(height=260, margin=dict(t=40, b=10, l=20, r=20), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

# ─── Radar Chart ─────────────────────────────────────────────────────────────
def render_radar(comp, city_label="City"):
    labels = ["PM2.5", "PM10", "CO (÷100)", "NO2"]
    values = [
        comp.get("pm2_5", 0),
        comp.get("pm10", 0),
        comp.get("co", 0) / 100,
        comp.get("no2", 0),
    ]
    fig = go.Figure(go.Scatterpolar(
        r=values + [values[0]],
        theta=labels + [labels[0]],
        fill="toself",
        name=city_label,
        line_color="#1565c0",
        fillcolor="rgba(21,101,192,0.2)",
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True)),
        showlegend=False,
        height=280,
        margin=dict(t=30, b=10, l=30, r=30),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

# ─── Fetch helpers ────────────────────────────────────────────────────────────
def fetch_city_data(city_name):
    """Returns (lat, lon, weather_dict, air_dict) or raises ValueError."""
    geo = requests.get(
        f"http://api.openweathermap.org/geo/1.0/direct?q={city_name}&limit=1&appid={API_KEY}",
        timeout=8,
    ).json()
    if not geo:
        raise ValueError(f"City '{city_name}' not found. Please check the spelling.")
    lat, lon = geo[0]["lat"], geo[0]["lon"]

    weather = requests.get(
        f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}"
        f"&appid={API_KEY}&units=metric",
        timeout=8,
    ).json()

    air = requests.get(
        f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={API_KEY}",
        timeout=8,
    ).json()

    return lat, lon, weather, air

def fetch_forecast(lat, lon):
    url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={lat}&longitude={lon}"
        f"&hourly=pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,european_aqi&timezone=auto"
    )
    data = requests.get(url, timeout=10).json()
    hourly = data["hourly"]
    df = pd.DataFrame({
        "Time":  pd.to_datetime(hourly["time"]),
        "PM2.5": hourly["pm2_5"],
        "PM10":  hourly["pm10"],
        "CO":    hourly["carbon_monoxide"],
        "NO2":   hourly["nitrogen_dioxide"],
    }).set_index("Time")
    return df.ffill().bfill()

# ─── CSV Export ───────────────────────────────────────────────────────────────
def build_csv(city, aqi, comp, temp, wind, humidity, df_forecast, df_pred):
    rows = [
        {"Metric": "City", "Value": city},
        {"Metric": "AQI (1–5)", "Value": aqi},
        {"Metric": "AQI Label", "Value": AQI_LABELS.get(aqi, ("?",))[0]},
        {"Metric": "Temperature (°C)", "Value": round(temp, 1)},
        {"Metric": "Wind Speed (m/s)", "Value": round(wind, 1)},
        {"Metric": "Humidity (%)", "Value": humidity},
        {"Metric": "PM2.5 (μg/m³)", "Value": round(comp.get("pm2_5", 0), 2)},
        {"Metric": "PM10 (μg/m³)", "Value": round(comp.get("pm10", 0), 2)},
        {"Metric": "CO (μg/m³)", "Value": round(comp.get("co", 0), 2)},
        {"Metric": "NO2 (μg/m³)", "Value": round(comp.get("no2", 0), 2)},
    ]
    summary_df = pd.DataFrame(rows)
    buf = io.StringIO()
    buf.write("=== Current Summary ===\n")
    summary_df.to_csv(buf, index=False)
    buf.write("\n=== 48-Hour Forecast ===\n")
    df_forecast.to_csv(buf)
    buf.write("\n=== 12-Hour ML Prediction ===\n")
    df_pred.to_csv(buf)
    return buf.getvalue().encode()

# ─── AirBot ──────────────────────────────────────────────────────────────────
def airbot_respond(question, live_aqi=None, live_comp=None):
    q = question.lower()
    responses = []

    kw_map = {
        ("pm2.5", "pm 2.5"):
            "PM2.5 is safe below 12 μg/m³. Above 55 is hazardous. Use N95 masks and air purifiers when levels are high.",
        ("pm10",):
            "PM10 is safe under 54 μg/m³. Above 154 is unhealthy. Keep windows closed on high-pollution days.",
        ("co", "carbon monoxide"):
            "CO is safe below 4,000 μg/m³. High CO causes dizziness and can be fatal — ventilate immediately.",
        ("no2", "nitrogen dioxide"):
            "NO2 is safe under 50 μg/m³. Higher levels inflame airways and worsen asthma.",
        ("o3", "ozone"):
            "Ground-level ozone irritates the lungs. Levels above 100 μg/m³ are harmful for sensitive groups.",
        ("so2", "sulphur"):
            "SO2 above 200 μg/m³ causes throat irritation and breathing difficulties.",
        ("aqi",):
            "AQI (Air Quality Index) ranges from 1 (Good) to 5 (Very Poor). Values above 3 are a health concern.",
        ("plant", "indoor"):
            "Try Areca Palm, Snake Plant, or Money Plant — all excellent natural air purifiers.",
        ("safe", "outdoor", "exercise", "run", "walk"):
            "During AQI 1–2 it is safe to exercise outdoors. At AQI 3+ sensitive groups should stay indoors.",
        ("mask", "n95"):
            "Wear an N95 or KN95 mask when AQI is 4 or 5. Surgical masks offer limited protection from PM2.5.",
        ("purifier", "filter"):
            "HEPA air purifiers remove up to 99.97% of particles including PM2.5. Run them in bedrooms and living areas.",
        ("child", "kid", "baby"):
            "Children are especially vulnerable. Keep them indoors and away from traffic on high AQI days.",
        ("asthma", "lung", "respiratory"):
            "Asthma patients should carry inhalers and monitor AQI daily. Stay indoors when AQI exceeds 3.",
    }

    matched = False
    for keywords, answer in kw_map.items():
        if any(k in q for k in keywords):
            responses.append(answer)
            matched = True

    # Live data awareness
    if live_aqi and ("today", "now", "current", "right now") and live_aqi >= 4:
        responses.append(
            f"Right now the AQI here is {live_aqi} ({AQI_LABELS[live_aqi][0]}). "
            "Avoid outdoor exposure and keep windows closed."
        )

    if not matched:
        responses.append(
            "Monitor AQI regularly and limit outdoor activity during high-pollution periods. "
            "You can ask me about PM2.5, PM10, CO, NO2, ozone, masks, plants, or asthma."
        )

    return " ".join(responses)

# ─── City display block ───────────────────────────────────────────────────────
def display_city(city, is_comparison=False):
    """Full data display for a single city. Returns (comp, aqi) for comparison use."""
    try:
        lat, lon, weather_data, air_data = fetch_city_data(city)
    except ValueError as e:
        st.warning(str(e))
        return None, None
    except requests.RequestException:
        st.error("Network error. Please check your internet connection.")
        return None, None

    temp     = weather_data["main"]["temp"]
    wind     = weather_data["wind"]["speed"]
    humidity = weather_data["main"]["humidity"]

    comp = air_data["list"][0]["components"]
    aqi  = air_data["list"][0]["main"]["aqi"]

    label, color = AQI_LABELS.get(aqi, ("Unknown", "#555"))

    # ── AQI header + alerts
    st.markdown(
        f"<h3 style='color:{color};'>🌫 AQI in {city.title()}: {aqi}/5 — {label}</h3>",
        unsafe_allow_html=True,
    )
    alerts = show_alerts(aqi, comp)
    if alerts and not is_comparison:
        speak(f"Warning! Air quality in {city} is {label}. {alerts[0][1]}")

    # ── Gauge + radar side by side
    col_g, col_r = st.columns(2)
    with col_g:
        st.markdown("**AQI Gauge**")
        render_aqi_gauge(aqi)
    with col_r:
        st.markdown("**Pollutant Radar**")
        render_radar(comp, city.title())

    # ── Weather
    st.markdown("#### 🌤 Current Weather")
    wc = st.columns(3)
    with wc[0]: st.metric("🌡 Temperature", f"{temp:.1f} °C")
    with wc[1]: st.metric("🌬 Wind Speed",  f"{wind:.1f} m/s")
    with wc[2]: st.metric("💧 Humidity",    f"{humidity:.0f} %")

    # ── Pollutants
    st.markdown("#### 🔬 Pollutant Levels")
    pc = st.columns(4)
    speech_lines = [
        f"Temperature {temp:.1f} degrees, wind {wind:.1f} meters per second, humidity {humidity:.0f} percent."
    ]
    for idx, (display_label, key) in enumerate(
        zip(["PM2.5", "PM10", "CO", "NO2"], ["pm2_5", "pm10", "co", "no2"])
    ):
        value   = comp[key]
        quality = get_quality(key, value)
        with pc[idx]:
            st.markdown(
                f"<div style='background:var(--color-background-secondary);border-radius:10px;"
                f"padding:0.8rem;text-align:center;'>"
                f"<b>{display_label}</b><br>{value:.2f} μg/m³<br>"
                f"<small>{quality}</small></div>",
                unsafe_allow_html=True,
            )
        speech_lines.append(f"{display_label} is {value:.2f} micrograms, considered {quality}.")

    # ── Health
    st.markdown("#### 🩺 Health Recommendations")
    hc = st.columns(4)
    for idx, lbl in enumerate(["PM2.5", "PM10", "CO", "NO2"]):
        health, disease, solution = pollutant_details(lbl)
        with hc[idx]:
            st.markdown(
                f"<div style='background:var(--color-background-secondary);border-radius:10px;"
                f"padding:0.8rem;font-size:13px;'>"
                f"<b>{lbl}</b><br>"
                f"<b>Impact:</b> {health}<br>"
                f"<b>Risk:</b> {disease}<br>"
                f"<b>Action:</b> {solution}</div>",
                unsafe_allow_html=True,
            )

    # ── Plants
    st.markdown("#### 🌿 Recommended Indoor Plants")
    pl = st.columns(3)
    plant_names = []
    for idx, (plant, desc) in enumerate(recommended_plants()):
        with pl[idx]:
            st.markdown(
                f"<div style='background:var(--color-background-secondary);border-radius:10px;"
                f"padding:0.8rem;font-size:13px;'>"
                f"<b>🪴 {plant}</b><br>{desc}</div>",
                unsafe_allow_html=True,
            )
        plant_names.append(plant)

    # ── Forecast
    try:
        df_forecast = fetch_forecast(lat, lon)

        st.markdown("#### 📈 Past & Forecast Pollutants (48 h)")
        st.line_chart(df_forecast, use_container_width=True)

        # ML prediction
        predictions = {p: predict_next_hours(df_forecast[p].values) for p in ["PM2.5", "PM10", "CO", "NO2"]}
        pred_index  = pd.date_range(
            start=df_forecast.index[-1] + pd.Timedelta(hours=1), periods=12, freq="h"
        )
        df_pred = pd.DataFrame(predictions, index=pred_index)

        st.markdown("#### 🔮 ML Prediction — Next 12 Hours")
        st.line_chart(df_pred, use_container_width=True)

        # Forecast summary
        st.markdown("#### 🧾 Prediction Summary")
        sc = st.columns(4)
        prediction_speech = []
        for idx, pollutant in enumerate(["PM2.5", "PM10", "CO", "NO2"]):
            val     = df_pred[pollutant].iloc[-1]
            summary = pollutant_summary(pollutant, val)
            status  = "Safe" if "safe" in summary.lower() or "good" in summary.lower() else "Caution"
            prediction_speech.append(summary)
            with sc[idx]:
                st.markdown(
                    f"<div style='background:var(--color-background-secondary);border-radius:10px;"
                    f"padding:0.8rem;text-align:center;font-size:13px;'>"
                    f"<b>{pollutant}</b><br>{val:.2f} μg/m³<br>{status}</div>",
                    unsafe_allow_html=True,
                )

        # ── CSV export
        csv_bytes = build_csv(city, aqi, comp, temp, wind, humidity, df_forecast, df_pred)
        st.download_button(
            label="⬇️ Download Report (CSV)",
            data=csv_bytes,
            file_name=f"air_quality_{city.lower().replace(' ','_')}.csv",
            mime="text/csv",
        )

        # ── Speech
        if not is_comparison:
            full_speech = (
                f"Here is the air quality for {city}. "
                + " ".join(speech_lines)
                + " Recommended plants: "
                + ", ".join(plant_names)
                + ". Forecast: "
                + " ".join(prediction_speech)
            )
            if st.session_state.get("last_city") != city:
                st.session_state.spoken_main  = False
                st.session_state.last_city    = city
            if not st.session_state.spoken_main:
                speak(full_speech)
                st.session_state.spoken_main = True

    except Exception as e:
        st.warning(f"Forecast data unavailable: {e}")

    return comp, aqi

# ─── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("🎨 Theme")
theme = st.sidebar.radio("Choose Theme", ["Light", "Dark"], key="theme_selector")

st.sidebar.markdown("---")
st.sidebar.title("🏙 Enter City")
city = st.sidebar.text_input("City", placeholder="e.g. Delhi")

st.sidebar.markdown("---")
st.sidebar.title("🔄 Compare Two Cities")
compare_mode = st.sidebar.checkbox("Enable city comparison")
city2 = ""
if compare_mode:
    city2 = st.sidebar.text_input("Second City", placeholder="e.g. Mumbai")

st.sidebar.markdown("---")
st.sidebar.title("🤖 AirBot")
airbot_input = st.sidebar.text_input("Ask about air quality:")
if airbot_input:
    live_aqi  = st.session_state.get("live_aqi")
    live_comp = st.session_state.get("live_comp")
    answer    = airbot_respond(airbot_input, live_aqi, live_comp)
    st.sidebar.success(answer)
    speak(answer)

st.sidebar.markdown("---")
speech_label = "🔊 Speech: ON" if st.session_state.speech_on else "🔇 Speech: OFF"
if st.sidebar.button(speech_label):
    st.session_state.speech_on = not st.session_state.speech_on
    st.rerun()

# ─── Theme CSS ────────────────────────────────────────────────────────────────
if theme == "Light":
    if os.path.exists("pic.avif"):
        try:
            base64_img = get_base64_of_image("pic.avif")
            st.markdown(
                f"""<style>.stApp {{
                    background-image: url("data:image/avif;base64,{base64_img}");
                    background-size: cover; background-attachment: fixed;
                }}</style>""",
                unsafe_allow_html=True,
            )
        except Exception:
            pass

if theme == "Dark":
    st.markdown(
        "<style>h1,h2,h3,h4,p,div,label{color:white!important;}"
        ".stMetric label,.stMetric div{color:white!important;}</style>",
        unsafe_allow_html=True,
    )

# ─── Main ─────────────────────────────────────────────────────────────────────
st.markdown("<h1 style='text-align:center;'>🌍 Advanced Real-Time Air Quality Tracker</h1>", unsafe_allow_html=True)

if not st.session_state.greeted:
    st.session_state.greeted = True
    speak("Hello! I'm your Advanced Real-Time Air Quality Tracker. Enter a city to get started.")

if city:
    if compare_mode and city2:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"### {city.title()}")
            comp1, aqi1 = display_city(city, is_comparison=True)
        with col2:
            st.markdown(f"### {city2.title()}")
            comp2, aqi2 = display_city(city2, is_comparison=True)

        # Side-by-side comparison summary
        if comp1 and comp2:
            st.markdown("---")
            st.markdown("#### 📊 Head-to-Head Comparison")
            headers = ["Metric", city.title(), city2.title(), "Winner"]
            rows = []
            for lbl, k in [("PM2.5", "pm2_5"), ("PM10", "pm10"), ("CO", "co"), ("NO2", "no2")]:
                v1, v2 = comp1.get(k, 0), comp2.get(k, 0)
                winner = city.title() if v1 < v2 else city2.title()
                rows.append([lbl, f"{v1:.2f} μg/m³", f"{v2:.2f} μg/m³", f"✅ {winner}"])
            if aqi1 and aqi2:
                winner = city.title() if aqi1 < aqi2 else city2.title()
                rows.append(["AQI", f"{aqi1} ({AQI_LABELS[aqi1][0]})",
                              f"{aqi2} ({AQI_LABELS[aqi2][0]})", f"✅ {winner}"])
            df_cmp = pd.DataFrame(rows, columns=headers)
            st.dataframe(df_cmp, use_container_width=True, hide_index=True)
    else:
        comp, aqi = display_city(city)
        if comp:
            st.session_state["live_aqi"]  = aqi
            st.session_state["live_comp"] = comp
else:
    st.info("👈 Enter a city in the sidebar to get started.")
