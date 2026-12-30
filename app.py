import requests
import streamlit as st
from google import genai

st.set_page_config(page_title="Garmin + Gemini Wrap", layout="wide")
st.title("Garmin + Gemini Dashboard")

# --- HIER SCHNELL ANPASSBAR ---
TIMEFRAME_HINT = "Jahres-Wrap & Ausdauer-Check"
GEMINI_MODEL = "gemini-3.5-flash-lite"
CUSTOM_FOCUS = st.text_input(
    "Fokus für die KI (schnell änderbar)",
    value="Fokus auf Wochenumfang, Pace-Trend, Erholung und 3 konkrete Tipps.",
)
# -----------------------------

garmin_key = st.secrets.get("GARMIN_API_KEY", "")
gemini_key = st.secrets.get("GEMINI_API_KEY", "")

if not garmin_key or not gemini_key:
    st.error("Bitte GARMIN_API_KEY und GEMINI_API_KEY in den Streamlit Secrets hinterlegen.")
    st.stop()

@st.cache_data(ttl=3600)
def get_garmin_token(api_key: str) -> str:
    resp = requests.post(
        "https://personal.connectapi.garmin.com/personalapitoken-service/personal-api/personal-api-key/token",
        headers={"Authorization": f"ApiKey {api_key}"},
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]

col1, col2 = st.columns(2)
with col1:
    st.metric("Status", "Bereit")
with col2:
    st.metric("Modus", TIMEFRAME_HINT)

st.info(
    "Hinweis: Die exakten Read-Endpoints der Garmin Personal API bitte aus der offiziellen "
    "Personal-API-Doku ergänzen (Token-Abruf ist bereits eingebaut)."
)

sample_summary = st.text_area(
    "Trainings-Zusammenfassung (optional zum Testen oder nach API-Fetch einfügen)",
    height=140,
    value="Letzte 12 Wochen: 420 km Laufen, 1.150 km Rad, Ø HF 148, HRV stabil, 1 Halbmarathon-Ziel.",
)

if st.button("Wrap, Vorhersage & Tipps generieren"):
    try:
        _token = get_garmin_token(garmin_key)
        st.success("Garmin Access-Token erfolgreich geholt (24h gültig).")
    except Exception as exc:
        st.warning(f"Garmin-Token aus der Cloud fehlgeschlagen ({exc}). Nutze Fallback-Text für Gemini.")

    client = genai.Client(api_key=gemini_key)
    prompt = (
        f"Erstelle einen {TIMEFRAME_HINT} mit Leistungsvorhersage und Tipps.\n"
        f"Vorgabe: {CUSTOM_FOCUS}\n"
        f"Daten: {sample_summary}"
    )
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    st.markdown("### KI-Auswertung")
    st.markdown(response.text)
