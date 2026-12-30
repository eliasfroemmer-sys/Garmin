import datetime as dt
import json
import time
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from google import genai
from google.genai import errors

BASE_URL = "https://personal.connectapi.garmin.com"
TOKEN_URL = (
    f"{BASE_URL}/personalapitoken-service/personal-api/personal-api-key/token"
)

st.set_page_config(
    page_title="Garmin + Gemini Dashboard",
    page_icon="⚡",
    layout="wide",
)

st.title("Garmin + Gemini Trainings-Dashboard")
st.caption("Nur echte Garmin-Personal-API-Daten – keine Platzhalter- oder Dummy-Werte.")

# --- HIER SCHNELL ANPASSBAR ---
DEFAULT_DAYS = 84  # z. B. 28, 84 (12 Wochen) oder 365
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]
# -----------------------------

garmin_key = st.secrets.get("GARMIN_API_KEY", "").strip()
gemini_key = st.secrets.get("GEMINI_API_KEY", "").strip()

if not garmin_key or not gemini_key:
    st.error("Bitte GARMIN_API_KEY und GEMINI_API_KEY in den Streamlit Secrets hinterlegen.")
    st.stop()


def _extract_token_from_text(raw: str) -> str | None:
    cleaned = raw.strip().strip('"').strip("'")
    if cleaned.startswith("eyJ") and cleaned.count(".") == 2:
        return cleaned
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_garmin_token(api_key: str) -> tuple[str | None, str | None]:
    headers_variants = [
        {"Authorization": f"ApiKey {api_key}"},
        {"Authorization": f"ApiKey {api_key}", "Accept": "*/*"},
    ]

    last_err = None
    for headers in headers_variants:
        try:
            resp = requests.post(TOKEN_URL, headers=headers, timeout=20)
        except requests.RequestException as exc:
            return None, f"Netzwerkfehler beim Token-Abruf: {exc}"

        if resp.status_code == 406:
            last_err = f"Token-HTTP 406: {resp.text[:300]}"
            continue

        if resp.status_code != 200:
            return None, f"Token-HTTP {resp.status_code}: {resp.text[:300]}"

        try:
            data = resp.json()
            if isinstance(data, dict):
                token = data.get("access_token") or data.get("accessToken")
                if token:
                    return str(token).strip(), None
                return None, f"Kein access_token in Antwort: {list(data.keys())}"
            if isinstance(data, str):
                jwt_tok = _extract_token_from_text(data)
                if jwt_tok:
                    return jwt_tok, None
        except ValueError:
            jwt_tok = _extract_token_from_text(resp.text)
            if jwt_tok:
                return jwt_tok, None
            return None, f"Ungültiges JSON beim Token-Abruf: {resp.text[:300]!r}"

    return None, last_err or "Token-HTTP 406 (NotAcceptableException)"


def garmin_get(token: str, path: str, params: dict | None = None) -> tuple[object, str | None]:
    try:
        resp = requests.get(
            f"{BASE_URL}{path}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            params=params,
            timeout=25,
        )
    except requests.RequestException as exc:
        return None, f"{path}: Netzwerkfehler ({exc})"

    if resp.status_code == 204 or not resp.text.strip():
        return None, None
    if resp.status_code != 200:
        return None, f"{path}: HTTP {resp.status_code} – {resp.text[:200]}"
    try:
        return resp.json(), None
    except ValueError:
        return None, f"{path}: Kein valides JSON"


def date_chunks(start: dt.date, end: dt.date, max_days: int) -> list[tuple[str, str]]:
    chunks = []
    cur = start
    while cur <= end:
        chunk_end = min(cur + dt.timedelta(days=max_days - 1), end)
        chunks.append((cur.isoformat(), chunk_end.isoformat()))
        cur = chunk_end + dt.timedelta(days=1)
    return chunks


with st.sidebar:
    st.header("Zeitraum & Fokus")
    days = st.slider("Tage zurück", min_value=7, max_value=365, value=DEFAULT_DAYS, step=7)
    focus = st.text_area(
        "KI-Fokus",
        value="Analysiere Belastung, Ruheherzfrequenz, Schlaf, Body Battery und gib 3 konkrete Trainings-Tipps.",
        height=110,
    )
    reload_btn = st.button("Daten neu laden", use_container_width=True)

if reload_btn:
    st.cache_data.clear()

token, token_err = fetch_garmin_token(garmin_key)
if token_err or not token:
    st.error(f"Garmin-Authentifizierung fehlgeschlagen: {token_err}")
    st.info(
        "Hinweis: Wenn Garmin Cloud-IPs blockiert, liefert diese App absichtlich keine Fake-Werte."
    )
    st.stop()

end_date = dt.date.today()
start_date = end_date - dt.timedelta(days=days - 1)

warnings: list[str] = []

# 1. Daily Summaries (bis zu 365 Tage pro Request)
daily_rows: list[dict] = []
for s_str, e_str in date_chunks(start_date, end_date, 365):
    payload, err = garmin_get(
        token,
        "/usersummary-service/v2/dailysummaries",
        {"startDate": s_str, "endDate": e_str},
    )
    if err:
        warnings.append(err)
    elif isinstance(payload, list):
        daily_rows.extend(payload)
    elif isinstance(payload, dict):
        items = payload.get("dailySummaries") or payload.get("data") or []
        if isinstance(items, list):
            daily_rows.extend(items)

# 2. Steps (max. 28 Tage pro Request)
step_rows: list[dict] = []
for s_str, e_str in date_chunks(start_date, end_date, 28):
    payload, err = garmin_get(
        token,
        f"/usersummary-service/stats/steps/daily/{s_str}/{e_str}",
    )
    if err:
        warnings.append(err)
    elif isinstance(payload, list):
        step_rows.extend(payload)

# 3. Sleep Summaries (max. 31 Tage pro Request)
sleep_rows: list[dict] = []
for s_str, e_str in date_chunks(start_date, end_date, 31):
    payload, err = garmin_get(
        token,
        "/sleep-service/sleep/dailySleepSummariesByDate",
        {"startDate": s_str, "endDate": e_str},
    )
    if err:
        warnings.append(err)
    elif isinstance(payload, list):
        sleep_rows.extend(payload)

# 4. Body Battery (chunks)
bb_rows: list[dict] = []
for s_str, e_str in date_chunks(start_date, end_date, 28):
    payload, err = garmin_get(
        token,
        "/wellness-service/wellness/bodyBattery/reports/daily",
        {"startDate": s_str, "endDate": e_str},
    )
    if err:
        warnings.append(err)
    elif isinstance(payload, list):
        bb_rows.extend(payload)

for w in warnings:
    st.warning(f"Garmin-Endpunkt-Hinweis: {w}")

if not daily_rows and not step_rows and not sleep_rows:
    st.error("Keine echten Garmin-Daten im gewählten Zeitraum erhalten.")
    st.stop()

# DataFrames bauen
df_daily = pd.DataFrame(daily_rows)
if not df_daily.empty:
    date_col = next(
        (c for c in ["calendarDate", "summaryDate", "date"] if c in df_daily.columns),
        None,
    )
    if date_col:
        df_daily["date"] = pd.to_datetime(df_daily[date_col], errors="coerce")
        df_daily = df_daily.dropna(subset=["date"]).sort_values("date")

df_steps = pd.DataFrame(step_rows)
if not df_steps.empty:
    s_col = next((c for c in ["calendarDate", "date"] if c in df_steps.columns), None)
    if s_col:
        df_steps["date"] = pd.to_datetime(df_steps[s_col], errors="coerce")
        df_steps = df_steps.dropna(subset=["date"]).sort_values("date")

# KPI-Leiste (nur echte Werte)
c1, c2, c3, c4 = st.columns(4)

total_steps = None
if not df_steps.empty and "totalSteps" in df_steps.columns:
    total_steps = pd.to_numeric(df_steps["totalSteps"], errors="coerce").sum()
elif not df_daily.empty and "totalSteps" in df_daily.columns:
    total_steps = pd.to_numeric(df_daily["totalSteps"], errors="coerce").sum()

avg_rhr = None
if not df_daily.empty and "restingHeartRate" in df_daily.columns:
    avg_rhr = pd.to_numeric(df_daily["restingHeartRate"], errors="coerce").mean()

avg_sleep_h = None
if sleep_rows:
    df_sleep = pd.DataFrame(sleep_rows)
    sec_col = next(
        (c for c in ["sleepTimeSeconds", "durationInSeconds", "totalSleepTimeInSeconds"] if c in df_sleep.columns),
        None,
    )
    if sec_col:
        avg_sleep_h = pd.to_numeric(df_sleep[sec_col], errors="coerce").mean() / 3600.0

bb_max_avg = None
if bb_rows:
    df_bb = pd.DataFrame(bb_rows)
    for col in ["chargedValue", "highestValue", "bodyBatteryHighestValue"]:
        if col in df_bb.columns:
            bb_max_avg = pd.to_numeric(df_bb[col], errors="coerce").mean()
            break

c1.metric("Schritte (Summe)", f"{int(total_steps):,}".replace(",", ".") if pd.notna(total_steps) else "–")
c2.metric("Ø Ruhepuls", f"{avg_rhr:.0f} bpm" if pd.notna(avg_rhr) else "–")
c3.metric("Ø Schlaf", f"{avg_sleep_h:.1f} h" if pd.notna(avg_sleep_h) else "–")
c4.metric("Ø Body Battery Peak", f"{bb_max_avg:.0f}" if pd.notna(bb_max_avg) else "–")

# Charts
tab1, tab2, tab3 = st.tabs(["Schritte & Aktivität", "Ruhepuls & Stress", "Rohdaten (JSON)"])

with tab1:
    if not df_steps.empty and "totalSteps" in df_steps.columns:
        df_steps["steps_num"] = pd.to_numeric(df_steps["totalSteps"], errors="coerce")
        fig = px.bar(df_steps, x="date", y="steps_num", title="Tägliche Schritte (echt)")
        st.plotly_chart(fig, use_container_width=True)
    elif not df_daily.empty and "totalSteps" in df_daily.columns:
        df_daily["steps_num"] = pd.to_numeric(df_daily["totalSteps"], errors="coerce")
        fig = px.bar(df_daily, x="date", y="steps_num", title="Tägliche Schritte aus Daily Summaries")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Keine Schritt-Felder in der Antwort gefunden.")

with tab2:
    if not df_daily.empty:
        cols = [
            c
            for c in ["restingHeartRate", "averageStressLevel", "activeKilocalories"]
            if c in df_daily.columns
        ]
        if cols:
            melted = df_daily.melt(id_vars=["date"], value_vars=cols, var_name="Metrik", value_name="Wert")
            melted["Wert"] = pd.to_numeric(melted["Wert"], errors="coerce")
            fig2 = px.line(melted.dropna(subset=["Wert"]), x="date", y="Wert", color="Metrik", title="Tagesmetriken")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Keine HF-/Stress-Spalten in Daily Summaries vorhanden.")

with tab3:
    st.json(
        {
            "period": {"start": start_date.isoformat(), "end": end_date.isoformat()},
            "counts": {
                "daily_summaries": len(daily_rows),
                "steps": len(step_rows),
                "sleep": len(sleep_rows),
                "body_battery": len(bb_rows),
            },
            "sample_daily": daily_rows[-2:] if daily_rows else [],
        }
    )

# Gemini-Wrap nur auf Basis der echten API-Aggregate
st.divider()
st.subheader("KI-Wrap, Prognose & Tipps (aus echten API-Daten)")

real_summary = {
    "zeitraum_tage": days,
    "von": start_date.isoformat(),
    "bis": end_date.isoformat(),
    "schritte_summe": None if pd.isna(total_steps) else int(total_steps),
    "o_ruhepuls_bpm": None if pd.isna(avg_rhr) else round(float(avg_rhr), 1),
    "o_schlaf_stunden": None if pd.isna(avg_sleep_h) else round(float(avg_sleep_h), 2),
    "o_body_battery_peak": None if pd.isna(bb_max_avg) else round(float(bb_max_avg), 1),
    "anzahl_tagesdaten": len(daily_rows),
}

if st.button("Wrap & Tipps aus echten Daten erstellen", type="primary"):
    client = genai.Client(api_key=gemini_key)
    prompt = (
        "Du bist ein Ausdauer-Coach. Nutze AUSSCHLIESSLICH die folgenden JSON-Daten "
        "(keine erfundenen Kilometer, Paces oder Einheiten). Wenn ein Wert null ist, "
        "erwähne kurz, dass er in der API fehlte.\n"
        f"Fokus: {focus}\n"
        f"Daten: {json.dumps(real_summary, ensure_ascii=False)}"
    )

    response = None
    last_err = None
    for model_name in GEMINI_MODELS:
        for attempt in range(3):
            try:
                response = client.models.generate_content(model=model_name, contents=prompt)
                break
            except errors.APIError as exc:
                last_err = exc
                if getattr(exc, "code", None) == 503 or "503" in str(exc):
                    time.sleep(2 * (attempt + 1))
                    continue
                raise
        if response is not None:
            break

    if response is None:
        st.error(f"Gemini ist gerade überlastet (503): {last_err}")
    else:
        st.markdown(response.text)
