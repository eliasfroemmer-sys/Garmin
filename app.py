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

MAX_DAYS = 365  # Fester maximaler Betrachtungszeitraum (12 Monate) für Trendanalyse
GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]

ATHLETE_PROFILE = {
    "alter": 26,
    "ziel_kurzfristig": "Olympische Distanz Triathlon (Juni)",
    "ziel_langfristig": "Ironman in 2–3 Jahren",
    "nebenziele": "Herz-Kreislauf-Gesundheit, Fitness & Muskelaufbau",
}

st.set_page_config(
    page_title="ApexPulse · Triathlon & Performance",
    page_icon="◆",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp { background: #0b0f17; color: #eef2f7; }
      .block-container { padding-top: 1.8rem; padding-bottom: 2.5rem; max-width: 1240px; }
      .ap-hero {
        background: linear-gradient(135deg, #121a29 0%, #0e1420 100%);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 22px 26px;
        margin-bottom: 18px;
      }
      .ap-kicker {
        font-size: 0.76rem; letter-spacing: 0.12em; text-transform: uppercase;
        color: #5eead4; font-weight: 700; margin-bottom: 6px;
      }
      .ap-title { font-size: 1.75rem; font-weight: 700; margin: 0; color: #f8fafc; }
      .ap-sub { color: #94a3b8; margin-top: 6px; font-size: 0.95rem; }
      .ap-card {
        background: #111827;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 12px;
      }
      .ap-label { font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.06em; }
      .ap-val { font-size: 1.5rem; font-weight: 700; color: #f8fafc; margin-top: 4px; }
      .ap-delta { font-size: 0.84rem; color: #5eead4; margin-top: 4px; }
      .ap-glossary { font-size: 0.84rem; color: #cbd5e1; line-height: 1.55; }
    </style>
    """,
    unsafe_allow_html=True,
)

garmin_key = st.secrets.get("GARMIN_API_KEY", "").strip()
gemini_key = st.secrets.get("GEMINI_API_KEY", "").strip()

if not garmin_key or not gemini_key:
    st.error("Konfiguration unvollständig: API-Zugänge fehlen in den App-Secrets.")
    st.stop()


def _extract_token_from_text(raw: str) -> str | None:
    cleaned = raw.strip().strip('"').strip("'")
    if cleaned.startswith("eyJ") and cleaned.count(".") == 2:
        return cleaned
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_garmin_token(api_key: str) -> tuple[str | None, str | None]:
    for headers in (
        {"Authorization": f"ApiKey {api_key}"},
        {"Authorization": f"ApiKey {api_key}", "Accept": "*/*"},
    ):
        try:
            resp = requests.post(TOKEN_URL, headers=headers, timeout=20)
        except requests.RequestException as exc:
            return None, f"Verbindungsfehler: {exc}"
        if resp.status_code == 406:
            continue
        if resp.status_code != 200:
            return None, f"Authentifizierung fehlgeschlagen (HTTP {resp.status_code})."
        try:
            data = resp.json()
            if isinstance(data, dict):
                tok = data.get("access_token") or data.get("accessToken")
                if tok:
                    return str(tok).strip(), None
            if isinstance(data, str):
                jwt_tok = _extract_token_from_text(data)
                if jwt_tok:
                    return jwt_tok, None
        except ValueError:
            jwt_tok = _extract_token_from_text(resp.text)
            if jwt_tok:
                return jwt_tok, None
    return None, "Token konnte nicht verarbeitet werden."


def garmin_get(token: str, path: str, params: dict | None = None) -> object:
    try:
        resp = requests.get(
            f"{BASE_URL}{path}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            params=params,
            timeout=25,
        )
    except requests.RequestException:
        return None
    if resp.status_code != 200 or not resp.text.strip():
        return None
    try:
        return resp.json()
    except ValueError:
        return None


def date_chunks(start: dt.date, end: dt.date, max_days: int) -> list[tuple[str, str]]:
    chunks = []
    cur = start
    while cur <= end:
        chunk_end = min(cur + dt.timedelta(days=max_days - 1), end)
        chunks.append((cur.isoformat(), chunk_end.isoformat()))
        cur = chunk_end + dt.timedelta(days=1)
    return chunks


def classify_sport(activity_type: str) -> str:
    t = (activity_type or "").lower()
    if any(k in t for k in ["run", "trail", "treadmill", "jog"]):
        return "Laufen"
    if any(k in t for k in ["cycl", "bike", "bik", "biking", "gravel", "mtb", "virtual_ride"]):
        return "Radfahren"
    if any(k in t for k in ["swim", "pool", "open_water"]):
        return "Schwimmen"
    if any(k in t for k in ["strength", "gym", "yoga", "core", "hiit", "calisthenics", "pilates"]):
        return "Kraft & Athletik"
    return "Weitere Sportarten"


def format_pace(dist_m: float, dur_s: float) -> str | None:
    if dist_m <= 0 or dur_s <= 0:
        return None
    sec_km = dur_s / (dist_m / 1000.0)
    m, s = divmod(int(round(sec_km)), 60)
    if s == 60:
        m += 1
        s = 0
    return f"{m}:{s:02d} min/km"


end_date = dt.date.today()
start_date = end_date - dt.timedelta(days=MAX_DAYS - 1)

with st.sidebar:
    st.markdown("### Steuerung")
    coach_focus = st.text_area(
        "Zusätzlicher Coach-Fokus (optional)",
        value="Balance zwischen Ausdauer-Grundlage (Juni-Triathlon) und Muskelaufbau halten.",
        height=95,
    )
    if st.button("Daten synchronisieren", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Zeitraum fix: {start_date.strftime('%d.%m.%Y')} – {end_date.strftime('%d.%m.%Y')} (365 Tage, alle Sportarten)")

st.markdown(
    f"""
    <div class="ap-hero">
      <div class="ap-kicker">ApexPulse · Multisport &amp; Longevity Cockpit</div>
      <div class="ap-title">Triathlon- &amp; Gesundheits-Performance</div>
      <div class="ap-sub">
        Ziel: Olympische Distanz (Juni) &amp; Ironman (2–3 Jahre) · Basis: letzte {MAX_DAYS} Tage · Alle Sportarten inkl. Krafttraining
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

token, token_err = fetch_garmin_token(garmin_key)
if token_err or not token:
    st.error(token_err or "Synchronisation fehlgeschlagen.")
    st.stop()

# Aktivitäten (alle Disziplinen)
activity_rows: list[dict] = []
start_idx = 0
while start_idx < 800:
    payload = garmin_get(
        token,
        "/activitylist-service/activities/search/activities",
        {"start": start_idx, "limit": 100},
    )
    if not isinstance(payload, list) or not payload:
        break
    stop_paging = False
    for act in payload:
        raw_dt = str(act.get("startTimeLocal") or act.get("startTimeGMT") or "")[:10]
        try:
            d = dt.date.fromisoformat(raw_dt)
        except ValueError:
            continue
        if d < start_date:
            stop_paging = True
            continue
        if d <= end_date:
            activity_rows.append(act)
    if stop_paging or len(payload) < 100:
        break
    start_idx += 100

# Daily Summaries (Herz-Kreislauf & Stress)
daily_rows: list[dict] = []
for s_str, e_str in date_chunks(start_date, end_date, 365):
    payload = garmin_get(
        token,
        "/usersummary-service/v2/dailysummaries",
        {"startDate": s_str, "endDate": e_str},
    )
    if isinstance(payload, list):
        daily_rows.extend(payload)
    elif isinstance(payload, dict):
        items = payload.get("dailySummaries") or payload.get("data") or []
        if isinstance(items, list):
            daily_rows.extend(items)

# Schlaf (optional, falls Uhr getragen)
sleep_rows: list[dict] = []
for s_str, e_str in date_chunks(start_date, end_date, 31):
    payload = garmin_get(
        token,
        "/sleep-service/sleep/dailySleepSummariesByDate",
        {"startDate": s_str, "endDate": e_str},
    )
    if isinstance(payload, list):
        sleep_rows.extend(payload)

records = []
for a in activity_rows:
    a_type = a.get("activityType") or {}
    t_key = a_type.get("typeKey") if isinstance(a_type, dict) else str(a_type)
    raw_dt = str(a.get("startTimeLocal") or a.get("startTimeGMT") or "")[:10]
    records.append(
        {
            "Datum": pd.to_datetime(raw_dt, errors="coerce"),
            "Sport": classify_sport(t_key),
            "Einheit": a.get("activityName") or t_key or "Einheit",
            "Distanz_km": round(float(a.get("distance") or 0.0) / 1000.0, 2),
            "Dauer_min": round(float(a.get("duration") or 0.0) / 60.0, 1),
            "Dauer_s": float(a.get("duration") or 0.0),
            "Distanz_m": float(a.get("distance") or 0.0),
            "HF_Schnitt": pd.to_numeric(a.get("averageHR"), errors="coerce"),
            "Aero_TE": pd.to_numeric(a.get("aerobicTrainingEffect"), errors="coerce"),
            "VO2max": pd.to_numeric(a.get("vO2MaxValue"), errors="coerce"),
        }
    )

df_act = pd.DataFrame(records).dropna(subset=["Datum"]).sort_values("Datum") if records else pd.DataFrame()

df_daily = pd.DataFrame(daily_rows)
if not df_daily.empty:
    d_col = next((c for c in ["calendarDate", "summaryDate", "date"] if c in df_daily.columns), None)
    if d_col:
        df_daily["Datum"] = pd.to_datetime(df_daily[d_col], errors="coerce")
        df_daily = df_daily.dropna(subset=["Datum"]).sort_values("Datum")

# Trend-Kennzahlen (letzte 30 Tage vs. vorherige 60 Tage)
cutoff_30 = pd.Timestamp(end_date - dt.timedelta(days=29))
cutoff_90 = pd.Timestamp(end_date - dt.timedelta(days=89))

hours_30 = df_act[df_act["Datum"] >= cutoff_30]["Dauer_min"].sum() / 60.0 if not df_act.empty else 0.0
hours_prev = (
    df_act[(df_act["Datum"] >= cutoff_90) & (df_act["Datum"] < cutoff_30)]["Dauer_min"].sum() / 60.0
    if not df_act.empty
    else 0.0
)
hours_trend_pct = ((hours_30 - (hours_prev / 2.0)) / (hours_prev / 2.0) * 100.0) if hours_prev > 0 else None

rhr_recent = None
rhr_baseline = None
if not df_daily.empty and "restingHeartRate" in df_daily.columns:
    rhr_s = pd.to_numeric(df_daily["restingHeartRate"], errors="coerce")
    m_recent = rhr_s[df_daily["Datum"] >= cutoff_30].dropna()
    m_recent = m_recent[m_recent > 0]
    m_base = rhr_s.dropna()
    m_base = m_base[m_base > 0]
    if not m_recent.empty:
        rhr_recent = float(m_recent.mean())
    if not m_base.empty:
        rhr_baseline = float(m_base.mean())

vo2_latest = float(df_act["VO2max"].dropna().iloc[-1]) if (not df_act.empty and df_act["VO2max"].notna().any()) else None

strength_count_30 = (
    int((df_act[(df_act["Datum"] >= cutoff_30) & (df_act["Sport"] == "Kraft & Athletik")].shape[0]))
    if not df_act.empty
    else 0
)

sleep_avg_h = None
sleep_nights = 0
if sleep_rows:
    df_sl = pd.DataFrame(sleep_rows)
    s_col = next((c for c in ["sleepTimeSeconds", "durationInSeconds", "totalSleepTimeInSeconds"] if c in df_sl.columns), None)
    if s_col:
        vals = pd.to_numeric(df_sl[s_col], errors="coerce").dropna()
        vals = vals[vals > 0]
        if not vals.empty:
            sleep_avg_h = float(vals.mean() / 3600.0)
            sleep_nights = int(len(vals))

# KPI-Cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    delta_txt = f"{hours_trend_pct:+.0f}% vs. 60-Tage-Schnitt" if hours_trend_pct is not None else "Basis wird aufgebaut"
    st.markdown(
        f'<div class="ap-card"><div class="ap-label">Umfang (30 Tage)</div><div class="ap-val">{hours_30:.1f} h</div><div class="ap-delta">{delta_txt}</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    rhr_delta = (
        f"{rhr_recent - rhr_baseline:+.1f} bpm vs. Jahres-Ruhepuls"
        if (rhr_recent is not None and rhr_baseline is not None)
        else "Keine Ruhepuls-Daten"
    )
    st.markdown(
        f'<div class="ap-card"><div class="ap-label">Ruhepuls (30 Tage)</div><div class="ap-val">{f"{rhr_recent:.0f} bpm" if rhr_recent else "–"}</div><div class="ap-delta">{rhr_delta}</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f'<div class="ap-card"><div class="ap-label">Kraft &amp; Athletik (30 Tage)</div><div class="ap-val">{strength_count_30} Einheiten</div><div class="ap-delta">Stütze für Gelenke &amp; Muskelaufbau</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    vo2_txt = f"VO2max (Sauerstoff-Aufnahme): {vo2_latest:.0f}" if vo2_latest else "VO2max noch nicht erfasst"
    sleep_val = f"{sleep_avg_h:.1f} h Schlaf" if sleep_avg_h else "Schlaf optional"
    st.markdown(
        f'<div class="ap-card"><div class="ap-label">Fitness &amp; Erholung</div><div class="ap-val">{sleep_val}</div><div class="ap-delta">{vo2_txt}</div></div>',
        unsafe_allow_html=True,
    )

# Nur 2 wertvolle Charts: 1) Multisport-Verlauf (inkl. Kraft), 2) Ruhepuls-Trend
ch1, ch2 = st.columns([1.35, 1])

with ch1:
    if not df_act.empty:
        df_act["Monat"] = df_act["Datum"].dt.to_period("M").dt.to_timestamp()
        monthly = df_act.groupby(["Monat", "Sport"], as_index=False)["Dauer_min"].sum()
        monthly["Stunden"] = monthly["Dauer_min"] / 60.0
        fig_m = px.bar(
            monthly,
            x="Monat",
            y="Stunden",
            color="Sport",
            barmode="stack",
            title="Monatlicher Trainingsumfang (alle Sportarten, Stunden)",
            template="plotly_dark",
        )
        fig_m.update_layout(paper_bgcolor="#111827", plot_bgcolor="#111827", margin=dict(t=42, b=20, l=10, r=10))
        st.plotly_chart(fig_m, use_container_width=True)
    else:
        st.info("Keine Aktivitäten im Zeitraum gefunden.")

with ch2:
    if not df_daily.empty and "restingHeartRate" in df_daily.columns:
        rhr_df = df_daily[["Datum", "restingHeartRate"]].copy()
        rhr_df["Ruhepuls"] = pd.to_numeric(rhr_df["restingHeartRate"], errors="coerce")
        rhr_df = rhr_df.dropna().query("Ruhepuls > 0")
        if not rhr_df.empty:
            rhr_df["Trend_14T"] = rhr_df["Ruhepuls"].rolling(14, min_periods=1).mean()
            fig_r = px.line(
                rhr_df,
                x="Datum",
                y=["Ruhepuls", "Trend_14T"],
                title="Herz-Kreislauf-Trend: Ruhepuls & 14-Tage-Glättung",
                template="plotly_dark",
            )
            fig_r.update_layout(paper_bgcolor="#111827", plot_bgcolor="#111827", margin=dict(t=42, b=20, l=10, r=10))
            st.plotly_chart(fig_r, use_container_width=True)
        else:
            st.info("Keine Ruhepuls-Verlaufsdaten vorhanden.")
    else:
        st.info("Ruhepuls-Verlauf aktuell nicht verfügbar.")

# Kurze Begriffserklärung (ohne Fachjargon-Hürde)
st.markdown(
    """
    <div class="ap-card ap-glossary">
      <strong>Kurz erklärt:</strong>
      <strong>Ruhepuls</strong> = Herzschläge pro Minute in Ruhe (niedrigerer Trend zeigt oft bessere Grundlagenfitness). ·
      <strong>VO2max</strong> = maximale Sauerstoffaufnahme (Fitness-Richtwert für Ausdauer). ·
      <strong>Aerober Trainingseffekt (TE)</strong> = Reiz für dein Herz-Kreislauf-System (ca. 2,0–3,9 = Aufbau, ≥ 4,0 = hohe Belastung). ·
      <strong>Schlaf</strong> ist optional und fließt nur ein, wenn die Uhr nachts getragen wurde.
    </div>
    """,
    unsafe_allow_html=True,
)

# Disziplin-Übersicht (kompakt)
sport_summary = {}
if not df_act.empty:
    for sp, grp in df_act.groupby("Sport"):
        d_m = float(grp["Distanz_m"].sum())
        t_s = float(grp["Dauer_s"].sum())
        item = {
            "einheiten": int(len(grp)),
            "stunden_365d": round(t_s / 3600.0, 1),
            "km_365d": round(d_m / 1000.0, 1) if d_m > 0 else None,
            "hf_schnitt": round(float(grp["HF_Schnitt"].mean()), 1) if grp["HF_Schnitt"].notna().any() else None,
            "aero_te_schnitt": round(float(grp["Aero_TE"].mean()), 2) if grp["Aero_TE"].notna().any() else None,
        }
        if sp == "Laufen":
            item["pace_schnitt"] = format_pace(d_m, t_s)
        sport_summary[sp] = item

payload_for_ai = {
    "athlet": ATHLETE_PROFILE,
    "zeitraum_tage": MAX_DAYS,
    "trend_30d": {
        "stunden": round(hours_30, 1),
        "veraenderung_vs_60d_schnitt_pct": round(hours_trend_pct, 1) if hours_trend_pct is not None else None,
        "ruhepuls_bpm": round(rhr_recent, 1) if rhr_recent is not None else None,
        "ruhepuls_jahresbasis_bpm": round(rhr_baseline, 1) if rhr_baseline is not None else None,
        "kraft_einheiten": strength_count_30,
        "vo2max": vo2_latest,
    },
    "schlaf_optional": {"stunden_schnitt": round(sleep_avg_h, 1) if sleep_avg_h else None, "naechte": sleep_nights},
    "alle_sportarten_365d": sport_summary,
}

st.markdown("### Coach-Briefing: Trends, Quick Wins & Anpassungen")
if st.button("Briefing aktualisieren", type="primary"):
    client = genai.Client(api_key=gemini_key)
    prompt = (
        "Du bist ein präziser Triathlon- und Performance-Coach. Antworte auf Deutsch, "
        "professionell und ohne unnötige Abkürzungen (erkläre Fachbegriffe kurz in Klammern). "
        "Nutze ausschließlich die JSON-Daten. Gliedere exakt in:\n"
        "1. Trend- & Formcheck (inkl. Hinweis auf Schlaf-Lücken, falls vorhanden)\n"
        "2. 3 Quick Wins (sofort umsetzbar)\n"
        "3. 4 Trainingsanpassungen (für Juni-Triathlon, Ironman-Perspektive & Muskelaufbau)\n\n"
        f"Zusatzfokus: {coach_focus}\n"
        f"Daten: {json.dumps(payload_for_ai, ensure_ascii=False)}"
    )

    available = []
    try:
        for m in client.models.list():
            short = (getattr(m, "name", "") or "").removeprefix("models/")
            if "gemini" in short.lower():
                available.append(short)
    except Exception:
        available = []

    candidates = list(
        dict.fromkeys(
            [m for m in available if "flash-lite" in m or "flash" in m] + available + GEMINI_MODELS
        )
    )

    response = None
    last_err = None
    for model_name in candidates:
        for attempt in range(3):
            try:
                response = client.models.generate_content(model=model_name, contents=prompt)
                break
            except errors.APIError as exc:
                last_err = exc
                code = getattr(exc, "code", None)
                if code == 503 or "503" in str(exc):
                    time.sleep(2 * (attempt + 1))
                    continue
                if code == 404 or "404" in str(exc):
                    break
                break
        if response is not None:
            break

    if response is None:
        st.error(f"Analyse aktuell nicht verfügbar ({last_err}).")
    else:
        st.markdown(f'<div class="ap-card">{response.text}</div>', unsafe_allow_html=True)
