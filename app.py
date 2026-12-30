import datetime as dt
import json
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from google import genai
from google.genai import errors

BASE_URL = "https://personal.connectapi.garmin.com"
TOKEN_URL = f"{BASE_URL}/personalapitoken-service/personal-api/personal-api-key/token"

MAX_DAYS = 365  # Fester maximaler Zeitraum (12 Monate) für Trend- & Basislinien-Vergleich
GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]

ATHLETE_PROFILE = {
    "alter": 26,
    "ziel_kurzfristig": "Olympische Distanz Triathlon (Juni)",
    "ziel_langfristig": "Ironman in 2–3 Jahren",
    "nebenziele": "Herz-Kreislauf-Gesundheit, Fitness & Muskelaufbau",
}

st.set_page_config(
    page_title="ApexPulse · Performance OS",
    page_icon="◆",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at 15% 10%, #101d35 0%, #070b14 55%, #05080f 100%);
        color: #eef2f7;
      }
      .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1320px; }
      .bento-hero {
        background: rgba(15, 23, 42, 0.72);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(94, 234, 212, 0.16);
        border-radius: 18px;
        padding: 20px 26px;
        margin-bottom: 16px;
      }
      .bento-kicker {
        font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
        color: #2dd4bf; font-weight: 700; margin-bottom: 4px;
      }
      .bento-headline { font-size: 1.7rem; font-weight: 700; color: #f8fafc; margin: 0; }
      .bento-sub { color: #94a3b8; font-size: 0.92rem; margin-top: 6px; }
      .bento-card {
        background: rgba(15, 23, 42, 0.68);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 16px;
        padding: 16px 18px;
        margin-bottom: 12px;
      }
      .bento-label {
        font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
        color: #94a3b8; font-weight: 600;
      }
      .bento-val { font-size: 1.65rem; font-weight: 700; color: #f8fafc; margin-top: 4px; }
      .bento-delta { font-size: 0.82rem; color: #2dd4bf; margin-top: 4px; }
      .day-pill {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 12px 10px;
        text-align: center;
        min-height: 92px;
      }
      .day-name { font-size: 0.7rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.08em; }
      .day-type { font-size: 0.95rem; font-weight: 700; margin-top: 6px; }
      .day-detail { font-size: 0.74rem; color: #cbd5e1; margin-top: 4px; line-height: 1.3; }
      .glossary { font-size: 0.82rem; color: #cbd5e1; line-height: 1.5; }
    </style>
    """,
    unsafe_allow_html=True,
)

garmin_key = st.secrets.get("GARMIN_API_KEY", "").strip()
gemini_key = st.secrets.get("GEMINI_API_KEY", "").strip()
if not garmin_key or not gemini_key:
    st.error("Konfiguration unvollständig: API-Zugänge fehlen in den App-Secrets.")
    st.stop()


def _extract_jwt(raw: str) -> str | None:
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
                j = _extract_jwt(data)
                if j:
                    return j, None
        except ValueError:
            j = _extract_jwt(resp.text)
            if j:
                return j, None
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
    chunks, cur = [], start
    while cur <= end:
        c_end = min(cur + dt.timedelta(days=max_days - 1), end)
        chunks.append((cur.isoformat(), c_end.isoformat()))
        cur = c_end + dt.timedelta(days=1)
    return chunks


def classify_sport(activity_type: str) -> str:
    t = (activity_type or "").lower()
    if any(k in t for k in ["run", "trail", "treadmill", "jog"]):
        return "Laufen"
    if any(k in t for k in ["cycl", "bike", "biking", "gravel", "mtb", "virtual_ride"]):
        return "Radfahren"
    if any(k in t for k in ["swim", "pool", "open_water"]):
        return "Schwimmen"
    if any(k in t for k in ["strength", "gym", "yoga", "core", "hiit", "calisthenics", "pilates"]):
        return "Kraft & Athletik"
    return "Weitere Sportarten"


def format_pace(dist_m: float, dur_s: float) -> str | None:
    if dist_m <= 0 or dur_s <= 0:
        return None
    m, s = divmod(int(round(dur_s / (dist_m / 1000.0))), 60)
    if s == 60:
        m, s = m + 1, 0
    return f"{m}:{s:02d} min/km"


end_date = dt.date.today()
start_date = end_date - dt.timedelta(days=MAX_DAYS - 1)

with st.sidebar:
    st.markdown("### ApexPulse Steuerung")
    coach_focus = st.text_area(
        "Persönlicher Fokus (optional)",
        value="Stabile Grundlage für die Olympische Distanz im Juni plus nachhaltiger Muskelaufbau.",
        height=95,
    )
    if st.button("Live synchronisieren", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Zeitraum: {start_date.strftime('%d.%m.%Y')} – {end_date.strftime('%d.%m.%Y')} (365 Tage, alle Sportarten)")

token, token_err = fetch_garmin_token(garmin_key)
if token_err or not token:
    st.error(token_err or "Synchronisation fehlgeschlagen.")
    st.stop()

# Aktivitäten laden (alle Disziplinen + GPS-Koordinaten, falls vorhanden)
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
            "lat": pd.to_numeric(a.get("startLatitude"), errors="coerce"),
            "lon": pd.to_numeric(a.get("startLongitude"), errors="coerce"),
        }
    )

df_act = pd.DataFrame(records).dropna(subset=["Datum"]).sort_values("Datum") if records else pd.DataFrame()
df_daily = pd.DataFrame(daily_rows)
if not df_daily.empty:
    d_col = next((c for c in ["calendarDate", "summaryDate", "date"] if c in df_daily.columns), None)
    if d_col:
        df_daily["Datum"] = pd.to_datetime(df_daily[d_col], errors="coerce")
        df_daily = df_daily.dropna(subset=["Datum"]).sort_values("Datum")

# Trends (30 Tage vs. Vorperiode)
cutoff_30 = pd.Timestamp(end_date - dt.timedelta(days=29))
cutoff_90 = pd.Timestamp(end_date - dt.timedelta(days=89))

hours_30 = df_act[df_act["Datum"] >= cutoff_30]["Dauer_min"].sum() / 60.0 if not df_act.empty else 0.0
hours_prev = (
    df_act[(df_act["Datum"] >= cutoff_90) & (df_act["Datum"] < cutoff_30)]["Dauer_min"].sum() / 60.0
    if not df_act.empty
    else 0.0
)
hours_trend_pct = ((hours_30 - (hours_prev / 2.0)) / (hours_prev / 2.0) * 100.0) if hours_prev > 0 else None

rhr_recent, rhr_base = None, None
if not df_daily.empty and "restingHeartRate" in df_daily.columns:
    rhr_s = pd.to_numeric(df_daily["restingHeartRate"], errors="coerce")
    mr = rhr_s[df_daily["Datum"] >= cutoff_30].dropna()
    mr = mr[mr > 0]
    mb = rhr_s.dropna()
    mb = mb[mb > 0]
    rhr_recent = float(mr.mean()) if not mr.empty else None
    rhr_base = float(mb.mean()) if not mb.empty else None

vo2_latest = float(df_act["VO2max"].dropna().iloc[-1]) if (not df_act.empty and df_act["VO2max"].notna().any()) else None
strength_30 = int(df_act[(df_act["Datum"] >= cutoff_30) & (df_act["Sport"] == "Kraft & Athletik")].shape[0]) if not df_act.empty else 0

sleep_avg_h, sleep_nights = None, 0
if sleep_rows:
    df_sl = pd.DataFrame(sleep_rows)
    s_col = next((c for c in ["sleepTimeSeconds", "durationInSeconds", "totalSleepTimeInSeconds"] if c in df_sl.columns), None)
    if s_col:
        vals = pd.to_numeric(df_sl[s_col], errors="coerce").dropna()
        vals = vals[vals > 0]
        if not vals.empty:
            sleep_avg_h, sleep_nights = float(vals.mean() / 3600.0), int(len(vals))

# Einfacher transparenter Belastungs-/Readiness-Index (0–100) aus Ruhepuls-Drift & Umfang
form_score = 72
if rhr_recent is not None and rhr_base is not None:
    form_score += int(round((rhr_base - rhr_recent) * 4))
if hours_trend_pct is not None:
    if -15 <= hours_trend_pct <= 20:
        form_score += 8
    elif hours_trend_pct > 30:
        form_score -= 10
form_score = max(30, min(98, form_score))

if rhr_recent is not None and rhr_base is not None and rhr_recent <= rhr_base:
    hero_msg = "Dein Herz-Kreislauf-System ist stabil auf Kurs."
else:
    hero_msg = "Achte auf aktive Erholung und sauberen Grundlagenaufbau."

st.markdown(
    f"""
    <div class="bento-hero">
      <div class="bento-kicker">ApexPulse · Multisport Performance OS</div>
      <div class="bento-headline">{hero_msg}</div>
      <div class="bento-sub">
        Ziel: Olympische Distanz (Juni) &amp; Ironman (2–3 Jahre) · Alle Sportarten der letzten 365 Tage
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- ROW 1: BENTO KPIs ---
k1, k2, k3, k4 = st.columns(4)
with k1:
    dt_txt = f"{hours_trend_pct:+.0f}% vs. 60-Tage-Schnitt" if hours_trend_pct is not None else "Basisaufbau"
    st.markdown(
        f'<div class="bento-card"><div class="bento-label">Umfang (30 Tage)</div><div class="bento-val">{hours_30:.1f} h</div><div class="bento-delta">{dt_txt}</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    rd = f"{rhr_recent - rhr_base:+.1f} bpm vs. Jahresbasis" if (rhr_recent and rhr_base) else "Keine Basisdaten"
    st.markdown(
        f'<div class="bento-card"><div class="bento-label">Ruhepuls (30 Tage)</div><div class="bento-val">{f"{rhr_recent:.0f} bpm" if rhr_recent else "–"}</div><div class="bento-delta">{rd}</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f'<div class="bento-card"><div class="bento-label">Kraft &amp; Athletik (30 T.)</div><div class="bento-val">{strength_30} Einheiten</div><div class="bento-delta">Basis für Muskelaufbau &amp; Gelenke</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    sl_val = f"{sleep_avg_h:.1f} h" if sleep_avg_h else "Optional"
    vo2_txt = f"VO2max: {vo2_latest:.0f}" if vo2_latest else f"{sleep_nights} Schlafnächte erfasst"
    st.markdown(
        f'<div class="bento-card"><div class="bento-label">Erholung &amp; Fitness</div><div class="bento-val">{sl_val}</div><div class="bento-delta">{vo2_txt}</div></div>',
        unsafe_allow_html=True,
    )

# --- ROW 2: GAUGE + MULTISPORT-CHARTS + KARTE ---
g_col, m_col, map_col = st.columns([0.85, 1.35, 1.15])

with g_col:
    fig_g = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=form_score,
            title={"text": "Form- & Erholungsindex", "font": {"size": 14, "color": "#e2e8f0"}},
            number={"font": {"size": 42, "color": "#2dd4bf"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                "bar": {"color": "#2dd4bf"},
                "bgcolor": "#0f172a",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "rgba(248,113,113,0.2)"},
                    {"range": [50, 75], "color": "rgba(251,191,36,0.2)"},
                    {"range": [75, 100], "color": "rgba(45,212,191,0.22)"},
                ],
            },
        )
    )
    fig_g.update_layout(
        paper_bgcolor="rgba(15,23,42,0.68)",
        height=310,
        margin=dict(t=45, b=10, l=22, r=22),
    )
    st.plotly_chart(fig_g, use_container_width=True)

with m_col:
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
            title="Monatlicher Umfang (alle Sportarten, h)",
            template="plotly_dark",
            color_discrete_map={
                "Laufen": "#2dd4bf",
                "Radfahren": "#38bdf8",
                "Schwimmen": "#818cf8",
                "Kraft & Athletik": "#fbbf24",
                "Weitere Sportarten": "#94a3b8",
            },
        )
        fig_m.update_layout(
            paper_bgcolor="rgba(15,23,42,0.68)",
            plot_bgcolor="rgba(15,23,42,0)",
            height=310,
            margin=dict(t=42, b=15, l=10, r=10),
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(fig_m, use_container_width=True)
    else:
        st.info("Keine Aktivitäten im Zeitraum.")

with map_col:
    geo_df = df_act.dropna(subset=["lat", "lon"]) if not df_act.empty else pd.DataFrame()
    if not geo_df.empty:
        fig_map = px.scatter_mapbox(
            geo_df,
            lat="lat",
            lon="lon",
            color="Sport",
            size="Dauer_min",
            hover_name="Einheit",
            hover_data={"Distanz_km": True, "Dauer_min": True, "lat": False, "lon": False},
            zoom=10,
            height=310,
            title="Aktivitäts-Karte (Startpunkte)",
        )
        fig_map.update_layout(
            mapbox_style="carto-darkmatter",
            paper_bgcolor="rgba(15,23,42,0.68)",
            margin=dict(t=42, b=8, l=6, r=6),
            showlegend=False,
        )
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.markdown(
            '<div class="bento-card" style="height:310px;display:flex;align-items:center;justify-content:center;text-align:center;">'
            '<div><div class="bento-label">Aktivitäts-Karte</div>'
            '<div style="color:#94a3b8;font-size:0.88rem;margin-top:8px;">Keine GPS-Startkoordinaten für diesen Zeitraum geliefert.</div></div></div>',
            unsafe_allow_html=True,
        )

# --- ROW 3: RUHEPULS-TREND ---
if not df_daily.empty and "restingHeartRate" in df_daily.columns:
    rhr_df = df_daily[["Datum", "restingHeartRate"]].copy()
    rhr_df["Ruhepuls"] = pd.to_numeric(rhr_df["restingHeartRate"], errors="coerce")
    rhr_df = rhr_df.dropna().query("Ruhepuls > 0")
    if not rhr_df.empty:
        rhr_df["14-Tage-Trend"] = rhr_df["Ruhepuls"].rolling(14, min_periods=1).mean()
        fig_r = px.line(
            rhr_df,
            x="Datum",
            y=["Ruhepuls", "14-Tage-Trend"],
            title="Herz-Kreislauf-Entwicklung: Ruhepuls & 14-Tage-Glättung",
            template="plotly_dark",
            color_discrete_sequence=["rgba(56,189,248,0.45)", "#2dd4bf"],
        )
        fig_r.update_layout(
            paper_bgcolor="rgba(15,23,42,0.68)",
            plot_bgcolor="rgba(15,23,42,0)",
            height=260,
            margin=dict(t=40, b=16, l=10, r=10),
        )
        st.plotly_chart(fig_r, use_container_width=True)

st.markdown(
    """
    <div class="bento-card glossary">
      <strong>Kurz erklärt:</strong>
      <strong>Ruhepuls</strong> = Schläge pro Minute in Ruhe (sinkender Trend spricht für bessere Grundlagenfitness). ·
      <strong>VO2max</strong> = maximale Sauerstoffaufnahme als Richtwert deiner Ausdauer. ·
      <strong>Form- &amp; Erholungsindex</strong> = vereinfachte Einschätzung aus Ruhepuls-Abweichung und Umfangs-Trend (keine medizinische Diagnose).
    </div>
    """,
    unsafe_allow_html=True,
)

# --- ROW 4: EMPFOHLENE WOCHENSTRUKTUR ---
st.markdown("### Empfohlene Wochenstruktur (Richtwert für Olympische Distanz + Kraft)")
week_cols = st.columns(7)
week_plan = [
    ("Mo", "Ruhe / Mobilität", "Regeneration & 15 Min. Hüfte/Rücken", "#94a3b8"),
    ("Di", "Laufen · Intervall", "Kurze zügige Abschnitte + Ein-/Auslaufen", "#2dd4bf"),
    ("Mi", "Schwimmen", "Technik, Wassergefühl & lockere Züge", "#818cf8"),
    ("Do", "Kraft & Athletik", "Ganzkörper (Beine, Rumpf, Oberkörper)", "#fbbf24"),
    ("Fr", "Rad · Locker", "Grundlage im Wohlfühlpuls", "#38bdf8"),
    ("Sa", "Long Run / Kombi", "Lockerer Dauerlauf oder kurzes Koppeln", "#2dd4bf"),
    ("So", "Rad · Ausdauer", "Längere ruhige Einheit oder Pause", "#38bdf8"),
]
for col, (day, title, detail, color) in zip(week_cols, week_plan):
    with col:
        st.markdown(
            f'<div class="day-pill"><div class="day-name">{day}</div>'
            f'<div class="day-type" style="color:{color};">{title}</div>'
            f'<div class="day-detail">{detail}</div></div>',
            unsafe_allow_html=True,
        )

# --- ROW 5: GEMINI COACH (QUICK WINS & DISZIPLIN-TIPPS) ---
st.markdown("### KI-Coach: Konkrete Empfehlungen für nächste Woche")

sport_summary = {}
if not df_act.empty:
    for sp, grp in df_act.groupby("Sport"):
        dm, ts = float(grp["Distanz_m"].sum()), float(grp["Dauer_s"].sum())
        entry = {
            "einheiten": int(len(grp)),
            "stunden_365d": round(ts / 3600.0, 1),
            "km_365d": round(dm / 1000.0, 1) if dm > 0 else None,
            "hf_schnitt": round(float(grp["HF_Schnitt"].mean()), 1) if grp["HF_Schnitt"].notna().any() else None,
        }
        if sp == "Laufen":
            entry["pace_schnitt"] = format_pace(dm, ts)
        sport_summary[sp] = entry

payload_for_ai = {
    "athlet": ATHLETE_PROFILE,
    "trend_30d": {
        "stunden": round(hours_30, 1),
        "veraenderung_pct": round(hours_trend_pct, 1) if hours_trend_pct is not None else None,
        "ruhepuls_bpm": round(rhr_recent, 1) if rhr_recent else None,
        "ruhepuls_jahresbasis_bpm": round(rhr_base, 1) if rhr_base else None,
        "kraft_einheiten": strength_30,
        "vo2max": vo2_latest,
    },
    "schlaf_optional": {"stunden": round(sleep_avg_h, 1) if sleep_avg_h else None, "naechte": sleep_nights},
    "alle_sportarten_365d": sport_summary,
}

if st.button("Wochen-Empfehlungen & Disziplin-Tipps generieren", type="primary"):
    client = genai.Client(api_key=gemini_key)
    prompt = (
        "Du bist ein praxisnaher Triathlon- und Fitness-Coach. Antworte klar, motivierend "
        "und auf Deutsch ohne unnötige Abkürzungen. Nutze ausschließlich diese Daten:\n"
        f"{json.dumps(payload_for_ai, ensure_ascii=False)}\n"
        f"Zusatzfokus: {coach_focus}\n\n"
        "Gliedere exakt in:\n"
        "1. **3 Quick Wins** für nächste Woche\n"
        "2. **Laufen** – was konkret anpassen\n"
        "3. **Radfahren** – was konkret anpassen\n"
        "4. **Schwimmen** – was konkret anpassen\n"
        "5. **Kraft & Erholung** – Balance für Muskelaufbau & Juni-Triathlon"
    )

    available = []
    try:
        for m in client.models.list():
            s = (getattr(m, "name", "") or "").removeprefix("models/")
            if "gemini" in s.lower():
                available.append(s)
    except Exception:
        available = []

    candidates = list(dict.fromkeys([m for m in available if "flash-lite" in m or "flash" in m] + available + GEMINI_MODELS))
    response, last_err = None, None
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
        st.error(f"Analyse gerade nicht verfügbar ({last_err}).")
    else:
        st.markdown(f'<div class="bento-card">{response.text}</div>', unsafe_allow_html=True)
