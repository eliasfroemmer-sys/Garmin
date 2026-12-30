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
    page_title="Triathlon & Cardio Dashboard",
    page_icon="🏊",
    layout="wide",
)

st.title("Triathlon, Ausdauer & Herz-Kreislauf Dashboard")
st.caption("Nur echte Garmin-Personal-API-Daten – Fokus auf Laufen, Rad, Schwimmen, Herz & Erholung.")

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


def classify_sport(activity_type: str) -> str:
    t = (activity_type or "").lower()
    if any(k in t for k in ["run", "trail", "treadmill", "jog"]):
        return "Laufen"
    if any(k in t for k in ["cycl", "bike", "bik", "biking", "gravel", "mtb", "virtual_ride"]):
        return "Radfahren"
    if any(k in t for k in ["swim", "pool", "open_water"]):
        return "Schwimmen"
    if any(k in t for k in ["strength", "gym", "yoga", "core", "hiit"]):
        return "Kraft/Athletik"
    return "Sonstiges"


def format_pace_min_per_km(dist_m: float, dur_s: float) -> str | None:
    if not dist_m or dist_m <= 0 or not dur_s or dur_s <= 0:
        return None
    sec_per_km = dur_s / (dist_m / 1000.0)
    mins = int(sec_per_km // 60)
    secs = int(round(sec_per_km % 60))
    if secs == 60:
        mins += 1
        secs = 0
    return f"{mins}:{secs:02d} min/km"


with st.sidebar:
    st.header("Zeitraum & KI-Fokus")
    days = st.slider("Tage zurück", min_value=14, max_value=365, value=DEFAULT_DAYS, step=7)
    sport_filter = st.multiselect(
        "Sportarten filtern",
        options=["Laufen", "Radfahren", "Schwimmen", "Kraft/Athletik", "Sonstiges"],
        default=["Laufen", "Radfahren", "Schwimmen"],
    )
    focus = st.text_area(
        "KI-Fokus",
        value=(
            "Analysiere mein Triathlon-Training (Laufen, Radfahren, Schwimmen), "
            "Herz-Kreislauf-Belastung, Herzfrequenz und Erholung. "
            "Gib 3 konkrete Trainingstipps und eine realistische Einschätzung zur Form."
        ),
        height=130,
    )
    reload_btn = st.button("Daten neu laden", use_container_width=True)

if reload_btn:
    st.cache_data.clear()

token, token_err = fetch_garmin_token(garmin_key)
if token_err or not token:
    st.error(f"Garmin-Authentifizierung fehlgeschlagen: {token_err}")
    st.stop()

end_date = dt.date.today()
start_date = end_date - dt.timedelta(days=days - 1)
warnings: list[str] = []

# 1. Aktivitäten abrufen (Laufen, Rad, Schwimmen, Kraft etc.)
activity_rows: list[dict] = []
start_idx = 0
limit = 100
while start_idx < 500:
    payload, err = garmin_get(
        token,
        "/activitylist-service/activities/search/activities",
        {"start": start_idx, "limit": limit},
    )
    if err:
        warnings.append(err)
        break
    if not isinstance(payload, list) or not payload:
        break

    stop_paging = False
    for act in payload:
        raw_dt = act.get("startTimeLocal") or act.get("startTimeGMT") or ""
        try:
            act_date = dt.date.fromisoformat(str(raw_dt)[:10])
        except ValueError:
            continue
        if act_date < start_date:
            stop_paging = True
            continue
        if act_date <= end_date:
            activity_rows.append(act)

    if stop_paging or len(payload) < limit:
        break
    start_idx += limit

# 2. Daily Summaries (für Ruhepuls, Stress, Intensitätsminuten)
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

# 3. Schlaf (optional, da Uhr nicht immer getragen)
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

for w in warnings:
    st.warning(f"API-Hinweis: {w}")

# Aktivitäten-DataFrame aufbereiten
act_records = []
for a in activity_rows:
    a_type = a.get("activityType") or {}
    type_key = a_type.get("typeKey") if isinstance(a_type, dict) else str(a_type)
    sport = classify_sport(type_key)
    raw_dt = a.get("startTimeLocal") or a.get("startTimeGMT") or ""
    dist_m = float(a.get("distance") or 0.0)
    dur_s = float(a.get("duration") or 0.0)
    avg_hr = a.get("averageHR")
    max_hr = a.get("maxHR")
    te_aero = a.get("aerobicTrainingEffect")
    te_anaero = a.get("anaerobicTrainingEffect")
    elev_m = a.get("elevationGain")
    cals = a.get("calories")
    vo2 = a.get("vO2MaxValue")

    act_records.append(
        {
            "Datum": pd.to_datetime(str(raw_dt)[:10], errors="coerce"),
            "Sport": sport,
            "Einheit": a.get("activityName") or type_key or "Training",
            "Distanz_km": round(dist_m / 1000.0, 2),
            "Dauer_min": round(dur_s / 60.0, 1),
            "Dauer_s": dur_s,
            "Distanz_m": dist_m,
            "Ø_HF": pd.to_numeric(avg_hr, errors="coerce"),
            "Max_HF": pd.to_numeric(max_hr, errors="coerce"),
            "Aero_TE": pd.to_numeric(te_aero, errors="coerce"),
            "Anaero_TE": pd.to_numeric(te_anaero, errors="coerce"),
            "Höhenmeter": pd.to_numeric(elev_m, errors="coerce"),
            "Kalorien": pd.to_numeric(cals, errors="coerce"),
            "VO2max": pd.to_numeric(vo2, errors="coerce"),
        }
    )

df_act = pd.DataFrame(act_records)
if not df_act.empty:
    df_act = df_act.dropna(subset=["Datum"]).sort_values("Datum")
    if sport_filter:
        df_act = df_act[df_act["Sport"].isin(sport_filter)]

# Daily-DataFrame aufbereiten (Herz-Kreislauf & Stress)
df_daily = pd.DataFrame(daily_rows)
if not df_daily.empty:
    date_col = next(
        (c for c in ["calendarDate", "summaryDate", "date"] if c in df_daily.columns),
        None,
    )
    if date_col:
        df_daily["Datum"] = pd.to_datetime(df_daily[date_col], errors="coerce")
        df_daily = df_daily.dropna(subset=["Datum"]).sort_values("Datum")

# Schlaf-DataFrame (nur Tage mit echten Schlafwerten)
avg_sleep_h = None
sleep_days_count = 0
df_sleep = pd.DataFrame(sleep_rows)
if not df_sleep.empty:
    sec_col = next(
        (c for c in ["sleepTimeSeconds", "durationInSeconds", "totalSleepTimeInSeconds"] if c in df_sleep.columns),
        None,
    )
    if sec_col:
        valid_sleep = pd.to_numeric(df_sleep[sec_col], errors="coerce").dropna()
        valid_sleep = valid_sleep[valid_sleep > 0]
        if not valid_sleep.empty:
            avg_sleep_h = float(valid_sleep.mean() / 3600.0)
            sleep_days_count = int(len(valid_sleep))

if df_act.empty and df_daily.empty:
    st.error("Keine echten Trainings- oder Herz-Kreislauf-Daten im gewählten Zeitraum gefunden.")
    st.stop()

# --- TOP KPI-LEISTE ---
c1, c2, c3, c4, c5 = st.columns(5)

total_hours = df_act["Dauer_min"].sum() / 60.0 if not df_act.empty else 0.0
run_km = df_act.loc[df_act["Sport"] == "Laufen", "Distanz_km"].sum() if not df_act.empty else 0.0
bike_km = df_act.loc[df_act["Sport"] == "Radfahren", "Distanz_km"].sum() if not df_act.empty else 0.0
swim_km = df_act.loc[df_act["Sport"] == "Schwimmen", "Distanz_km"].sum() if not df_act.empty else 0.0

avg_rhr = None
if not df_daily.empty and "restingHeartRate" in df_daily.columns:
    rhr_vals = pd.to_numeric(df_daily["restingHeartRate"], errors="coerce").dropna()
    rhr_vals = rhr_vals[rhr_vals > 0]
    if not rhr_vals.empty:
        avg_rhr = float(rhr_vals.mean())

latest_vo2 = None
if not df_act.empty and df_act["VO2max"].notna().any():
    latest_vo2 = float(df_act["VO2max"].dropna().iloc[-1])

c1.metric("Trainingszeit", f"{total_hours:.1f} h")
c2.metric("Laufen", f"{run_km:.1f} km")
c3.metric("Radfahren", f"{bike_km:.1f} km")
c4.metric("Schwimmen", f"{swim_km:.2f} km")
c5.metric(
    "Ø Ruhepuls / VO2max",
    f"{avg_rhr:.0f} bpm" if avg_rhr is not None else "–",
    delta=f"VO2max {latest_vo2:.0f}" if latest_vo2 is not None else None,
)

# --- TABS FÜR SPORT & HERZ-KREISLAUF ---
tab1, tab2, tab3 = st.tabs(
    ["Triathlon-Training", "Herz & Kreislauf", "Letzte Einheiten"]
)

with tab1:
    if df_act.empty:
        st.info("Keine Aktivitäten für den gewählten Filter/Zeitraum gefunden.")
    else:
        df_act["Woche"] = df_act["Datum"].dt.to_period("W").apply(lambda r: r.start_time)
        weekly_hours = (
            df_act.groupby(["Woche", "Sport"], as_index=False)["Dauer_min"].sum()
        )
        weekly_hours["Stunden"] = weekly_hours["Dauer_min"] / 60.0

        fig_vol = px.bar(
            weekly_hours,
            x="Woche",
            y="Stunden",
            color="Sport",
            title="Wöchentliches Trainingsvolumen (Stunden nach Disziplin)",
            barmode="stack",
        )
        st.plotly_chart(fig_vol, use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            dist_by_sport = df_act.groupby("Sport", as_index=False)["Distanz_km"].sum()
            fig_dist = px.bar(
                dist_by_sport,
                x="Sport",
                y="Distanz_km",
                color="Sport",
                title="Gesamtdistanz nach Disziplin (km)",
            )
            st.plotly_chart(fig_dist, use_container_width=True)
        with col_r:
            hr_df = df_act.dropna(subset=["Ø_HF"])
            if not hr_df.empty:
                fig_hr_sport = px.scatter(
                    hr_df,
                    x="Datum",
                    y="Ø_HF",
                    color="Sport",
                    size="Dauer_min",
                    hover_data=["Einheit", "Distanz_km", "Aero_TE"],
                    title="Trainings-Herzfrequenz & Dauer je Einheit",
                )
                st.plotly_chart(fig_hr_sport, use_container_width=True)
            else:
                st.info("Keine Herzfrequenz-Daten in den Aktivitäten vorhanden.")

with tab2:
    col_h1, col_h2 = st.columns(2)
    with col_h1:
        if not df_daily.empty and "restingHeartRate" in df_daily.columns:
            rhr_df = df_daily[["Datum", "restingHeartRate"]].copy()
            rhr_df["restingHeartRate"] = pd.to_numeric(rhr_df["restingHeartRate"], errors="coerce")
            rhr_df = rhr_df.dropna().query("restingHeartRate > 0")
            if not rhr_df.empty:
                fig_rhr = px.line(
                    rhr_df,
                    x="Datum",
                    y="restingHeartRate",
                    title="Verlauf Ruhepuls (bpm)",
                )
                st.plotly_chart(fig_rhr, use_container_width=True)
            else:
                st.info("Keine Ruhepuls-Werte im Zeitraum.")
        else:
            st.info("Ruhepuls in Daily Summaries nicht enthalten.")

    with col_h2:
        if not df_daily.empty and "averageStressLevel" in df_daily.columns:
            stress_df = df_daily[["Datum", "averageStressLevel"]].copy()
            stress_df["averageStressLevel"] = pd.to_numeric(stress_df["averageStressLevel"], errors="coerce")
            stress_df = stress_df.dropna().query("averageStressLevel > 0")
            if not stress_df.empty:
                fig_stress = px.line(
                    stress_df,
                    x="Datum",
                    y="averageStressLevel",
                    title="Ø Stress-Level pro Tag",
                )
                st.plotly_chart(fig_stress, use_container_width=True)
            else:
                st.info("Keine Stress-Werte im Zeitraum.")
        else:
            st.info("Stress-Daten in Daily Summaries nicht enthalten.")

    if avg_sleep_h is not None:
        st.caption(
            f"Schlaf (optional, nur getragene Nächte): Ø **{avg_sleep_h:.1f} h** "
            f"aus **{sleep_days_count}** erfassten Nächten im Zeitraum."
        )
    else:
        st.caption("Schlaf: Keine aufgezeichneten Nächte im Zeitraum (Uhr ggf. nicht getragen).")

with tab3:
    if df_act.empty:
        st.info("Keine Einheiten gefunden.")
    else:
        display_df = df_act.sort_values("Datum", ascending=False)[
            ["Datum", "Sport", "Einheit", "Distanz_km", "Dauer_min", "Ø_HF", "Max_HF", "Aero_TE", "Höhenmeter"]
        ].copy()
        display_df["Datum"] = display_df["Datum"].dt.strftime("%Y-%m-%d")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

# --- GEMINI COACH AUS ECHTEN DATEN ---
st.divider()
st.subheader("KI-Trainingsanalyse & Prognose (Gemini Coach)")

sport_summary = {}
if not df_act.empty:
    for sport_name, grp in df_act.groupby("Sport"):
        d_m = float(grp["Distanz_m"].sum())
        t_s = float(grp["Dauer_s"].sum())
        entry = {
            "einheiten": int(len(grp)),
            "distanz_km": round(d_m / 1000.0, 2),
            "stunden": round(t_s / 3600.0, 2),
            "o_hf": round(float(grp["Ø_HF"].mean()), 1) if grp["Ø_HF"].notna().any() else None,
            "o_aero_te": round(float(grp["Aero_TE"].mean()), 2) if grp["Aero_TE"].notna().any() else None,
        }
        if sport_name == "Laufen":
            entry["o_pace"] = format_pace_min_per_km(d_m, t_s)
        sport_summary[sport_name] = entry

coach_payload = {
    "zeitraum_tage": days,
    "von": start_date.isoformat(),
    "bis": end_date.isoformat(),
    "disziplinen": sport_summary,
    "herz_kreislauf": {
        "o_ruhepuls_bpm": round(avg_rhr, 1) if avg_rhr is not None else None,
        "letzter_vo2max": round(latest_vo2, 1) if latest_vo2 is not None else None,
    },
    "schlaf_optional": {
        "o_stunden": round(avg_sleep_h, 2) if avg_sleep_h is not None else None,
        "erfasste_naechte": sleep_days_count,
    },
}

if st.button("Triathlon-Analyse & Tipps generieren", type="primary"):
    client = genai.Client(api_key=gemini_key)
    prompt = (
        "Du bist ein erfahrener Triathlon- und Ausdauer-Coach mit Fokus auf Herz-Kreislauf-Gesundheit. "
        "Nutze AUSSCHLIESSLICH die folgenden echten JSON-Daten (keine erfundenen Werte). "
        "Schlafdaten sind optional, weil die Uhr nicht immer getragen wird. "
        "Antworte klar strukturiert auf Deutsch:\n"
        "1. Form- & Belastungscheck (Laufen, Rad, Schwimmen)\n"
        "2. Herz-Kreislauf & Erholung\n"
        "3. 3 konkrete Trainingstipps für die nächsten Wochen\n\n"
        f"Fokus: {focus}\n"
        f"Daten: {json.dumps(coach_payload, ensure_ascii=False)}"
    )

    available_models: list[str] = []
    try:
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            short = name.removeprefix("models/")
            if "gemini" in short.lower():
                available_models.append(short)
    except Exception:
        available_models = []

    preferred = [
        m for m in available_models if "flash-lite" in m or "flash" in m
    ] or available_models
    candidates = list(dict.fromkeys(preferred + GEMINI_MODELS))

    response = None
    used_model = None
    last_err = None

    for model_name in candidates:
        for attempt in range(3):
            try:
                response = client.models.generate_content(model=model_name, contents=prompt)
                used_model = model_name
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
        st.error(f"Kein passendes Gemini-Modell verfügbar (Fehler: {last_err})")
        if available_models:
            st.caption("Gefundene Modelle: " + ", ".join(available_models[:10]))
    else:
        st.caption(f"Analysiert mit: {used_model}")
        st.markdown(response.text)
