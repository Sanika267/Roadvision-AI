
# app.py
import io
from datetime import datetime
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st
from PIL import Image
from streamlit_geolocation import streamlit_geolocation

from src.detector import RoadDamageDetector
from src.priority import calculate_priority

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
LOG_FILE = LOG_DIR / "damage_log.csv"
LOG_COLUMNS = [
    "timestamp", "latitude", "longitude", "class", "confidence",
    "priority", "score", "traffic", "severity",
]

st.set_page_config(
    page_title="Roadvision AI",
    page_icon="🛣️",
    layout="wide",
)

# --------------------------------
# CUSTOM CSS
# --------------------------------

# --------------------------------
# THEME (dark / light)
# --------------------------------

st.sidebar.toggle("🌙 Dark mode", value=True, key="dark_mode")
DARK_MODE = st.session_state.get("dark_mode", True)

THEME_VARS = """
:root {
    --app-bg: radial-gradient(circle at top left, #1e293b 0%, #0f172a 45%, #020617 100%);
    --text: #e2e8f0;
    --heading: #f8fafc;
    --muted: #94a3b8;
    --card-bg: rgba(15, 23, 42, 0.7);
    --card-border: rgba(148, 163, 184, 0.18);
    --sidebar-bg: linear-gradient(180deg, #0b1120, #111827);
    --sidebar-border: rgba(148, 163, 184, 0.15);
    --hero-bg: linear-gradient(135deg, rgba(34, 211, 238, 0.15), rgba(99, 102, 241, 0.18));
    --hero-border: rgba(125, 211, 252, 0.25);
    --accent-a: #22d3ee;
    --accent-b: #a78bfa;
    --kpi-sub: #64748b;
    --shadow: rgba(0, 0, 0, 0.35);
    --uploader-bg: rgba(15, 23, 42, 0.6);
}
"""

LIGHT_VARS = """
:root {
    --app-bg: radial-gradient(circle at top left, #ffffff 0%, #f1f5f9 50%, #e0f2fe 100%);
    --text: #0f172a;
    --heading: #0f172a;
    --muted: #475569;
    --card-bg: rgba(255, 255, 255, 0.92);
    --card-border: rgba(15, 23, 42, 0.12);
    --sidebar-bg: linear-gradient(180deg, #ffffff, #f1f5f9);
    --sidebar-border: rgba(15, 23, 42, 0.1);
    --hero-bg: linear-gradient(135deg, rgba(8, 145, 178, 0.12), rgba(79, 70, 229, 0.12));
    --hero-border: rgba(8, 145, 178, 0.3);
    --accent-a: #0891b2;
    --accent-b: #7c3aed;
    --kpi-sub: #94a3b8;
    --shadow: rgba(15, 23, 42, 0.08);
    --uploader-bg: rgba(255, 255, 255, 0.9);
}
"""

BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background: var(--app-bg); color: var(--text); }
.stApp p, .stApp label, .stApp li,
.stApp h2, .stApp h3,
[data-testid="stMarkdownContainer"] p { color: var(--text); }

[data-testid="stSidebar"] {
    background: var(--sidebar-bg);
    border-right: 1px solid var(--sidebar-border);
}
[data-testid="stSidebar"] * { color: var(--text); }

#MainMenu, footer { visibility: hidden; }

.hero {
    padding: 1.6rem 2rem;
    border-radius: 20px;
    background: var(--hero-bg);
    border: 1px solid var(--hero-border);
    box-shadow: 0 10px 40px var(--shadow);
    margin-bottom: 1.2rem;
}
.hero h1 {
    font-weight: 800;
    margin: 0;
    background: linear-gradient(90deg, var(--accent-a), var(--accent-b));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { margin: 0.4rem 0 0; color: var(--muted); }

.kpi {
    padding: 1.1rem 1.2rem;
    border-radius: 16px;
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    box-shadow: 0 6px 24px var(--shadow);
    transition: transform 0.2s, border-color 0.2s;
    margin-bottom: 0.8rem;
}
.kpi:hover { transform: translateY(-3px); border-color: var(--accent-a); }
.kpi .label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
.kpi .value { font-size: 1.9rem; font-weight: 800; color: var(--heading); }
.kpi .sub { font-size: 0.8rem; color: var(--kpi-sub); }

.badge { display: inline-block; padding: 0.25rem 0.75rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
.badge-high { background: rgba(239, 68, 68, 0.15); color: #dc2626; border: 1px solid rgba(239, 68, 68, 0.4); }
.badge-medium { background: rgba(245, 158, 11, 0.15); color: #b45309; border: 1px solid rgba(245, 158, 11, 0.4); }
.badge-low { background: rgba(34, 197, 94, 0.15); color: #15803d; border: 1px solid rgba(34, 197, 94, 0.4); }

.section-title {
    font-size: 1.3rem;
    font-weight: 700;
    margin: 1.6rem 0 0.8rem;
    padding-left: 0.7rem;
    border-left: 4px solid var(--accent-a);
    color: var(--heading);
}

.stButton > button {
    background: linear-gradient(90deg, #06b6d4, #6366f1);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.6rem 1.4rem;
    font-weight: 600;
    box-shadow: 0 8px 20px rgba(99, 102, 241, 0.35);
    transition: transform 0.15s, filter 0.15s;
}
.stButton > button:hover { filter: brightness(1.1); transform: translateY(-1px); color: white; border: none; }

[data-testid="stFileUploader"] section {
    border: 2px dashed var(--accent-a);
    border-radius: 16px;
    background: var(--uploader-bg);
}
"""

theme_vars = THEME_VARS if DARK_MODE else LIGHT_VARS
st.markdown(f"<style>{theme_vars}{BASE_CSS}</style>", unsafe_allow_html=True)
# --------------------------------
# HELPERS
# --------------------------------

@st.cache_resource
def load_detector():
    # Loads the YOLO model once and reuses it for every upload
    return RoadDamageDetector()


def kpi(label, value, sub=""):
    st.markdown(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def priority_badge(priority):
    text = str(priority)
    lower = text.lower()
    if "high" in lower:
        css = "badge-high"
    elif "medium" in lower:
        css = "badge-medium"
    else:
        css = "badge-low"
    return f'<span class="badge {css}">{text}</span>'


def color_for(priority):
    lower = str(priority).lower()
    if "high" in lower:
        return [239, 68, 68, 200]
    if "medium" in lower:
        return [245, 158, 11, 200]
    return [34, 197, 94, 200]


def load_log():
    if LOG_FILE.exists():
        return pd.read_csv(LOG_FILE)
    return pd.DataFrame(columns=LOG_COLUMNS)


def append_log(rows):
    LOG_DIR.mkdir(exist_ok=True)
    df = pd.DataFrame(rows, columns=LOG_COLUMNS)
    df.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)


# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.markdown("## 🛣️ Roadvision AI")
page = st.sidebar.radio(
    "Navigate",
    ["🔍 Damage Detection", "📑 Reports", "🗺️ Live Damage Map"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.caption("Model: YOLO11n · Detects potholes, cracks and manholes")


# --------------------------------
# PAGE 1: DETECTION + ANALYSIS
# --------------------------------

def render_detection():
    st.markdown(
        '<div class="hero"><h1>Road Damage Detection</h1>'
        '<p>Upload a road image to detect potholes, cracks and manholes, '
        'then review the analysis below.</p></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([3, 2])

    with left:
        uploaded = st.file_uploader(
            "Upload road image", type=["jpg", "jpeg", "png"]
        )

    with right:
        c1, c2 = st.columns(2)
        traffic = c1.selectbox("Traffic Level", ["Low", "Medium", "High"], index=1)
        severity = c2.selectbox("Observed Severity", ["Low", "Medium", "High"], index=1)
        c3, c4 = st.columns(2)
        lat = c3.number_input("Latitude", value=0.0, format="%.6f")
        lon = c4.number_input("Longitude", value=0.0, format="%.6f")
        st.caption("Enter the location so this report appears on the live map.")

    if uploaded is None:
        st.info("Upload an image to begin.")
        return

    st.image(uploaded, caption="Uploaded Road Image", width="stretch")

    if st.button("🔍 Detect Road Damage"):
        try:
            image_bytes = uploaded.getvalue()
            with st.spinner("Analyzing road surface..."):
                detector = load_detector()
                annotated, detections = detector.detect(image_bytes)
                priority = calculate_priority(detections, traffic, severity)

            st.session_state["last"] = {
                "name": uploaded.name,
                "annotated": annotated,
                "detections": detections,
                "priority": priority,
            }

            if detections:
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                rows = [
                    [now, lat, lon, d["class"], d["confidence"],
                     priority["priority"], priority["score"], traffic, severity]
                    for d in detections
                ]
                append_log(rows)

        except Exception as error:
            st.error(f"Detection failed: {error}")

    last = st.session_state.get("last")
    if not last or last["name"] != uploaded.name:
        return

    detections = last["detections"]
    priority = last["priority"]

    st.markdown('<div class="section-title">Detection Results</div>', unsafe_allow_html=True)
    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.image(uploaded, caption="Original", width="stretch")
    with img_col2:
        st.image(last["annotated"], caption="Detected Damage", width="stretch")

    if not detections:
        st.info("No road damage detected.")
        return

    df = pd.DataFrame(detections)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Total Detections", len(df), "Damage objects found")
    with k2:
        kpi("Avg Confidence", f"{df['confidence'].mean():.0%}", "Across all detections")
    with k3:
        kpi("Priority Score", priority["score"], "Calculated repair score")
    with k4:
        kpi("Repair Priority", priority["priority"], "Recommended urgency")

    # ---- Analysis: graphs and table ----
    st.markdown('<div class="section-title">Analysis</div>', unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    with g1:
        st.caption("Damage count by type")
        st.bar_chart(df["class"].value_counts())
    with g2:
        st.caption("Confidence per detection")
        st.bar_chart(df["confidence"])

    st.caption("Detailed detections")
    st.dataframe(df, width="stretch", hide_index=True)


# --------------------------------
# PAGE 2: LIVE DAMAGE MAP
# --------------------------------

BLUE = [59, 130, 246, 230]


@st.fragment(run_every=10)
def live_map_panel(my_loc):
    # Reruns every 10 seconds and reloads the log, so new detections appear automatically
    log = load_log()
    log = log.dropna(subset=["latitude", "longitude"])
    log = log[(log["latitude"] != 0) | (log["longitude"] != 0)]

    if log.empty and my_loc is None:
        st.info("No located reports yet. Allow location access above or run a detection with coordinates.")
        return

    if not log.empty:
        f1, f2 = st.columns(2)
        classes = f1.multiselect(
            "Damage type", sorted(log["class"].unique()),
            default=sorted(log["class"].unique()),
        )
        priorities = f2.multiselect(
            "Priority", sorted(log["priority"].astype(str).unique()),
            default=sorted(log["priority"].astype(str).unique()),
        )
        filtered = log[
            log["class"].isin(classes)
            & log["priority"].astype(str).isin(priorities)
        ].copy()
        filtered["color"] = filtered["priority"].apply(color_for)
    else:
        filtered = pd.DataFrame(columns=LOG_COLUMNS + ["color"])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Total Reports", len(filtered), "Logged detections")
    with k2:
        kpi("Locations", filtered[["latitude", "longitude"]].drop_duplicates().shape[0], "Unique coordinates")
    with k3:
        high = filtered["priority"].astype(str).str.lower().str.contains("high").sum() if not filtered.empty else 0
        kpi("High Priority", int(high), "Needs urgent repair")
    with k4:
        kpi("Damage Types", filtered["class"].nunique() if not filtered.empty else 0, "Categories seen")

    st.caption(f"🟢 Live · refreshes every 10 seconds · last update {datetime.now():%H:%M:%S}")

    layers = []
    if not filtered.empty:
        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=filtered,
            get_position="[longitude, latitude]",
            get_fill_color="color",
            get_radius=12,
            radius_min_pixels=6,
            radius_max_pixels=30,
            pickable=True,
        ))

    if my_loc is not None:
        me = pd.DataFrame([{"latitude": my_loc[0], "longitude": my_loc[1], "label": "You are here"}])
        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=me,
            get_position="[longitude, latitude]",
            get_fill_color=BLUE,
            get_radius=18,
            radius_min_pixels=8,
            radius_max_pixels=20,
            pickable=True,
        ))
        center_lat, center_lon = my_loc
    else:
        center_lat = filtered["latitude"].mean()
        center_lon = filtered["longitude"].mean()

    st.pydeck_chart(pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=center_lat, longitude=center_lon, zoom=13, pitch=0
        ),
        tooltip={"text": "{class}\nPriority: {priority}\nConfidence: {confidence}\n{timestamp}{label}"},
    ))


def render_map():
    st.markdown(
        '<div class="hero"><h1>Live Damage Map</h1>'
        '<p>Your location and every logged detection, updated live.</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown("**Your location**")
    loc = streamlit_geolocation()
    if loc and loc.get("latitude") is not None:
        st.session_state["my_loc"] = (loc["latitude"], loc["longitude"])

    my_loc = st.session_state.get("my_loc")
    if my_loc is None:
        st.caption("Click the location button above and allow access to center the map on you.")

    live_map_panel(my_loc)


# --------------------------------
# PAGE 3: REPORTS
# --------------------------------

def render_reports():
    st.markdown(
        '<div class="hero"><h1>Damage Reports</h1>'
        '<p>Full history of logged detections. Download or clear the log.</p></div>',
        unsafe_allow_html=True,
    )

    log = load_log()

    k1, k2 = st.columns(2)
    with k1:
        kpi("Total Logged", len(log), "All detections saved")
    with k2:
        kpi("Last Update", log["timestamp"].iloc[-1] if not log.empty else "—", "Most recent entry")

    if log.empty:
        st.info("No reports logged yet.")
        return

    st.dataframe(log, width="stretch", hide_index=True)

    d1, d2 = st.columns([1, 1])
    with d1:
        st.download_button(
            "⬇️ Download CSV",
            data=log.to_csv(index=False),
            file_name="roadvision_reports.csv",
            mime="text/csv",
        )
    with d2:
        if st.button("🗑️ Clear all reports"):
            LOG_FILE.unlink(missing_ok=True)
            st.rerun()


# --------------------------------
# ROUTER
# --------------------------------

if page == "🔍 Damage Detection":
    render_detection()
elif page == "📑 Reports":
    render_reports()
else:
    render_map()