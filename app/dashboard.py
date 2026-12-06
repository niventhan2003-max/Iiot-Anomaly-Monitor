"""IIoT Anomaly Monitor - Streamlit dashboard.

Run from the project root:
    streamlit run app/dashboard.py

Pages (left navigation):
  Live monitor         replays a recorded SKAB run through the StreamingMonitor
  Plant view           live schematic of the pump loop with each sensor in place
  Detector comparison  held-out TEST results from reports/results/
  Recordings           the 34 labelled runs and the anomaly-free reference

Styling: app/assets/glass.css and .streamlit/config.toml.
"""
import html
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from iiot_ad.config import (CALIBRATION_ROWS, CONTAMINATED_FILES, LABEL,  # noqa: E402
                            MAX_FALSE_ALARM_RATE, RESULTS_DIR, SENSORS, describe_run)
from iiot_ad.data import load_experiments  # noqa: E402
from iiot_ad.evaluate import split_of  # noqa: E402
from iiot_ad.metrics import confusion, detection_delay, scores_from_counts  # noqa: E402
from iiot_ad.models import (IsolationForestDetector, PCAT2QDetector,  # noqa: E402
                            naive_3_sigma, tuned_6_sigma)
from iiot_ad.stream import SensorReplay, StreamingMonitor  # noqa: E402

st.set_page_config(page_title="IIoT Anomaly Monitor", page_icon="💠", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(f"<style>{(ROOT / 'app' / 'assets' / 'glass.css').read_text()}</style>",
            unsafe_allow_html=True)

DETECTORS = {
    "PCA T²+Q (recommended)": PCAT2QDetector,
    "6-sigma rule": tuned_6_sigma,
    "Isolation Forest": IsolationForestDetector,
    "3-sigma rule (naive)": naive_3_sigma,
}
SHORT = {"Accelerometer1RMS": "Vibration 1", "Accelerometer2RMS": "Vibration 2",
         "Current": "Motor current", "Pressure": "Pressure",
         "Temperature": "Motor temp", "Thermocouple": "Fluid temp",
         "Voltage": "Motor voltage", "Volume Flow RateRMS": "Flow rate"}
UNITS = {"Accelerometer1RMS": "g", "Accelerometer2RMS": "g", "Current": "A", "Pressure": "bar",
         "Temperature": "°C", "Thermocouple": "°C", "Voltage": "V", "Volume Flow RateRMS": "L/min"}
SPEEDS = {"1×": 1, "10×": 10, "50×": 50, "200×": 200}
INDIGO, VIOLET, AMBER, TEAL, CORAL, BLUE = "#7B7BFF", "#B18CFF", "#FFB547", "#3DDBB8", "#FF6B81", "#5AA9FF"
TEXT, MUTED, FAINT = "#E9ECF5", "#8A93AD", "#5D6680"
FONT = "Plus Jakarta Sans, -apple-system, Helvetica Neue, Helvetica, Arial, sans-serif"
LINE_COLORS = [INDIGO, AMBER, TEAL, VIOLET]
PAGES = {"live": ("Live monitor", ":material/monitor_heart:"),
         "plant": ("Plant view", ":material/schema:"),
         "compare": ("Detector comparison", ":material/leaderboard:"),
         "runs": ("Recordings", ":material/dataset:")}

# Inline icons for the KPI cards (simple 24px stroke icons).
ICON = {
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "gauge": '<path d="M4 15a8 8 0 1 1 16 0"/><path d="M12 15l4-5"/>',
    "alert": '<path d="M12 3l9 16H3z"/><path d="M12 10v4M12 17h.01"/>',
    "timer": '<path d="M9 2h6M12 6a8 8 0 1 1 0 16 8 8 0 0 1 0-16z"/><path d="M12 10v4"/>',
    "shield": '<path d="M12 3l8 3v6c0 4.5-3.4 8-8 9-4.6-1-8-4.5-8-9V6z"/><path d="M12 8v5M12 16h.01"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/>',
    "bolt": '<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>',
    "db": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
}


def icon(name, size=16):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{ICON[name]}</svg>')


def H(slot, markup):
    """Render HTML; lines are stripped so Markdown never sees an indented block."""
    slot.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading sensor data…")
def load_runs():
    return {e.key: e.df for e in load_experiments()}


@st.cache_data
def load_csv(name):
    path = RESULTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def run_label(key):
    return f"{key} · {describe_run(key)}" + (" ⚠️" if key in CONTAMINATED_FILES else "")


# ---------------------------------------------------------------- state
def reset(run_key, det_name):
    st.session_state.update(
        run_key=run_key, det_name=det_name, playing=False,
        monitor=StreamingMonitor(DETECTORS[det_name]),
        feed=iter(SensorReplay(load_runs()[run_key])),
    )


def step(n):
    """Feed the next n readings to the monitor. Returns False at end of run."""
    for _ in range(n):
        try:
            ts, reading = next(st.session_state.feed)
        except StopIteration:
            st.session_state.playing = False
            return False
        st.session_state.monitor.update(ts, reading)
    return True


def go(page):
    st.session_state.page = page


runs = load_runs()
st.session_state.setdefault("page", "live")
page = st.session_state.page

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    H(st, '<div class="brand"><div class="brand-mark">'
          '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" '
          'stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h4l2-6 4 12 2-6h6"/></svg></div>'
          '<div><div class="brand-name">IIoT Anomaly Monitor</div>'
          '<div class="brand-sub">Real-time fault detection</div></div></div>')
    for key, (label, ico) in PAGES.items():
        st.button(label, icon=ico, key=f"nav_{key}", on_click=go, args=(key,),
                  type="primary" if page == key else "secondary", width="stretch")
    with st.container(key="side_controls"):
        speed = SPEEDS[st.segmented_control("Replay speed", list(SPEEDS), default="50×") or "50×"]
        if page == "live":
            st.multiselect("Sensors on the chart (up to 4)", SENSORS, format_func=SHORT.get,
                           max_selections=4, key="trend_sensors",
                           default=["Temperature", "Thermocouple", "Volume Flow RateRMS",
                                    "Accelerometer1RMS"])
        show_truth = st.toggle("Show true fault period", value=True,
                               help="Labels are never used by the detector; this only shades the "
                                    "charts and enables the end-of-run evaluation.")
    H(st, '<div class="side-card"><b>SKAB water-pump testbed</b>'
          '8 sensors at 1 Hz · 34 labelled recordings · replayed as a live feed</div>')

# ---------------------------------------------------------------- header
TITLES = {"live": "Live monitor", "plant": "Plant view", "compare": "Detector comparison",
          "runs": "Recordings"}
with st.container(key="header"):
    hc = st.columns([3.0, 2.3, 1.85, 1.35, 1.15, 0.95], gap="small", vertical_alignment="center")
    title_slot = hc[0].empty()
    run_key = hc[1].selectbox("Recording", list(runs), index=list(runs).index("valve2/0"),
                              format_func=run_label, label_visibility="collapsed")
    det_name = hc[2].selectbox("Detector", list(DETECTORS), label_visibility="collapsed")
    if "monitor" not in st.session_state or (run_key, det_name) != (
            st.session_state.run_key, st.session_state.det_name):
        reset(run_key, det_name)

    def toggle_play():
        st.session_state.playing = not st.session_state.playing
        st.session_state.last_tick = time.time()

    hc[3].button("Pause" if st.session_state.playing else "Start replay", on_click=toggle_play,
                 type="primary", width="stretch",
                 icon=":material/pause:" if st.session_state.playing else ":material/play_arrow:")
    hc[4].button("Skip to end", on_click=step, args=(10**6,), width="stretch",
                 help="Process the rest of the recording instantly")
    hc[5].button("Restart", on_click=reset, args=(run_key, det_name), width="stretch")

subtitles = {
    "live": f"{html.escape(describe_run(run_key))} · {html.escape(det_name.split(' (')[0])}",
    "plant": "Where in the circulation loop the anomaly is coming from",
    "compare": "Held-out TEST runs (valve2 + other): fault types never used for tuning",
    "runs": "SKAB v0.9 · 1 Hz recordings of the water-pump testbed",
}
H(title_slot, f'<div class="page-title">{TITLES[page]}</div><div class="page-sub">{subtitles[page]}</div>')


# ---------------------------------------------------------------- chart helpers
def intervals(mask, t):
    """Boolean mask -> DataFrame of (start, end) second intervals (float dtypes)."""
    empty = pd.DataFrame({"start": pd.Series(dtype=float), "end": pd.Series(dtype=float)})
    if not len(mask) or not mask.any():
        return empty
    m = np.r_[False, mask, False].astype(int)
    starts, ends = np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)
    return pd.DataFrame({"start": t[starts].astype(float), "end": (t[ends - 1] + 1).astype(float)})


def bands(df, color, opacity, strip=False):
    enc = dict(x=alt.X("start:Q"), x2="end:Q")
    if strip:
        enc.update(y=alt.value(0), y2=alt.value(4))
    return alt.Chart(df).mark_rect(color=color, opacity=opacity).encode(**enc)


def draw(slot, chart):
    """Draw a chart with its data embedded in the spec. Streamlit inserts named
    datasets after creating the chart; during live replay the next frame often
    arrived first and charts came up empty. Inline values avoid that."""
    spec = chart.to_dict()
    datasets = spec.pop("datasets", {})

    def inline(node):
        if isinstance(node, dict):
            data = node.get("data")
            if isinstance(data, dict) and data.get("name") in datasets:
                node["data"] = {"values": datasets[data["name"]]}
            for v in node.values():
                inline(v)
        elif isinstance(node, list):
            for v in node:
                inline(v)
    inline(spec)
    slot.vega_lite_chart(spec, use_container_width=True, theme=None)


def styled(chart):
    return (chart.properties(background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=FAINT, titleColor=MUTED, gridColor="rgba(255,255,255,0.05)",
                            domain=False, ticks=False, labelFont=FONT,
                            titleFont=FONT, labelFontSize=10.5, titleFontSize=11,
                            titleFontWeight=500, labelPadding=6)
            .configure_legend(disable=True)
            .configure_text(font=FONT)
            .configure_title(font=FONT))


def card_head(title, sub="", right=""):
    return (f'<div class="card-head"><div><div class="card-title">{title}</div>'
            f'<div class="card-sub">{sub}</div></div><div class="legend">{right}</div></div>')


def kpi(label, value, foot, ico, color, meter=None):
    bar = (f'<div class="meter"><span style="width:{100 * min(max(meter, 0), 1):.0f}%"></span></div>'
           if meter is not None else "")
    return (f'<div class="kpi" style="--glow:{color}"><div class="top"><div class="label">{label}</div>'
            f'<div class="icon">{icon(ico)}</div></div><div class="value">{value}</div>'
            f'<div class="foot">{foot}</div>{bar}</div>')


def score_pill(v):
    cls = "red" if v >= 8 else "amber" if v >= 3 else "indigo"
    return f'<span class="pill {cls}">{v:.1f}</span>'


# ---------------------------------------------------------------- state summary
def status_of(mon, hist, t_now):
    if mon.phase == "calibrating":
        return ("calibrating", BLUE,
                f"Learning normal behaviour: {t_now} of {CALIBRATION_ROWS} s recorded" if t_now
                else "Ready. Press Start replay to stream the recording.")
    last = hist.iloc[-1]
    if last.alert:
        ep = mon.episodes[-1]
        return ("alert", CORAL, f"Fault suspected since second {ep.start}. Most unusual: "
                f"{html.escape(', '.join(SHORT[s] for s in ep.top_sensors))}")
    if last.get("data_issue", ""):
        return "quality", AMBER, f"Check sensor data: {html.escape(str(last.data_issue))}"
    return "normal", TEAL, "Normal operation. Every sensor is inside its calibrated range."


def current_shares(mon, full, t_now):
    if mon.phase != "monitoring":
        return None
    contrib = mon.explain(full[SENSORS].iloc[[t_now - 1]])
    return contrib / contrib.sum() if len(contrib) and contrib.sum() > 0 else None


# ---------------------------------------------------------------- page: live monitor
def layout_live():
    slots = {"kpis": st.empty()}
    a, b = st.columns([2.35, 1], gap="small")
    with a:
        with st.container(key="card_trend"):
            slots["trend_head"] = st.empty()
            slots["trend"] = st.empty()
            slots["score"] = st.empty()
    with b:
        with st.container(key="card_donut"):
            slots["donut_head"] = st.empty()
            slots["donut"] = st.empty()
            slots["donut_legend"] = st.empty()
    c, d = st.columns([2.35, 1], gap="small")
    with c:
        with st.container(key="card_alerts"):
            slots["alerts"] = st.empty()
    with d:
        with st.container(key="card_drivers"):
            slots["drivers"] = st.empty()
    return slots


def render_live(S):
    mon = st.session_state.monitor
    full = runs[run_key]
    hist = mon.history_frame()
    total, t_now = len(full), mon.t
    state, color, msg = status_of(mon, hist, t_now)

    last = hist.iloc[-1] if len(hist) else None
    ratio = (float(last.score / last.threshold) if last is not None and mon.phase == "monitoring" else None)
    in_alert = int(hist["alert"].sum()) if len(hist) else 0
    monitored = max(t_now - CALIBRATION_ROWS, 0)
    issues = int((hist["data_issue"] != "").sum()) if len(hist) else 0
    H(S["kpis"], '<div class="kpis">' + "".join([
        kpi("Time in run", f"{t_now:,}<small> / {total:,} s</small>",
            f"<b>{100 * t_now / total:.0f}%</b> of the recording", "clock", INDIGO, t_now / total),
        kpi("Score ÷ threshold", "–" if ratio is None else f"{ratio:.2f}",
            "Alert above <b>1.00</b>" if ratio is None or ratio < 1 else "<b>Above threshold</b>",
            "gauge", CORAL if ratio and ratio >= 1 else TEAL, None if ratio is None else min(ratio / 2, 1)),
        kpi("Alert episodes", f"{len(mon.episodes)}",
            "<b>active now</b>" if state == "alert" else "since calibration", "alert", AMBER),
        kpi("Seconds in alert", f"{in_alert:,}",
            f"<b>{100 * in_alert / monitored:.0f}%</b> of monitored time" if monitored else "after calibration",
            "timer", VIOLET),
        kpi("Data-quality flags", f"{issues:,}",
            "gaps filled or out of range" if issues else "<b>clean</b> feed", "shield", BLUE),
    ]) + "</div>")

    # ---- main trend card
    sensors = [s for s in st.session_state.get("trend_sensors", [])] or \
        ["Temperature", "Thermocouple", "Volume Flow RateRMS", "Accelerometer1RMS"]
    legend = "".join(f'<span><i style="background:{c}"></i>{SHORT[s]}</span>'
                     for s, c in zip(sensors, LINE_COLORS))
    legend += f'<span><i class="sq" style="background:{AMBER};opacity:.5"></i>alert</span>'
    if show_truth:
        legend += f'<span><i class="sq" style="background:{CORAL}"></i>true fault</span>'
    H(S["trend_head"], card_head("Sensor deviation from calibration",
                                 "15-second average, in standard deviations from each sensor's calibrated mean",
                                 legend) +
      f'<div class="state-banner {state}" style="--c:{color}"><span class="dot"></span>{msg}</div>')
    if not t_now:
        H(S["trend"], '<div class="start-prompt"><div class="t">Ready to replay ' + run_key + '</div>'
          '<div class="d">Press <b>Start replay</b>. The monitor learns normal behaviour from the first '
          f'{CALIBRATION_ROWS} seconds, then scores every new reading as it arrives.</div></div>')
        S["score"].empty()
    else:
        seen = full.iloc[:t_now].reset_index(drop=True)
        seen["t"] = np.arange(t_now)
        calib = seen.iloc[:min(t_now, CALIBRATION_ROWS)][sensors]
        z = ((seen[sensors] - calib.mean()) / calib.std().replace(0, np.nan).fillna(1e-9))
        # Display only: a trailing 15 s average so 1 Hz noise does not hide the trend.
        z = z.rolling(15, min_periods=1).mean().clip(-15, 15)
        z["t"] = seen["t"]
        stride = max(1, t_now // 500)
        long = z.iloc[::stride].melt("t", var_name="sensor", value_name="sigma")
        long["sensor"] = long["sensor"].map(SHORT)
        t = hist["t"].to_numpy()
        layers = [bands(pd.DataFrame({"start": [0.0], "end": [float(min(t_now, CALIBRATION_ROWS))]}),
                        "#FFFFFF", 0.035)]
        if show_truth:
            layers.append(bands(intervals(seen[LABEL].to_numpy() == 1, t), CORAL, 0.95, strip=True))
        layers.append(bands(intervals(hist["alert"].to_numpy(), t), AMBER, 0.13))
        x = alt.X("t:Q", title=None, scale=alt.Scale(domain=[0, total]), axis=alt.Axis(tickCount=8))
        hover = alt.selection_point(fields=["t"], nearest=True, on="pointerover", empty=False)
        lines = alt.Chart(long).mark_line(strokeWidth=1.6, interpolate="monotone").encode(
            x=x, y=alt.Y("sigma:Q", title=None, axis=alt.Axis(tickCount=5, minExtent=34, maxExtent=34)),
            color=alt.Color("sensor:N", scale=alt.Scale(domain=[SHORT[s] for s in sensors],
                                                       range=LINE_COLORS[:len(sensors)])))
        wide = z.iloc[::stride].rename(columns=SHORT)
        rule = alt.Chart(wide).mark_rule(color="rgba(255,255,255,.35)").encode(
            x="t:Q", opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("t:Q", title="second")] +
                    [alt.Tooltip(f"{SHORT[s]}:Q", format="+.1f", title=f"{SHORT[s]} (σ)") for s in sensors]
        ).add_params(hover)
        draw(S["trend"], styled(alt.layer(*layers, lines, rule).properties(height=250)))

        mon_hist = hist[hist["phase"] == "monitoring"]
        if len(mon_hist):
            sm = mon_hist.iloc[::max(1, len(mon_hist) // 500)]
            area = alt.Chart(sm).mark_area(
                line={"color": VIOLET, "strokeWidth": 1.4}, interpolate="monotone",
                color=alt.Gradient(gradient="linear", x1=1, x2=1, y1=1, y2=0,
                                   stops=[alt.GradientStop(color="rgba(177,140,255,0)", offset=0),
                                          alt.GradientStop(color="rgba(177,140,255,.35)", offset=1)])
            ).encode(x=x, y=alt.Y("score:Q", title=None,
                                  scale=alt.Scale(type="symlog") if "Isolation" not in det_name
                                  else alt.Scale(zero=False),
                                  axis=alt.Axis(tickCount=3, minExtent=34, maxExtent=34)))
            thr = alt.Chart(pd.DataFrame({"thr": [float(mon_hist["threshold"].iloc[0])]})).mark_rule(
                color=TEXT, strokeDash=[4, 4], opacity=.55).encode(y="thr:Q")
            draw(S["score"], styled(alt.layer(*layers, area, thr).properties(
                height=95, title=alt.TitleParams("Anomaly score (dashed line = alert threshold)",
                                                 color=MUTED, fontSize=11, fontWeight=500,
                                                 font=FONT, anchor="start", offset=8))))
        else:
            S["score"].empty()

    # ---- donut: time by state
    calib_s = min(t_now, CALIBRATION_ROWS)
    normal_s = max(t_now - calib_s - in_alert, 0)
    parts = [("Calibrating", calib_s, BLUE), ("Normal", normal_s, TEAL), ("Alert", in_alert, CORAL)]
    H(S["donut_head"], card_head("Time by state", "Seconds of the recording replayed so far"))
    if t_now:
        dd = pd.DataFrame([{"state": n, "s": v} for n, v, _ in parts])
        ring = alt.Chart(dd).mark_arc(innerRadius=72, outerRadius=96, cornerRadius=4, padAngle=0.02).encode(
            theta=alt.Theta("s:Q", stack=True),
            color=alt.Color("state:N", scale=alt.Scale(domain=[p[0] for p in parts],
                                                      range=[p[2] for p in parts])),
            order=alt.Order("state:N", sort="ascending"),
            tooltip=["state:N", alt.Tooltip("s:Q", title="seconds")])
        pct = 100 * in_alert / t_now
        centre = alt.Chart(pd.DataFrame({"a": [f"{pct:.0f}%"], "b": ["of replayed time in alert"]}))
        big = centre.mark_text(fontSize=30, fontWeight=700, color=TEXT, dy=-6,
                               font=FONT).encode(text="a:N")
        small = centre.mark_text(fontSize=11, color=MUTED, dy=18, font=FONT).encode(text="b:N")
        draw(S["donut"], styled(alt.layer(ring, big, small).properties(height=220)))
    else:
        H(S["donut"], '<div class="empty">Starts filling as soon as the replay runs.</div>')
    H(S["donut_legend"], '<div class="donut-legend">' + "".join(
        f'<div class="n"><i style="background:{c}"></i>{n}</div>'
        f'<div class="p">{(100 * v / t_now if t_now else 0):.0f}%</div>' for n, v, c in parts) + "</div>")

    # ---- alert episodes table
    if not mon.episodes:
        body = '<div class="empty">No alert episodes yet.</div>'
    else:
        y_all = full[LABEL].to_numpy()
        rows = ""
        for i, ep in enumerate(reversed(mon.episodes)):
            n = len(mon.episodes) - i
            end = ep.end if ep.end is not None else t_now
            if ep.end is None:
                status = '<span class="pill amber">Ongoing</span>'
            elif not show_truth:
                status = '<span class="pill grey">Closed</span>'
            elif y_all[ep.start:end].any():
                status = '<span class="pill green">Matched fault</span>'
            else:
                status = '<span class="pill red">False alarm</span>'
            rows += (f'<tr><td class="id">ALERT-{n:02d}</td><td class="m">{ep.start} s</td>'
                     f'<td class="m">{end - ep.start} s</td><td>{score_pill(ep.peak_score)}</td>'
                     f'<td>{html.escape(", ".join(SHORT[s] for s in ep.top_sensors))}</td><td>{status}</td></tr>')
        body = ('<table class="t"><tr><th>Episode</th><th>Started</th><th>Duration</th><th>Peak score</th>'
                f'<th>Top sensors</th><th>Status</th></tr>{rows}</table>')
    evals = ""
    if t_now >= total and show_truth:
        y_true = full[LABEL].to_numpy()[CALIBRATION_ROWS:]
        y_pred = hist["alert"].to_numpy()[CALIBRATION_ROWS:].astype(int)
        m = scores_from_counts(confusion(y_true, y_pred))
        delay = detection_delay(y_true, y_pred)
        cells = [("Precision", f"{m['precision']:.2f}"), ("Recall", f"{m['recall']:.2f}"),
                 ("F1", f"{m['f1']:.2f}"), ("False alarms", f"{m['false_alarm_rate']:.0%}"),
                 ("Detection delay", f"{delay} s" if delay is not None else "missed")]
        evals = ('<div class="card-sub" style="margin-top:1.1rem">Run evaluation against the true fault '
                 'labels</div><div class="evalrow">' +
                 "".join(f'<div><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in cells) +
                 "</div>")
        if run_key in CONTAMINATED_FILES:
            evals += ('<div class="card-sub" style="color:#FFC874;margin-top:.6rem">This run\'s fault starts '
                      'inside the calibration window, so it is excluded from the reported results.</div>')
    H(S["alerts"], card_head("Alert episodes", "Newest first; each episode is a run of smoothed alerts") +
      body + evals)

    # ---- drivers
    shares = current_shares(mon, full, t_now)
    if shares is None:
        drivers = ('<div class="empty">Shows which sensors drive the anomaly score once calibration is '
                   'complete.</div>' if "Isolation" not in det_name or mon.phase != "monitoring" else
                   '<div class="empty">Isolation Forest gives no per-sensor explanation. Switch to PCA T²+Q '
                   'or a sigma rule.</div>')
    else:
        top = shares.max()
        drivers = '<div class="rank">' + "".join(
            f'<div class="row{" hot" if v >= .3 else ""}"><div class="n">{SHORT[s]}</div>'
            f'<div class="v">{v:.0%}</div><div class="bar"><span style="width:{100 * v / top:.0f}%">'
            f'</span></div></div>' for s, v in shares.items()) + "</div>"
    H(S["drivers"], card_head("What drives the score", "Each sensor's share of the current anomaly score")
      + drivers)


# ---------------------------------------------------------------- page: plant view
LOOP_NODES = {
    "Thermocouple":        (40, 214, "left"),
    "Current":             (168, 96, "left"),
    "Voltage":             (168, 126, "left"),
    "Temperature":         (228, 110, "right"),
    "Accelerometer1RMS":   (176, 224, "nw"),
    "Accelerometer2RMS":   (220, 224, "ne"),
    "Pressure":            (300, 250, "below"),
    "Volume Flow RateRMS": (348, 150, "right"),
}


def loop_svg(state, reading, shares):
    flow = {"alert": CORAL, "calibrating": BLUE}.get(state, TEAL)
    nodes = ""
    for s, (x, y, side) in LOOP_NODES.items():
        share = None if shares is None else float(shares.get(s, 0.0))
        # Colour and size only highlight sensors while an alert is active; outside
        # alerts the shares split a small score and would mislead.
        hot = share if state == "alert" else None
        col = TEAL if hot is None or hot < .12 else AMBER if hot < .35 else CORAL
        halo = 10 + (0 if hot is None else 26 * hot)
        val = None if reading is None else reading.get(s)
        vtxt = "–" if val is None else (f"{val:.3f}" if abs(val) < 1 else f"{val:.1f}")
        dx, dy, anchor = {"below": (0, 28, "middle"), "left": (-16, 0, "end"), "right": (16, 0, "start"),
                          "nw": (-12, -20, "end"), "ne": (12, -20, "start")}[side]
        pct = "" if share is None else f" · {share:.0%}"
        nodes += (f'<circle cx="{x}" cy="{y}" r="{halo:.1f}" fill="{col}" opacity=".18"/>'
                  f'<circle cx="{x}" cy="{y}" r="6.5" fill="{col}" stroke="#0B1020" stroke-width="2"/>'
                  f'<text x="{x + dx}" y="{y + dy}" text-anchor="{anchor}" class="nl">{SHORT[s]}{pct}</text>'
                  f'<text x="{x + dx}" y="{y + dy + 14}" text-anchor="{anchor}" class="nv">{vtxt} {UNITS[s]}</text>')
    pipe = "M100 250 H160 M236 250 H348 V40 H62 V196"
    return ('<svg viewBox="-70 4 500 300" class="loop" role="img" '
            'aria-label="Schematic of the pump circulation loop with live sensor values">'
            f'<path d="{pipe}" class="pipe"/><path d="{pipe}" class="flow" style="stroke:{flow}"/>'
            '<rect x="22" y="196" width="80" height="78" rx="10" class="tank"/>'
            '<rect x="24" y="222" width="76" height="50" rx="8" class="water"/>'
            '<text x="62" y="290" text-anchor="middle" class="part">tank</text>'
            '<path d="M190 30 L210 40 L190 50 Z M230 30 L210 40 L230 50 Z" class="valve"/>'
            '<text x="210" y="22" text-anchor="middle" class="part">valve</text>'
            '<circle cx="198" cy="250" r="34" class="pump"/>'
            '<path d="M198 228 L214 262 L182 262 Z" class="impeller"/>'
            '<rect x="168" y="80" width="60" height="58" rx="10" class="motor"/>'
            '<line x1="198" y1="138" x2="198" y2="216" class="shaft"/>'
            '<text x="198" y="114" text-anchor="middle" class="part">motor</text>'
            '<text x="198" y="300" text-anchor="middle" class="part">pump</text>'
            f'{nodes}</svg>')


def layout_plant():
    slots = {"kpis": st.empty()}
    a, b = st.columns([1.55, 1], gap="small")
    with a:
        with st.container(key="card_plant"):
            slots["plant"] = st.empty()
    with b:
        with st.container(key="card_readings"):
            slots["readings"] = st.empty()
    return slots


def render_plant(S):
    mon = st.session_state.monitor
    full = runs[run_key]
    hist = mon.history_frame()
    t_now = mon.t
    state, color, msg = status_of(mon, hist, t_now)
    reading = full[SENSORS].iloc[t_now - 1] if t_now else None
    shares = current_shares(mon, full, t_now)
    S["kpis"].empty()
    H(S["plant"], card_head("Circulation loop", "Each sensor at its physical position. During an alert, node "
                            "size and colour show its share of the anomaly score.",
                            f'<span><i style="background:{TEAL}"></i>normal</span>'
                            f'<span><i style="background:{AMBER}"></i>contributing</span>'
                            f'<span><i style="background:{CORAL}"></i>main driver</span>') +
      f'<div class="state-banner {state}" style="--c:{color}"><span class="dot"></span>{msg}</div>' +
      loop_svg(state, reading, shares))
    calib = full[SENSORS].iloc[:min(max(t_now, 1), CALIBRATION_ROWS)]
    rows = ""
    for s in SENSORS:
        if reading is None:
            val, zs = "–", "–"
        else:
            sd = calib[s].std() or 1e-9
            z = (reading[s] - calib[s].mean()) / sd
            val = f"{reading[s]:.3f}" if abs(reading[s]) < 1 else f"{reading[s]:.1f}"
            cls = "red" if abs(z) >= 6 else "amber" if abs(z) >= 3 else "green"
            zs = f'<span class="pill {cls}">{z:+.1f}σ</span>'
        share = "–" if shares is None else f"{shares[s]:.0%}"
        rows += (f'<tr><td class="id">{SHORT[s]}</td><td>{val} <span style="color:var(--muted)">{UNITS[s]}'
                 f'</span></td><td>{zs}</td><td class="m">{share}</td></tr>')
    H(S["readings"], card_head("Live readings", f"Second {t_now} of {len(full)}") +
      f'<table class="t"><tr><th>Sensor</th><th>Value</th><th>vs calibration</th><th>Share</th></tr>{rows}</table>')


# ---------------------------------------------------------------- page: detector comparison
def render_compare():
    res = load_csv("results_by_split.csv")
    ci = load_csv("uncertainty_test.csv")
    fam = load_csv("error_analysis_by_fault_family.csv")
    if res is None:
        st.info("No results yet. Run `python run_pipeline.py` to evaluate the detectors.")
        return
    test = res[res["split"] == "test"].copy()
    rec = test[test["detector"] == "PCA T²+Q"].iloc[0]
    H(st, '<div class="kpis">' + "".join([
        kpi("F1 score", f"{rec.f1:.2f}", "recommended detector, <b>PCA T²+Q</b>", "target", INDIGO),
        kpi("False alarm rate", f"{rec.false_alarm_rate:.1%}",
            f"limit <b>{MAX_FALSE_ALARM_RATE:.0%}</b> of normal seconds", "shield", TEAL),
        kpi("Faults detected", rec.faults_detected, "held-out runs with an alert in the fault", "check", AMBER),
        kpi("Median delay", f"{rec.median_delay_s:.0f}<small> s</small>", "from fault start to first alert",
            "timer", VIOLET),
        kpi("ROC AUC", f"{rec.auc:.2f}", "threshold-free ranking quality", "bolt", BLUE),
    ]) + "</div>")

    a, b = st.columns([1.35, 1], gap="small")
    with a:
        with st.container(key="card_scatter"):
            H(st, card_head("F1 against false alarms", "Upper left is better. Shaded band = acceptable false "
                            f"alarm rate (≤ {MAX_FALSE_ALARM_RATE:.0%})"))
            d = test.copy()
            if ci is not None:
                d = d.merge(ci, on="detector", how="left")
            d["name"] = d["detector"]
            # PCA T²+Q and the 6-sigma rule sit almost on top of each other: split their labels.
            d["ly"] = d["f1"] + d["detector"].map({"PCA T²+Q": 0.03, "6-sigma rule": -0.03,
                                                    "Isolation Forest": -0.03, "3-sigma rule": 0.025}).fillna(0)
            # One shared axis range for every layer (otherwise the error bars pull it to 0).
            xs = alt.Scale(domain=[0, 1.05], nice=False)
            ys = alt.Scale(domain=[0.4, 0.88], nice=False, zero=False)
            base = alt.Chart(d)
            band = alt.Chart(pd.DataFrame({"a": [0.0], "b": [MAX_FALSE_ALARM_RATE]})).mark_rect(
                color=TEAL, opacity=.07).encode(x=alt.X("a:Q", scale=xs), x2="b:Q")
            err = base.mark_rule(color="rgba(255,255,255,.25)").encode(
                x=alt.X("false_alarm_rate:Q", scale=xs),
                y=alt.Y("f1_ci_low:Q", scale=ys), y2="f1_ci_high:Q") if ci is not None else None
            pts = base.mark_circle(size=170, opacity=.95).encode(
                x=alt.X("false_alarm_rate:Q", title="false alarm rate", scale=xs,
                        axis=alt.Axis(format="%")),
                y=alt.Y("f1:Q", title="F1", scale=ys),
                color=alt.Color("name:N", scale=alt.Scale(
                    domain=list(d["name"]), range=["#5D6680", CORAL, AMBER, TEAL, INDIGO][:len(d)])),
                tooltip=["detector:N", alt.Tooltip("f1:Q", format=".3f"),
                         alt.Tooltip("false_alarm_rate:Q", format=".1%"), "faults_detected:N"])
            labels = base.mark_text(dx=10, align="left", fontSize=11, color=TEXT,
                                    font=FONT).encode(x=alt.X("false_alarm_rate:Q", scale=xs),
                                                      y=alt.Y("ly:Q", scale=ys),
                                                                     text="name:N")
            layers = [band] + ([err] if err is not None else []) + [pts, labels]
            draw(st, styled(alt.layer(*layers).properties(height=300)))
    with b:
        with st.container(key="card_families"):
            H(st, card_head("F1 by fault family", "PCA T²+Q · how well each kind of fault is caught"))
            if fam is not None:
                f = fam[fam["detector"] == "PCA T²+Q"].sort_values("f1", ascending=False)
                top = f["f1"].max()
                H(st, '<div class="rank">' + "".join(
                    f'<div class="row{" hot" if r.f1 < .55 else ""}"><div class="n">{r.fault_family}'
                    f' <span style="color:var(--faint)">· {r.faults_detected}</span></div>'
                    f'<div class="v">{r.f1:.2f}</div><div class="bar"><span style="width:{100 * r.f1 / top:.0f}%">'
                    f'</span></div></div>' for r in f.itertuples()) + "</div>")

    with st.container(key="card_table"):
        rows = ""
        for r in test.itertuples():
            ok = r.false_alarm_rate <= MAX_FALSE_ALARM_RATE
            lim = ('<span class="pill green">Within limit</span>' if ok
                   else '<span class="pill red">Too many alarms</span>')
            ci_txt = ""
            if ci is not None and (ci["detector"] == r.detector).any():
                c = ci[ci["detector"] == r.detector].iloc[0]
                ci_txt = f'<span style="color:var(--faint)"> ({c.f1_ci_low:.2f}–{c.f1_ci_high:.2f})</span>'
            auc = "–" if pd.isna(r.auc) else f"{r.auc:.2f}"
            rows += (f'<tr><td class="id">{r.detector}</td><td>{r.precision:.2f}</td><td>{r.recall:.2f}</td>'
                     f'<td>{r.f1:.2f}{ci_txt}</td><td>{r.false_alarm_rate:.1%}</td><td>{r.faults_detected}</td>'
                     f'<td class="m">{r.median_delay_s:.0f} s</td><td class="m">{auc}</td><td>{lim}</td></tr>')
        H(st, card_head("All detectors", "17 held-out TEST runs · F1 with 95% bootstrap interval over runs") +
          '<table class="t"><tr><th>Detector</th><th>Precision</th><th>Recall</th><th>F1</th><th>False alarms</th>'
          f'<th>Faults detected</th><th>Median delay</th><th>AUC</th><th>20% limit</th></tr>{rows}</table>')


# ---------------------------------------------------------------- page: recordings
def render_runs():
    ov = load_csv("eda_dataset_overview.csv")
    if ov is None:
        ov = pd.DataFrame([{"file": k, "group": k.split("/")[0], "rows": len(v),
                            "anomaly_pct": round(100 * v[LABEL].mean(), 1),
                            "first_anomaly_row": int(v[LABEL].to_numpy().argmax())} for k, v in runs.items()])
    labelled = ov[ov["group"] != "anomaly-free"]
    H(st, '<div class="kpis">' + "".join([
        kpi("Recordings", f"{len(labelled)}", "with one labelled fault each", "db", INDIGO),
        kpi("Readings", f"{int(ov['rows'].sum()):,}", "one per second, 8 sensors", "clock", TEAL),
        kpi("Tuning runs", f"{(labelled['group'] == 'valve1').sum()}", "<b>valve1</b>, used to set thresholds",
            "target", AMBER),
        kpi("Held-out runs", f"{(labelled['group'] != 'valve1').sum()}",
            f"<b>{(labelled['group'] != 'valve1').sum() - len(CONTAMINATED_FILES)}</b> in the results "
            "(other/2 excluded)", "check", VIOLET),
        kpi("Fault share", f"{labelled['anomaly_pct'].mean():.0f}%", "of each recording on average",
            "alert", CORAL),
    ]) + "</div>")
    rows = ""
    for r in ov.itertuples():
        key = r.file
        if r.group == "anomaly-free":
            tag, desc, start = '<span class="pill grey">Reference</span>', "Normal operation only", "–"
        else:
            tag = ('<span class="pill indigo">Tuning</span>' if r.group == "valve1"
                   else '<span class="pill green">Held-out test</span>')
            desc = describe_run(key)
            start = f"{int(r.first_anomaly_row)} s"
            if key in CONTAMINATED_FILES:
                tag += ' <span class="pill amber">Fault in calibration</span>'
        rows += (f'<tr><td class="id">{key}</td><td>{html.escape(desc)}</td><td>{tag}</td>'
                 f'<td class="m">{int(r.rows):,} s</td><td class="m">{start}</td>'
                 f'<td class="m">{r.anomaly_pct:.0f}%</td></tr>')
    with st.container(key="card_runs"):
        H(st, card_head("All recordings", "Pick any of them in the recording selector at the top to replay it") +
          '<table class="t"><tr><th>Recording</th><th>Simulated fault</th><th>Used for</th><th>Length</th>'
          f'<th>Fault starts</th><th>Fault share</th></tr>{rows}</table>')


# ---------------------------------------------------------------- main
# Each page gets its own placeholder and the others are emptied. Switching pages
# while a replay runs then removes the previous page; otherwise Streamlit keeps
# its elements (faded) until the script ends, which never happens mid-replay.
page_slots = {key: st.empty() for key in PAGES}
for key, slot in page_slots.items():
    if key != page:
        slot.empty()
with page_slots[page].container():
    if page == "live":
        S, render = layout_live(), render_live
    elif page == "plant":
        S, render = layout_plant(), render_plant
    else:
        S, render = None, None
        (render_compare if page == "compare" else render_runs)()

if render:
    render(S)
# Replay keeps running whichever page is open. Readings are fed according to the
# wall-clock time elapsed, so the chosen speed holds however long redrawing takes.
while st.session_state.playing:
    time.sleep(1.0 if speed == 1 else 0.5)
    now = time.time()
    due = speed * (now - st.session_state.get("last_tick", now)) + st.session_state.get("carry", 0.0)
    n = int(due)
    st.session_state.carry = due - n
    st.session_state.last_tick = now
    finished = n and not step(n)
    if render:
        render(S)
    if finished:
        st.rerun()  # refresh the header so the button reads "Start replay" again
