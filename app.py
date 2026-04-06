import streamlit as st
import pandas as pd

st.set_page_config(page_title="APL Season Simulator", page_icon="🏆", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background-color: #f5f5f5; }
[data-testid="stHeader"] { background-color: #f5f5f5; }
[data-testid="stToolbar"] { display: none; }

.hero {
    background: linear-gradient(135deg, #c0001e 0%, #8b0000 100%);
    border-radius: 16px;
    padding: 48px 40px;
    text-align: center;
    margin-bottom: 28px;
    box-shadow: 0 4px 20px rgba(192,0,30,0.25);
}
.hero-title {
    font-size: 2rem;
    font-weight: 800;
    color: white;
    letter-spacing: 2px;
    margin-bottom: 10px;
}
.hero-divider {
    width: 50px; height: 3px;
    background: rgba(255,255,255,0.5);
    margin: 12px auto 18px auto;
    border-radius: 2px;
}
.hero-desc { color: rgba(255,255,255,0.88); font-size: 1rem; line-height: 1.8; }
.hero-desc b { color: white; }

.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #8b0000;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 14px;
}

.how-card {
    background: white;
    border-radius: 14px;
    padding: 36px 44px;
    margin-top: 28px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.06);
}
.how-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #8b0000;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 24px;
}
.how-step { display: flex; align-items: flex-start; margin-bottom: 14px; gap: 14px; }
.step-num {
    background: #c0001e; color: white; border-radius: 50%;
    min-width: 28px; height: 28px; display: flex; align-items: center;
    justify-content: center; font-weight: 700; font-size: 0.82rem; flex-shrink: 0;
}
.step-text { color: #333; font-size: 0.95rem; line-height: 1.5; padding-top: 3px; }
.step-text b { color: #8b0000; }

.stDownloadButton button {
    background-color: #c0001e !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 10px 24px !important;
}
.stDownloadButton button:hover {
    background-color: #8b0000 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Hero ───────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-title">AZERBAIJAN PREMIER LEAGUE SIMULATOR</div>
    <div class="hero-divider"></div>
    <div class="hero-desc">
        Data-driven forecasts for final standings using a Bayesian Poisson model.<br>
        Every remaining fixture is simulated <b>10,000 times</b> and aggregated into a position probability table.
    </div>
</div>
""", unsafe_allow_html=True)

# ── Data ───────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/simulation_results.csv")
    return df.sort_values("exp_pos").reset_index(drop=True)

df = load_data()
n_teams = len(df)

# ── Table ──────────────────────────────────────────────────
st.markdown('<div class="section-title">Simulation Results</div>', unsafe_allow_html=True)

def green_cell(val):
    if val == 0 or pd.isna(val):
        return '<td style="text-align:center;color:#ccc;font-size:0.85rem;padding:10px 8px;border-bottom:1px solid #f0f0f0;">—</td>'
    intensity = min(val / 100, 1.0)
    r = int(255 - intensity * 210)
    g = int(200 - intensity * 100)
    b = int(200 - intensity * 180)
    # Red-tinted heatmap: low = light pink, high = deep red
    bg = f"rgb({r},{g},{b})"
    text = "white" if intensity > 0.4 else "#5a0010"
    return f'<td style="text-align:center;background:{bg};color:{text};font-weight:600;padding:10px 8px;border-bottom:1px solid #f0f0f0;">{val:.1f}%</td>'

# Build position columns — use pos_1..pos_12 if available, else p1/p2/p3/p12
def get_pos_val(row, i):
    col = f"pos_{i}"
    if col in row.index:
        return row[col]
    mapping = {1: "p1", 2: "p2", 3: "p3", 12: "p12"}
    if i in mapping and mapping[i] in row.index:
        return row[mapping[i]]
    return 0.0

th = "style='padding:10px 8px;background:#1a1a2e;color:white;text-align:center;font-size:0.82rem;letter-spacing:0.5px;white-space:nowrap;'"
th_l = "style='padding:10px 14px;background:#1a1a2e;color:white;text-align:left;font-size:0.82rem;letter-spacing:0.5px;'"

pos_headers = "".join([f"<th {th}>{i}</th>" for i in range(1, n_teams+1)])

rows = ""
for i, row in df.iterrows():
    pos_cells = "".join([green_cell(get_pos_val(row, j)) for j in range(1, n_teams+1)])
    champion_style = "background:#fff8f8;" if i == 0 else ""
    rows += f"""<tr style="{champion_style}">
        <td style="padding:10px 8px;text-align:center;font-weight:700;color:#8b0000;border-bottom:1px solid #f0f0f0;">{i+1}</td>
        <td style="padding:10px 14px;text-align:left;font-weight:600;color:#111;border-bottom:1px solid #f0f0f0;">{row['team']}</td>
        <td style="padding:10px 8px;text-align:center;color:#333;border-bottom:1px solid #f0f0f0;">{int(row['cur_pts'])}</td>
        <td style="padding:10px 8px;text-align:center;color:#333;border-bottom:1px solid #f0f0f0;">{row['exp_pts']:.1f}</td>
        {pos_cells}
    </tr>"""

html = f"""
<div style="background:white;border-radius:12px;overflow-x:auto;box-shadow:0 2px 10px rgba(0,0,0,0.06);">
<table style="width:100%;border-collapse:collapse;font-size:0.9rem;">
  <thead><tr>
    <th {th}>POS</th>
    <th {th_l}>TEAM</th>
    <th {th}>PTS</th>
    <th {th}>xPTS</th>
    {pos_headers}
  </tr></thead>
  <tbody>{rows}</tbody>
</table>
</div>"""

st.markdown(html, unsafe_allow_html=True)

# ── CSV Download ───────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download table as CSV",
    data=csv,
    file_name="apl_simulation_results.csv",
    mime="text/csv"
)

# ── How It Works ───────────────────────────────────────────
steps = [
    ("Historical Data", "APL results from 2020–2025 used to build team strength priors via Bayesian MCMC."),
    ("Current Season", "2025–26 standings used as the starting point for all simulations."),
    ("Team Strengths", "Attack and defense ratings estimated per team using posterior distributions."),
    ("Match Probabilities", "Home and away goal counts simulated using Poisson distributions."),
    ("Monte Carlo", "All remaining fixtures simulated 10,000 times across the full posterior."),
    ("Final Standings", "Each simulation produces a final table ranked by points, goal difference, and goals scored."),
    ("Probability Table", "10,000 outcomes aggregated into a final position probability distribution."),
]

steps_html = "".join([
    f'<div class="how-step"><div class="step-num">{i+1}</div>'
    f'<div class="step-text"><b>{t}:</b> {d}</div></div>'
    for i, (t, d) in enumerate(steps)
])

st.markdown(f"""
<div class="how-card">
  <div class="how-title">How This Simulation Works</div>
  {steps_html}
</div>
""", unsafe_allow_html=True)