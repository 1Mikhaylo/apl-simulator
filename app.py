import re, requests
import numpy as np
import pandas as pd
import streamlit as st
from bs4 import BeautifulSoup
from scipy.stats import poisson
from itertools import permutations

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="APL Simulator",
    page_icon="⚽",
    layout="wide",
)

# ── Styles ─────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 2.4rem;
        font-weight: 800;
        color: #1a5276;
        letter-spacing: 2px;
        margin-bottom: 0;
    }
    .sub-title {
        text-align: center;
        color: #555;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .divider { border-top: 3px solid #1a5276; margin: 1rem auto; width: 80px; }
    .info-box {
        background: #f0f4f8;
        border-radius: 10px;
        padding: 1.2rem 2rem;
        margin-bottom: 2rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────
st.markdown('<p class="main-title">AZERBAIJAN PREMIER LEAGUE SIMULATOR</p>', unsafe_allow_html=True)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Data-driven forecasts for final positions · Simulates every remaining fixture <b>10,000 times</b></p>', unsafe_allow_html=True)

# ── Load model files ───────────────────────────────────────
@st.cache_data
def load_model():
    strengths = pd.read_csv("data/team_strengths.csv")
    home_adv  = float(np.load("data/home_adv.npy"))
    att = dict(zip(strengths["team"], strengths["attack"]))
    dff = dict(zip(strengths["team"], strengths["defense"]))
    return att, dff, home_adv

att, dff, home_adv = load_model()

# ── Scrape current 2025-26 standings ──────────────────────
@st.cache_data(ttl=3600)
def get_standings():
    HDR  = {"User-Agent": "Mozilla/5.0 (compatible; research bot)"}
    url  = "https://en.wikipedia.org/wiki/2025%E2%80%9326_Azerbaijan_Premier_League"
    resp = requests.get(url, headers=HDR, timeout=10)
    soup = BeautifulSoup(resp.text, "html.parser")

    ABBR = {
        "ARA":"Araz",    "GAB":"Gabala",      "IMI":"Imishli",
        "KAP":"Kapaz",   "KRV":"Karvan",      "NEF":"Neftchi",
        "QAR":"Qarabag", "SAB":"Sabah",       "SHA":"Shamakhi",
        "SUM":"Sumgayit","TUR":"Turan Tovuz", "ZIR":"Zira",
    }
    TEAM_MAP = {
        "Araz-Naxçıvan":"Araz", "Neftçi":"Neftchi", "Qarabağ":"Qarabag",
        "Sumqayıt":"Sumgayit",  "Şamaxı":"Shamakhi","İmişli":"Imishli",
        "Gabala":"Gabala",       "Kapaz":"Kapaz",    "Zira":"Zira",
        "Sabah":"Sabah",         "Karvan":"Karvan",  "Turan Tovuz":"Turan Tovuz",
    }
    VALID = set(ABBR.values())

    tbl   = soup.find_all("table")[6]
    rows  = tbl.find_all("tr")
    header = rows[0].find_all(["td","th"])
    away_order = [ABBR.get(c.get_text(strip=True)) for c in header[1:]]

    records = []
    for row in rows[1:]:
        cells = row.find_all(["td","th"])
        if not cells: continue
        home = TEAM_MAP.get(cells[0].get_text(strip=True), cells[0].get_text(strip=True))
        if home not in VALID: continue
        for j, cell in enumerate(cells[1:]):
            m = re.match(r"(\d+)[–\-](\d+)", cell.get_text(strip=True))
            if not m or j >= len(away_order) or not away_order[j]: continue
            away = away_order[j]
            if home == away: continue
            records.append({"home_team":home,"away_team":away,
                             "home_goals":int(m.group(1)),"away_goals":int(m.group(2))})

    df = pd.DataFrame(records)
    teams = sorted(df["home_team"].unique())

    # Build standings table
    table = {t: {"pts":0,"gf":0,"ga":0,"gp":0} for t in teams}
    for _, r in df.iterrows():
        h, a, hg, ag = r["home_team"], r["away_team"], r["home_goals"], r["away_goals"]
        table[h]["gf"] += hg; table[h]["ga"] += ag; table[h]["gp"] += 1
        table[a]["gf"] += ag; table[a]["ga"] += hg; table[a]["gp"] += 1
        if hg > ag:   table[h]["pts"] += 3
        elif ag > hg: table[a]["pts"] += 3
        else:         table[h]["pts"] += 1; table[a]["pts"] += 1

    return df, table, teams

# ── Build remaining fixtures ───────────────────────────────
def get_remaining(df_cur, teams):
    played = {}
    for _, r in df_cur.iterrows():
        k = (r["home_team"], r["away_team"])
        played[k] = played.get(k, 0) + 1

    remaining, done = [], set()
    for a, b in permutations(teams, 2):
        if (b,a) in done: continue
        done.add((a,b))
        n_ab = played.get((a,b), 0)
        n_ba = played.get((b,a), 0)
        left = 3 - n_ab - n_ba
        if left <= 0: continue
        r_ab = max(0, min(left, 2 - n_ab))
        r_ba = left - r_ab
        for _ in range(r_ab): remaining.append({"home_team":a,"away_team":b})
        for _ in range(r_ba): remaining.append({"home_team":b,"away_team":a})
    return remaining

# ── Monte Carlo ────────────────────────────────────────────
def run_simulation(table, fixtures, teams, att, dff, home_adv, n=10_000):
    n_teams = len(teams)
    pos_counts = {t: np.zeros(n_teams, dtype=int) for t in teams}
    pts_arr    = {t: np.zeros(n, dtype=float) for t in teams}

    for sim in range(n):
        pts = {t: table[t]["pts"] for t in teams}
        gf  = {t: table[t]["gf"]  for t in teams}
        ga  = {t: table[t]["ga"]  for t in teams}

        for fix in fixtures:
            h, a = fix["home_team"], fix["away_team"]
            if h not in att or a not in att: continue
            lh = np.exp(home_adv + att[h] - dff[a])
            la = np.exp(att[a]            - dff[h])
            hg = poisson.rvs(lh)
            ag = poisson.rvs(la)
            gf[h] += hg; ga[h] += ag
            gf[a] += ag; ga[a] += hg
            if hg > ag:   pts[h] += 3
            elif ag > hg: pts[a] += 3
            else:         pts[h] += 1; pts[a] += 1

        order = sorted(teams, key=lambda t: (pts[t], gf[t]-ga[t], gf[t]), reverse=True)
        for pos, t in enumerate(order):
            pos_counts[t][pos] += 1
            pts_arr[t][sim] = pts[t]

    return pos_counts, pts_arr

# ── Color scale for heatmap ────────────────────────────────
def pct_color(val):
    if val == 0: return "background-color: #f8f9fa; color: #aaa;"
    g = int(255 - val * 2.2)
    g = max(100, min(255, g))
    return f"background-color: rgba(40,{g},40,{min(val/100+0.1,1):.2f}); color: #000;"

# ── Main UI ────────────────────────────────────────────────
with st.spinner("Fetching live standings from Wikipedia..."):
    try:
        df_cur, table, teams = get_standings()
        st.success(f"✅  Live data loaded · {len(df_cur)} matches played")
    except Exception as e:
        st.error(f"Could not fetch live data: {e}")
        st.stop()

fixtures  = get_remaining(df_cur, teams)
n_played  = len(df_cur)
n_remain  = len(fixtures)

col1, col2, col3 = st.columns(3)
col1.metric("Teams",            len(teams))
col2.metric("Matches played",   n_played)
col3.metric("Remaining",        n_remain)

if st.button("▶  Run 10,000 Simulations", type="primary", use_container_width=True):
    with st.spinner("Simulating season... (~15 sec)"):
        pos_counts, pts_arr = run_simulation(table, fixtures, teams, att, dff, home_adv)

    # Build results dataframe
    rows = []
    n_teams = len(teams)
    cur_order = sorted(teams, key=lambda t: (table[t]["pts"], table[t]["gf"]-table[t]["ga"]), reverse=True)

    for t in cur_order:
        p   = pos_counts[t] / 10_000 * 100
        exp = float(pts_arr[t].mean())
        gp  = table[t]["gp"]
        rows.append({
            "Team": t,
            "GP":   gp,
            "Pts":  table[t]["pts"],
            "ExpPts": round(exp, 1),
            **{str(i+1): round(p[i], 1) for i in range(n_teams)}
        })

    df_res = pd.DataFrame(rows).reset_index(drop=True)
    df_res.index = df_res.index + 1
    df_res.index.name = "POS"

    st.markdown("---")
    st.markdown(f"### 🇦🇿 Azerbaijan Premier League 2025-26 — Simulation Results")

    pos_cols = [str(i+1) for i in range(n_teams)]

    def style_row(row):
        return [pct_color(v) if c in pos_cols else "" for c, v in zip(row.index, row)]

    styled = (
        df_res.style
        .apply(style_row, axis=1)
        .format({c: "{:.1f}%" for c in pos_cols})
        .format({"ExpPts": "{:.1f}"})
    )
    st.dataframe(styled, use_container_width=True, height=480)

    # CSV download
    csv = df_res.to_csv()
    st.download_button("⬇  Download table as CSV", csv, "apl_simulation.csv", "text/csv")

    # How it works
    st.markdown("---")
    with st.expander("📌 How This Simulation Works"):
        st.markdown("""
1. **Historical Data** – 5 seasons of APL results (2020-21 → 2024-25) scraped from Wikipedia.
2. **Bayesian Model** – Team attack & defense strengths estimated via PyMC (Poisson / ZeroSumNormal priors).
3. **Live Standings** – Current 2025-26 standings fetched live from Wikipedia.
4. **Remaining Fixtures** – Inferred from the 3-game-per-pair schedule format.
5. **Monte Carlo** – 10,000 full season simulations using Poisson-distributed goal sampling.
6. **Final Positions** – Aggregated into probability distributions per team per position.
        """)
else:
    st.info("👆 Press the button above to run the simulation.") 
