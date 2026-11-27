"""Simulate 16 weeks of integrated daily monitoring (SIMULATED DATA) for Appendix D:
morning HRV (ln RMSSD), countermovement jump (height, flight time, contraction time) and the
5-item wellness questionnaire, plus session RPE load and menstrual-cycle tracking, for 12 athletes
from four sports, women and men.

Outputs (in ../):
  monitoring_athletes_simulated.csv   one row per athlete (sport, sex, age, contraception)
  monitoring_daily_simulated.csv      one row per athlete per day (112 days x 12 athletes)
Instructor keys (here):
  monitoring_episodes_KEY.csv         the planted episodes and the signals they should move
  monitoring_faults_KEY.csv           the planted data faults

Calibration (Appendix D, "Where the numbers come from"):
  * ln RMSSD (1-min morning recording, smartphone app with chest strap): endurance 4.43 +/- 0.50
    (Krejci et al. 2018); team-sport women about 4.0-4.3 (Flatt & Esco 2016; Flatt, Esco & Nakamura 2017);
    within-athlete day-to-day CV about 5-10 % (Plews et al. 2012, 2013; Esco & Flatt 2014)
  * next-morning ln RMSSD falls after hard sessions and matches and recovers in 24-48 h
    (Stanley et al. 2013; Flatt, Esco & Nakamura 2017)
  * functional overreaching in endurance athletes can RAISE ln RMSSD and lower its CV
    (parasympathetic saturation: Le Meur et al. 2013; Plews et al. 2012); a taper raises it
  * illness: ln RMSSD falls in the days before symptoms (Plews et al. 2012, case report)
  * altitude: ln RMSSD falls in the first days above about 2,000 m, then partly recovers
    (Schmitt et al. 2015; assumption for the size of the drop)
  * eastward long-haul travel: sleep and HRV down for 3-5 days (Fowler et al. 2017)
  * luteal phase: lower vagal activity (meta-analysis d = -0.39, Schmalenberger et al. 2019);
    CMJ performance trivially affected by cycle phase (McNulty et al. 2020)
  * CMJ height day-to-day CV about 3-4 % (Claudino et al. 2017); contraction time CV about 6 %
    (Cormack et al. 2008); after a match height drops a little while FT:CT and RSImod drop more and
    for longer, 48-72 h (Cormack et al. 2008; Gathercole et al. 2015)
  * RSImod norms: men about 0.45-0.80 (power athletes high), women about 0.30-0.45
    (Sole et al. 2018; McMahon et al. 2018)
  * wellness items 1-5, higher = better, McLean et al. (2010) as in Appendix B3
  * subjective measures respond to load more consistently than objective ones (Saw et al. 2016)
  * low energy availability (REDs): falling HRV trend, rising fatigue, menstrual dysfunction
    (Mountjoy et al. 2023)
Mock data modeled on publicly available real-world values, for educational purposes only.
"""
import os
import numpy as np
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
data = os.path.dirname(here)
rng = np.random.default_rng(2031)

START = pd.Timestamp(2026, 1, 5)           # a Monday
DAYS = pd.date_range(START, periods=112)    # 16 weeks
ITEMS = ["fatigue", "sleep_quality", "soreness", "stress", "mood"]

# id, sport, sex, age, contraception, lnRMSSD mean, daily SD, CMJ cm, contraction time s
ATH = [
    ("W01", "Soccer", "F", 23, "none", 4.15, 0.30, 30.0, 0.80),
    ("W02", "Soccer", "F", 26, "none", 4.30, 0.32, 28.5, 0.83),
    ("W03", "Soccer", "F", 21, "combined pill", 3.95, 0.28, 31.5, 0.78),
    ("W04", "Soccer", "F", 24, "none", 4.05, 0.30, 29.0, 0.80),
    ("R01", "Distance running", "M", 27, "-", 4.55, 0.30, 36.0, 0.85),
    ("R02", "Distance running", "F", 22, "none", 4.40, 0.31, 27.0, 0.86),
    ("R03", "Distance running", "M", 25, "-", 4.35, 0.28, 34.0, 0.84),
    ("R04", "Distance running", "F", 29, "hormonal IUD", 4.25, 0.30, 26.0, 0.88),
    ("P01", "Sprinting", "M", 24, "-", 3.95, 0.28, 54.0, 0.68),
    ("P02", "Sprinting", "F", 22, "none", 4.05, 0.30, 41.0, 0.72),
    ("P03", "Weightlifting", "M", 26, "-", 3.75, 0.27, 52.0, 0.70),
    ("P04", "Volleyball", "F", 20, "none", 4.10, 0.30, 37.0, 0.76),
]
cols = ["athlete_id", "sport", "sex", "age", "contraception", "hrv0", "hrv_sd", "cmj0", "ct0"]
A = pd.DataFrame(ATH, columns=cols)

def wk(d):
    return (d - START).days // 7 + 1

def D(s):
    return pd.Timestamp(s)

# ---------------- training plans: session label and planned sRPE load (AU) -------------------
def plan(a, d):
    w, dow = wk(d), d.dayofweek  # Monday = 0
    s = a.sport
    if s in ("Soccer", "Volleyball"):
        lab, L = [("Training", 380), ("Training", 560), ("Training", 600), ("Training", 450),
                  ("Training (MD-1)", 260), ("Match", 820), ("Off", 0)][dow]
        if s == "Soccer" and w in (9, 10) and dow == 2:
            lab, L = "Match", 820                                  # congested fixtures
        if s == "Soccer" and w in (9, 10) and dow in (1, 3):
            lab, L = "Recovery / MD-1", 240
        if s == "Volleyball":
            L = int(L * 0.85)
    elif s == "Distance running":
        lab, L = [("Easy run", 350), ("Intervals", 760), ("Easy run", 380), ("Tempo", 700),
                  ("Easy / off", 180), ("Easy run", 360), ("Long run", 720)][dow]
        if a.athlete_id == "R01" and w in (8, 9, 10):
            L = int(L * 1.35)                                      # overload block
        if a.athlete_id == "R03" and w in (5, 6, 7):
            lab = lab + " (altitude camp)"
        if w == 15:
            L = int(L * 0.75)
        if w == 16:
            L = int(L * 0.55)
            if dow == 6:
                lab, L = "Race 10 km", 900
    elif s == "Sprinting":
        lab, L = [("Speed", 450), ("Weights", 420), ("Speed endurance", 520), ("Weights", 400),
                  ("Speed (short)", 300), ("Technical", 280), ("Off", 0)][dow]
        if dow == 5 and w in (6, 8, 12):
            lab, L = "Competition", 600
    else:  # weightlifting
        lab, L = [("Snatch / squat", 520), ("Clean & jerk", 500), ("Light technique", 300),
                  ("Squat / pulls", 540), ("Snatch / C&J", 500), ("Max-out", 560), ("Off", 0)][dow]
        if w in (6, 7, 8, 9):
            L = int(L * 1.40)
        if w == 10:
            L = int(L * 0.60)
    return lab, L

# ---------------- episodes (instructor key) ----------------------------------------------------
EPIS = [
    ("W01", D("2026-02-08"), D("2026-02-17"), "Illness (upper respiratory)", "HRV falls 2 days before symptoms; wellness and CMJ down; misses 3 days"),
    ("W02", START, DAYS[-1], "Strong luteal-phase HRV response (normal physiology)", "HRV dips in every luteal phase; should NOT be read as fatigue"),
    ("W03", D("2026-03-16"), D("2026-03-29"), "University exams (life stress)", "stress, sleep and mood down; HRV a little down; CMJ unchanged"),
    ("W04", D("2026-03-02"), D("2026-03-17"), "Congested fixtures, played every minute", "CMJ RSImod and FT:CT down more than height; soreness down; HRV dips with the extra matches"),
    ("R01", D("2026-02-23"), D("2026-03-15"), "Functional overreaching (overload block)", "HRV 7-day mean RISES and its CV falls; fatigue, soreness and CMJ down"),
    ("R01", D("2026-04-13"), D("2026-04-26"), "Taper before the 10 km race", "HRV up, CMJ up, wellness up"),
    ("R02", D("2026-02-16"), DAYS[-1], "Low energy availability (REDs warning signs)", "slow fall in HRV trend with rising CV, fatigue and mood worse, CMJ drifts down, periods stop"),
    ("R03", D("2026-02-02"), D("2026-02-22"), "Altitude camp, 2,100 m", "HRV drops in the first days then recovers; sleep worse for 3 nights"),
    ("P01", D("2026-03-16"), D("2026-03-22"), "Long-haul eastward travel to a competition", "sleep and HRV down 3-5 days; CMJ a little down"),
    ("P03", D("2026-02-09"), D("2026-03-15"), "Heavy strength block, then deload", "CMJ height and RSImod down, soreness down; HRV not informative; rebound in the deload week"),
]
E = pd.DataFrame(EPIS, columns=["athlete_id", "start", "end", "episode", "expected_signals"])

def ramp(d, s, e):
    """0 before s, rises to 1 at e."""
    return float(np.clip((d - s).days / max((e - s).days, 1), 0, 1))

def decay(d, s, tau):
    t = (d - s).days
    return float(np.exp(-t / tau)) if t >= 0 else 0.0

# ---------------- menstrual cycles ---------------------------------------------------------------
def cycles(a):
    """Return {date: cycle_day} for naturally cycling women; None otherwise."""
    if a.sex != "F" or a.contraception != "none":
        return None
    out = {}
    d0 = START - pd.Timedelta(days=int(rng.integers(0, 27)))
    while d0 <= DAYS[-1]:
        n = int(np.clip(rng.normal(28, 2), 24, 33))
        if a.athlete_id == "R02" and d0 > D("2026-01-25"):
            n = 200                                               # no period after mid-February
        for k in range(n):
            out[d0 + pd.Timedelta(days=k)] = k + 1
        d0 = d0 + pd.Timedelta(days=n)
    return out

def phase(cd, n_hint=28):
    if cd is None:
        return None
    if cd > 35:
        return "no period"
    if cd <= 5:
        return "menstrual"
    if cd <= 13:
        return "follicular"
    if cd <= 15:
        return "ovulatory"
    return "luteal"

# ---------------- simulate ---------------------------------------------------------------------
rows = []
for _, a in A.iterrows():
    cyc = cycles(a)
    style = {it: rng.normal({"fatigue": 3.5, "sleep_quality": 3.7, "soreness": 3.5, "stress": 3.8,
                              "mood": 3.9}[it] + rng.normal(0, 0.25), 0.15) for it in ITEMS}
    loads, labels = [], []
    for d in DAYS:
        lab, L = plan(a, d)
        if a.athlete_id == "W01" and D("2026-02-11") <= d <= D("2026-02-13"):
            lab, L = "Ill - no training", 0
        if a.athlete_id == "P01" and d == D("2026-03-16"):
            lab, L = "Travel (long-haul flight)", 0
        if lab == "Match" and a.sport == "Soccer":
            mins = 90 if a.athlete_id == "W04" else int(rng.choice([45, 60, 75, 90]))
            L = int(L * mins / 90)
        if L > 0:
            L = int(max(L * rng.normal(1, 0.10), 30))
        loads.append(L); labels.append(lab)
    loads = np.array(loads, float)
    Lbar = loads[loads > 0].mean()
    rel = (loads - Lbar) / Lbar                       # load relative to the athlete's normal
    hrv_ar = 0.0
    for i, d in enumerate(DAYS):
        aid = a.athlete_id
        prev = lambda k: rel[i - k] if i - k >= 0 else 0.0
        r_hrv = prev(1) + 0.4 * prev(2)
        r_nm = prev(1) + 0.6 * prev(2) + 0.3 * prev(3)
        r_w = prev(1) + 0.5 * prev(2) + 0.25 * prev(3)
        hrv_d, sd_mult = -0.10 * r_hrv, 1.0
        ht_pct, ct_pct = -0.025 * r_nm, 0.040 * r_nm
        w = dict.fromkeys(ITEMS, 0.0)
        w["fatigue"] -= 0.55 * r_w; w["soreness"] -= 0.60 * r_w; w["sleep_quality"] -= 0.12 * r_w
        if labels[i - 1 if i else 0] in ("Match", "Competition", "Race 10 km") and i:
            w["mood"] -= 0.15
        # cycle
        cd = cyc.get(d) if cyc else None
        ph = phase(cd)
        if ph == "luteal":
            hrv_d -= 0.22 if aid == "W02" else 0.09
        if ph == "menstrual" and cd is not None and cd <= 2:
            w["soreness"] -= 0.35; w["mood"] -= 0.25; w["fatigue"] -= 0.2
        if cd is not None and cd >= 26 and ph == "luteal":
            w["mood"] -= 0.2; w["sleep_quality"] -= 0.15
        # episodes
        if aid == "W01":
            s = D("2026-02-08")
            if s <= d <= D("2026-02-17"):
                k = (d - s).days
                f = [0.35, 0.7, 1.0, 1.0, 0.9, 0.7, 0.45, 0.3, 0.15, 0.05][k]
                hrv_d -= 0.38 * f
                if k >= 2:
                    ht_pct -= 0.06 * f; ct_pct += 0.05 * f
                    w["fatigue"] -= 1.4 * f; w["sleep_quality"] -= 0.9 * f; w["mood"] -= 0.8 * f; w["soreness"] -= 0.4 * f
        if aid == "W03" and D("2026-03-16") <= d <= D("2026-03-29"):
            w["stress"] -= 1.4; w["sleep_quality"] -= 0.9; w["mood"] -= 0.6; hrv_d -= 0.12
        if aid == "W04" and D("2026-03-02") <= d <= D("2026-03-17"):
            f = ramp(d, D("2026-03-02"), D("2026-03-12"))
            ct_pct += 0.16 * f; ht_pct -= 0.03 * f; w["soreness"] -= 1.0 * f; w["fatigue"] -= 0.6 * f
            hrv_d -= 0.03 * f
        if aid == "R01":
            if D("2026-02-23") <= d <= D("2026-03-15"):
                f = ramp(d, D("2026-02-23"), D("2026-03-05"))
                hrv_d += 0.25 * f + 0.10 * r_hrv            # parasympathetic saturation: load no longer lowers HRV
                sd_mult = 1 - 0.55 * f
                ht_pct -= 0.05 * f; ct_pct += 0.06 * f
                w["fatigue"] -= 1.1 * f; w["soreness"] -= 0.9 * f; w["mood"] -= 0.5 * f; w["sleep_quality"] -= 0.4 * f
            if d > D("2026-03-15") and d <= D("2026-03-22"):
                hrv_d += 0.08 * decay(d, D("2026-03-16"), 3)
            if D("2026-04-13") <= d <= D("2026-04-26"):
                f = ramp(d, D("2026-04-13"), D("2026-04-22"))
                hrv_d += 0.10 * f; ht_pct += 0.03 * f; ct_pct -= 0.03 * f
                w["fatigue"] += 0.4 * f; w["soreness"] += 0.4 * f
        if aid in ("R03", "R04", "R02") and D("2026-04-13") <= d <= D("2026-04-26"):
            f = ramp(d, D("2026-04-13"), D("2026-04-22"))
            hrv_d += 0.06 * f; ht_pct += 0.02 * f; w["fatigue"] += 0.3 * f
        if aid == "R02" and d >= D("2026-02-16"):
            f = ramp(d, D("2026-02-16"), DAYS[-1])
            hrv_d -= 0.32 * f; sd_mult = 1 + 0.5 * f
            ht_pct -= 0.07 * f; ct_pct += 0.05 * f
            w["fatigue"] -= 1.0 * f; w["mood"] -= 0.8 * f; w["sleep_quality"] -= 0.4 * f
        if aid == "R03" and D("2026-02-02") <= d <= D("2026-02-24"):
            hrv_d -= 0.06 + 0.30 * decay(d, D("2026-02-02"), 4)
            w["sleep_quality"] -= 0.9 * decay(d, D("2026-02-02"), 2.5)
            if d > D("2026-02-22"):
                hrv_d += 0.06
        if aid == "P01" and D("2026-03-16") <= d <= D("2026-03-23"):
            g = decay(d, D("2026-03-17"), 3.0) if d >= D("2026-03-17") else 0.6
            hrv_d -= 0.45 * g; w["sleep_quality"] -= 1.8 * g; w["fatigue"] -= 1.2 * g; w["mood"] -= 0.4 * g; ht_pct -= 0.045 * g
        if aid == "P03":
            if D("2026-02-09") <= d <= D("2026-03-08"):
                f = ramp(d, D("2026-02-09"), D("2026-02-28"))
                ht_pct -= 0.07 * f; ct_pct += 0.08 * f; w["soreness"] -= 1.0 * f; w["fatigue"] -= 0.5 * f; hrv_d -= 0.08 * f
            if D("2026-03-09") <= d <= D("2026-03-22"):
                f = ramp(d, D("2026-03-09"), D("2026-03-14"))
                ht_pct += 0.025 * f; ct_pct -= 0.03 * f; w["soreness"] += 0.3 * f
        # ---- HRV (AR(1) day-to-day noise)
        sd = a.hrv_sd * sd_mult
        hrv_ar = 0.25 * hrv_ar + rng.normal(0, sd * np.sqrt(1 - 0.25 ** 2))
        ln_rmssd = a.hrv0 + hrv_d + hrv_ar
        # ---- CMJ on test days
        testdays = {"Soccer": (0, 3), "Volleyball": (0, 3), "Distance running": (0, 3),
                    "Sprinting": (0, 2, 4), "Weightlifting": (0, 2, 4)}[a.sport]
        ht = ft = ct = np.nan
        if d.dayofweek in testdays and labels[i] not in ("Ill - no training", "Travel (long-haul flight)"):
            ht = a.cmj0 * (1 + ht_pct) * (1 + rng.normal(0, 0.035))
            ct = a.ct0 * (1 + ct_pct) * (1 + rng.normal(0, 0.06))
            ft = np.sqrt(8 * ht / 100 / 9.81) * 1000
            ct = ct * 1000
        # ---- wellness
        ans = {}
        for it in ITEMS:
            v = style[it] + w[it] + rng.normal(0, 0.55)
            ans[it] = int(np.clip(np.round(v), 1, 5))
        rows.append(dict(date=d.strftime("%d/%m/%Y"), week=wk(d), weekday=d.day_name()[:3],
                         athlete_id=aid, sport=a.sport, sex=a.sex,
                         session=labels[i], srpe_au=int(loads[i]),
                         ln_rmssd=round(ln_rmssd, 2),
                         cmj_height_cm=round(ht, 1) if ht == ht else np.nan,
                         flight_time_ms=round(ft) if ft == ft else np.nan,
                         contraction_time_ms=round(ct) if ct == ct else np.nan,
                         **ans,
                         cycle_day=cd if cd is not None and cd <= 60 else (np.nan if cd is None else cd),
                         cycle_phase=ph if ph else ("hormonal contraception" if a.sex == "F" else "")))

df = pd.DataFrame(rows)

# ---------------- missing data and faults --------------------------------------------------------
faults = []
# ordinary missed mornings: HRV about 7 %, questionnaire about 5 %
for i in df.index:
    if rng.random() < 0.07:
        df.loc[i, "ln_rmssd"] = np.nan
    if rng.random() < 0.05:
        df.loc[i, ITEMS] = np.nan
# travel day: no HRV recording
df.loc[(df.athlete_id == "P01") & (df.date == "16/03/2026"), "ln_rmssd"] = np.nan
# P04 compliance collapses after week 8 (HRV and questionnaire)
m = (df.athlete_id == "P04") & (df.week >= 9)
idx = df[m].index[rng.random(m.sum()) < 0.45]
df.loc[idx, "ln_rmssd"] = np.nan
idx2 = df[m].index[rng.random(m.sum()) < 0.35]
df.loc[idx2, ITEMS] = np.nan
faults.append(("P04", "weeks 9-16", "compliance", "about 45 % of HRV and 35 % of questionnaires missing", "report compliance; do not trust a 7-day mean built from 2-3 values"))
# R04 device change: phone camera from week 11, higher values and more scatter
m = (df.athlete_id == "R04") & (df.week >= 11) & df.ln_rmssd.notna()
df.loc[m, "ln_rmssd"] = (df.loc[m, "ln_rmssd"] + 0.18 + rng.normal(0, 0.25, m.sum())).round(2)
faults.append(("R04", "from 16/03/2026", "device change", "switched from chest strap to phone camera: +0.18 offset and more noise", "restart the baseline; note device in the log"))
# HRV artefacts (ectopic beats / movement)
for aid, dt, v in [("W02", "03/02/2026", 6.21), ("R03", "11/03/2026", 2.05), ("P02", "21/01/2026", 5.97)]:
    df.loc[(df.athlete_id == aid) & (df.date == dt), "ln_rmssd"] = v
    faults.append((aid, dt, "HRV artefact", f"ln RMSSD = {v}, outside 2.5-5.8", "set to missing"))
# CMJ entered in metres instead of cm
m = df[(df.athlete_id == "W03") & df.cmj_height_cm.notna()].index[10]
df.loc[m, "cmj_height_cm"] = round(df.loc[m, "cmj_height_cm"] / 100, 3)
faults.append(("W03", df.loc[m, "date"], "CMJ unit error", "height typed in metres", "multiply by 100 or set to missing"))
# wellness typo
m = df[(df.athlete_id == "R03") & df.fatigue.notna()].index[40]
df.loc[m, "soreness"] = 44
faults.append(("R03", df.loc[m, "date"], "questionnaire typo", "soreness = 44", "set to missing"))
# P02 straight-lining weeks 10-13
m = (df.athlete_id == "P02") & df.week.between(10, 13) & df.fatigue.notna()
df.loc[m, ITEMS] = 4
faults.append(("P02", "weeks 10-13", "straight-lining", "all five items = 4 every day", "item SD = 0 for weeks; talk to the athlete"))
# duplicate row
dup = df[(df.athlete_id == "W01") & (df.date == "26/01/2026")]
df = pd.concat([df, dup]).sort_index(kind="stable").reset_index(drop=True)
faults.append(("W01", "26/01/2026", "duplicate row", "same morning exported twice", "drop duplicates"))

for c in ITEMS:
    df[c] = df[c].astype("Int64")
for c in ["flight_time_ms", "contraction_time_ms", "cycle_day"]:
    df[c] = df[c].astype("Int64")

df.to_csv(f"{data}/monitoring_daily_simulated.csv", index=False)
A[["athlete_id", "sport", "sex", "age", "contraception"]].to_csv(f"{data}/monitoring_athletes_simulated.csv", index=False)
E.assign(start=E.start.dt.strftime("%d/%m/%Y"), end=E.end.dt.strftime("%d/%m/%Y")).to_csv(f"{here}/monitoring_episodes_KEY.csv", index=False)
pd.DataFrame(faults, columns=["athlete_id", "when", "fault", "what", "fix"]).to_csv(f"{here}/monitoring_faults_KEY.csv", index=False)
# ---------------- the staff log: what the coaches and medical staff knew ------------------------
LOG = [
    ("W01", "10/02/2026", "13/02/2026", "Medical", "Sore throat and fever reported on 10 Feb; no training 11-13 Feb"),
    ("W03", "16/03/2026", "29/03/2026", "Life", "University exam period"),
    ("W01", "02/03/2026", "15/03/2026", "Schedule", "Two matches a week (cup and league)"),
    ("W02", "02/03/2026", "15/03/2026", "Schedule", "Two matches a week (cup and league)"),
    ("W03", "02/03/2026", "15/03/2026", "Schedule", "Two matches a week (cup and league)"),
    ("W04", "02/03/2026", "15/03/2026", "Schedule", "Two matches a week (cup and league); played every minute"),
    ("R01", "23/02/2026", "15/03/2026", "Training", "Overload block, about +35 % load"),
    ("R03", "02/02/2026", "22/02/2026", "Training", "Altitude camp, 2,100 m"),
    ("R01", "13/04/2026", "26/04/2026", "Training", "Taper; 10 km race on 26 Apr"),
    ("R02", "13/04/2026", "26/04/2026", "Training", "Taper; 10 km race on 26 Apr"),
    ("R03", "13/04/2026", "26/04/2026", "Training", "Taper; 10 km race on 26 Apr"),
    ("R04", "13/04/2026", "26/04/2026", "Training", "Taper; 10 km race on 26 Apr"),
    ("P01", "16/03/2026", "22/03/2026", "Travel", "Long-haul flight east (+8 h) to a competition"),
    ("P03", "09/02/2026", "08/03/2026", "Training", "Heavy strength block"),
    ("P03", "09/03/2026", "15/03/2026", "Training", "Deload week"),
]
pd.DataFrame(LOG, columns=["athlete_id", "date_from", "date_to", "category", "note"]).to_csv(
    f"{data}/monitoring_log_simulated.csv", index=False)
print(df.shape)
