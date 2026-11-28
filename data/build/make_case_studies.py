"""Data for Chapter 7 (two end-to-end case studies). Seed 2040.

usage: python3 make_case_studies.py DATA_DIR

Writes, next to the book's other files:
  soccer_case_database_simulated.csv   the club's testing + GPS database, one row per player:
                                       the 2025-26 first-team players with 900+ league minutes
                                       (their real pre-season tests from fitness_testing / soccer_body_comp
                                       and their season KPIs from catapult_season), plus 78 archive players
                                       from the four previous seasons (simulated here)
  runner_case_study_simulated.csv      the 60 runners of Chapter 5 / Appendix C (laboratory, track, DXA)
                                       plus four new neuromuscular tests and the finishing-kick KPI
  runner_case_retest_simulated.csv     the same 60 runners retested after a 12-week block

Calibration (sources in the Chapter 7 doc, "Where the numbers come from"):
  soccer tests: centred on the squad's own pre-season results (Appendix B2), norms of Appendix C;
  KPI levels by position: Bradley et al. 2009 and the squad's 2025-26 season (Appendix A);
  KPI links: aerobic fitness with high-speed running (Krustrup et al. 2003; Rampinini et al. 2007),
  test speed with match peak speed, the match peak below the test maximum (Djaoui et al. 2017),
  strength with acceleration (Wisloff et al. 2004), acceleration counts mostly tactical (Harper et al. 2019).
  runner neuromuscular tests: collegiate male distance runners of Li et al. 2019 (CMJ 32 +/- 4 cm,
  50 m 6.1 +/- 0.25 s, back squat about 1.0 x body mass); drop-jump RSI 1.25 +/- 0.25 is an estimate;
  links to economy and to the finishing kick after Paavolainen et al. 1999 and Sandford et al. 2019.
All values are mock data modeled on publicly available real-world values, for educational purposes only.
"""
import sys, os
import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "."
rng = np.random.default_rng(2040)
f = lambda n: os.path.join(D, n)

# ------------------------------------------------------------------ SOCCER
tests = pd.read_csv(f("fitness_testing_simulated.csv"))
pre = tests[tests.phase == "Pre-season"].merge(
    pd.read_csv(f("soccer_body_comp_simulated.csv"))[["player", "fat_pct"]], on="player")
rsa = pre.filter(like="rsa_sprint")
pre["imtp_rel_N_kg"] = pre.imtp_peak_force_N / pre.body_mass_kg
pre["rsa_mean_s"] = rsa.mean(axis=1)
pre["rsa_dec_pct"] = (rsa.sum(axis=1) / (6 * rsa.min(axis=1)) - 1) * 100

# season KPIs of the current squad: league matches, 45+ minutes, GPS speed spikes removed
c = pd.read_csv(f("catapult_season_simulated.csv"))
fx = pd.read_csv(f("catapult_season_fixtures_simulated.csv"))
c = c[c["Activity Name"].isin(fx.loc[fx.competition == "League", "Activity Name"])]
c["min"] = pd.to_timedelta(c["Total Duration"]).dt.total_seconds() / 60
c.loc[c["Maximum Velocity"] > 36, "Maximum Velocity"] = np.nan
c["hsr"] = c["Velocity Band 4 Total Distance"] + c["Velocity Band 5 Total Distance"]
m = c.groupby(["Activity Name", "Player Name"]).agg(
    minutes=("min", "sum"), hsr=("hsr", "sum"), spr=("Velocity Band 5 Total Distance", "sum"),
    acc=("Acceleration B3 Total Efforts (Gen 2)", "sum"), vmax=("Maximum Velocity", "max")).reset_index()
m = m[m.minutes >= 45]
s = m.groupby("Player Name").agg(minutes=("minutes", "sum"), hsr=("hsr", "sum"), spr=("spr", "sum"),
                                 acc=("acc", "sum"), peak=("vmax", "max")).reset_index()
s = s[s.minutes >= 900]
for k in ["hsr", "spr", "acc"]:
    s[k] = s[k] / s.minutes * 90
cur = pre.merge(s, left_on="player", right_on="Player Name")
cur = pd.DataFrame({
    "player_id": cur.player_id, "player": cur.player, "season": "2025-26", "squad": "first team",
    "position": cur.position, "minutes": cur.minutes.round(0).astype(int),
    "body_mass_kg": cur.body_mass_kg, "fat_pct": cur.fat_pct, "cmj_cm": cur.cmj_cm,
    "imtp_rel_N_kg": cur.imtp_rel_N_kg.round(1), "sprint_10m_s": cur.sprint_10m_s,
    "sprint_30m_s": cur.sprint_30m_s, "t_test_s": cur.t_test_s, "rsa_mean_s": cur.rsa_mean_s.round(2),
    "rsa_dec_pct": cur.rsa_dec_pct.round(1), "vo2max": cur.vo2max_ml_kg_min,
    "hsr_per90": cur.hsr.round(0), "sprint_per90": cur.spr.round(0), "acc_per90": cur.acc.round(1),
    "peak_speed_kmh": cur.peak.round(1)})

# archive players: three latent qualities, speed-power (P), maximal strength (S), aerobic (A)
POS = {"Central Defender": 0.20, "Full Back": 0.20, "Central Midfielder": 0.20,
       "Wide Midfielder": 0.18, "Forward": 0.22}
n = 78
pos = rng.choice(list(POS), size=n, p=list(POS.values()))
R = np.array([[1.0, 0.45, 0.0], [0.45, 1.0, -0.10], [0.0, -0.10, 1.0]])
L = rng.multivariate_normal(np.zeros(3), R, size=n)
P, S, A = L.T

def test(w, sd_err=None):
    """z-score built from the latent qualities plus test-specific variation (unit variance)."""
    sig = np.array(w) @ L.T
    v = np.array(w) @ R @ np.array(w)
    return sig + np.sqrt(max(1 - v, 0.05)) * rng.standard_normal(n)

# position offsets (in test units) after the squad's own pre-season profile and Appendix C norms
OFF = {  # mass, fat, cmj, imtp, 10m, 30m, T, rsa, vo2
    "Central Defender":   (4.0, 0.6, 0.8, 1.5, 0.02, 0.06, 0.15, 0.08, -2.2),
    "Full Back":          (-1.0, -0.3, -0.2, 0.0, -0.01, -0.04, -0.10, -0.08, 1.0),
    "Central Midfielder": (-2.0, -0.2, -1.0, -1.0, 0.01, 0.02, -0.05, -0.05, 2.0),
    "Wide Midfielder":    (-2.5, -0.4, -0.3, -1.2, -0.02, -0.06, -0.05, -0.06, 1.2),
    "Forward":            (2.0, 0.2, 1.2, 0.8, -0.01, -0.03, 0.05, 0.08, -1.2)}
off = np.array([OFF[p] for p in pos])
season = rng.choice(["2021-22", "2022-23", "2023-24", "2024-25"], size=n)
squad = rng.choice(["first team", "U23"], size=n, p=[0.6, 0.4])
u23 = (squad == "U23").astype(float)          # younger players: a little weaker and less aerobic
P = P - 0.25 * u23; S = S - 0.45 * u23; A = A - 0.20 * u23
L = np.column_stack([P, S, A])

arch = pd.DataFrame({"player_id": [f"H{i:02d}" for i in range(1, n + 1)], "player": "",
                     "season": season, "squad": squad, "position": pos})
arch["body_mass_kg"] = (76.9 + off[:, 0] + 5.0 * (0.35 * S + 0.94 * rng.standard_normal(n))).round(1)
arch["fat_pct"] = (10.9 + off[:, 1] + 1.5 * test([0, 0, -0.40])).round(1)
arch["cmj_cm"] = (36.8 + off[:, 2] + 4.0 * test([0.62, 0.30, 0.0])).round(1)
arch["imtp_rel_N_kg"] = (36.2 + off[:, 3] + 4.7 * test([0.15, 0.80, 0.0])).round(1)
arch["sprint_10m_s"] = (1.542 + off[:, 4] - 0.072 * test([0.55, 0.35, 0.0])).round(2)
fly = 29.1 + 1.1 * test([0.88, 0.05, 0.0])                     # flying 20 m speed, km/h
arch["sprint_30m_s"] = (arch.sprint_10m_s + off[:, 5] + 20 / fly * 3.6).round(2)
arch["t_test_s"] = (9.99 + off[:, 6] - 0.40 * test([0.50, 0.15, 0.20])).round(2)
arch["rsa_mean_s"] = (7.30 + off[:, 7] - 0.23 * test([0.70, 0.0, 0.40])).round(2)
arch["rsa_dec_pct"] = np.clip(5.4 - 2.2 * test([0.0, 0.0, 0.50]), 1.2, None).round(1)
arch["vo2max"] = (58.8 + off[:, 8] + 3.0 * test([0.0, -0.05, 0.88])).round(1)
arch["minutes"] = rng.integers(900, 3060, size=n)

# season KPIs per 90 minutes, by position, from the latent qualities
KPI = {  # hsr, sprint, acc, peak speed
    "Central Defender": (590, 150, 21.0, 31.3), "Full Back": (900, 240, 32.0, 33.0),
    "Central Midfielder": (910, 200, 28.5, 32.0), "Wide Midfielder": (1140, 320, 33.0, 32.7),
    "Forward": (840, 235, 31.0, 32.2)}
k = np.array([KPI[p] for p in pos])
e = rng.standard_normal((n, 4))
arch["hsr_per90"] = (k[:, 0] * (1 + 0.11 * A + 0.045 * P + 0.085 * e[:, 0])).round(0)
arch["sprint_per90"] = (k[:, 1] * (1 + 0.15 * P + 0.08 * A + 0.15 * e[:, 1])).round(0)
arch["acc_per90"] = (k[:, 2] * (1 + 0.03 * S + 0.025 * P + 0.02 * A + 0.11 * e[:, 2])).round(1)
arch["peak_speed_kmh"] = (k[:, 3] + 0.85 * P + 0.55 * e[:, 3]).round(1)

db = pd.concat([cur, arch[cur.columns]], ignore_index=True)
db.to_csv(f("soccer_case_database_simulated.csv"), index=False)
print("soccer database", db.shape, db.position.value_counts().to_dict())

# ------------------------------------------------------------------ RUNNER
rng = np.random.default_rng(2041)
lab = pd.read_csv(f("track_5000m_simulated.csv"))
bat = pd.read_csv(f("runner_battery_simulated.csv"))
r = lab.merge(bat, on="runner")
dist = np.array([1200, 2400, 3600])
fits = [np.polyfit(t, dist, 1) for t in r[["tt_1200m_s", "tt_2400m_s", "tt_3600m_s"]].to_numpy()]
r["cs_m_s"] = [p[0] for p in fits]
r["d_prime_m"] = [p[1] for p in fits]
nr = len(r)
z = lambda x: (x - x.mean()) / x.std()
AER = (z(r.vvo2max) + z(r.lt_speed)) / 2; AER = z(AER)
ECO = -z(r.economy)
NM = z(0.45 * z(r.d_prime_m) + 0.20 * ECO + 0.15 * AER + 0.85 * rng.standard_normal(nr))

def rt(w):
    sig = w[0] * NM + w[1] * ECO + w[2] * AER
    v = np.var(sig, ddof=1)
    return sig + np.sqrt(max(1 - v, 0.05)) * rng.standard_normal(nr)

r["cmj_cm"] = (32.4 + 4.0 * rt([0.78, 0.0, 0.0])).round(1)
r["dj_rsi"] = (1.25 + 0.25 * rt([0.55, 0.35, 0.0])).round(2)
r["squat_rel"] = (1.00 + 0.15 * rt([0.55, 0.25, 0.0])).round(2)
r["sprint_50m_s"] = (6.12 - 0.25 * rt([0.75, 0.0, 0.15])).round(2)
# finishing kick: how much faster the last 400 m is than the race average lap (%)
avg_lap = r.time_5k / 12.5
kick = 12.0 + 2.1 * NM + 0.9 * AER + 1.9 * rng.standard_normal(nr)
r["last400_s"] = (avg_lap * (1 - kick / 100)).round(1)
r["kick_pct"] = ((1 - r.last400_s / avg_lap) * 100).round(1)
keep = ["runner", "body_mass_kg", "fat_pct", "vo2max", "lt_speed", "vvo2max", "economy",
        "cs_m_s", "d_prime_m", "cmj_cm", "dj_rsi", "squat_rel", "sprint_50m_s", "time_5k", "last400_s", "kick_pct"]
r["cs_m_s"] = r.cs_m_s.round(3); r["d_prime_m"] = r.d_prime_m.round(0)
r[keep].to_csv(f("runner_case_study_simulated.csv"), index=False)
print("runner case", r[keep].shape)

# retest after a 12-week block: true change (group effect x individual response) + test error
GROUP = {"vo2max": 1.0, "lt_speed": 1.5, "vvo2max": 1.2, "economy": -1.5, "cs_m_s": 1.2, "d_prime_m": 0.0,
         "cmj_cm": 2.0, "dj_rsi": 3.0, "squat_rel": 5.0, "sprint_50m_s": -0.5}
R07 = {"vo2max": 2.0, "lt_speed": 3.4, "vvo2max": 3.0, "economy": -3.2, "cs_m_s": 3.0, "d_prime_m": 0.0,
       "cmj_cm": 4.0, "dj_rsi": 6.0, "squat_rel": 12.0, "sprint_50m_s": -1.0}
TE = {"vo2max": 2.6, "lt_speed": 0.12 / 16.3 * 100, "vvo2max": 0.34 / 18.6 * 100, "economy": 2.4,
      "cs_m_s": 0.4, "d_prime_m": 15.0, "cmj_cm": 3.5, "dj_rsi": 6.0, "squat_rel": 3.0, "sprint_50m_s": 1.2}
resp = np.clip(rng.normal(1.0, 0.6, nr), -0.5, None)
post = r[["runner"]].copy()
true_pct = {}
for v, g in GROUP.items():
    gg = np.where(r.runner == "R07", R07[v], g * resp)
    true_pct[v] = gg
    post[v] = r[v] * (1 + gg / 100) * (1 + TE[v] / 100 * rng.standard_normal(nr))
speed_gain = (true_pct["vvo2max"] + true_pct["lt_speed"] + true_pct["cs_m_s"]) / 3 * 0.9
race = 0.015 * rng.standard_normal(nr)
race[r.runner == "R07"] = 0.002          # R07 raced in good conditions both times
post["time_5k"] = r.time_5k / (1 + speed_gain / 100) * (1 + race)
rnd = {"vo2max": 1, "lt_speed": 2, "vvo2max": 2, "economy": 1, "cs_m_s": 3, "d_prime_m": 0, "cmj_cm": 1,
       "dj_rsi": 2, "squat_rel": 2, "sprint_50m_s": 2, "time_5k": 1}
for v, d in rnd.items():
    post[v] = post[v].round(d)
post.to_csv(f("runner_case_retest_simulated.csv"), index=False)
print("runner retest", post.shape)
