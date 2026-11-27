"""Simulate daily CMJ monitoring and pre/mid/post-season fitness testing (SIMULATED DATA)
for the same squad and season as catapult_season_simulated.csv.

Inputs (same folder layout as the repository):
  ../catapult_season_simulated.csv, ../catapult_season_fixtures_simulated.csv
  squad_profiles_KEY.csv, availability_KEY.csv   (written by make_catapult_season.py)

Outputs:
  ../squad_roster_simulated.csv        player_id, name, position, height, body mass
  ../cmj_daily_simulated.csv           one row per player per testing day (2 jumps + mean)
  ../fitness_testing_simulated.csv     pre / mid / post-season test battery
  cmj_fatigue_KEY.csv                  the hidden fatigue episodes (instructor key)

Calibration (see Appendix B, "Where the numbers come from"):
  * CMJ by position: Haugen et al. 2013 IJSPP 8:148 (FW 40.0, DEF 39.5, MID 37.5 cm)
  * post-match CMJ: Silva et al. 2018 Sports Med 48:539 (-5.5 % post, -5.9 % 24 h, -3.2 % 48 h,
    -4.2 % 72 h); weeks without a match +2.3 % (Silva RS et al. 2021 Front Physiol 12:690353)
  * day-to-day CMJ noise: CV < 5 % (Gathercole et al. 2015, cited in Silva RS 2021); 3.5 % used
  * sprint splits by position: Haugen et al. 2013 (0-10, 10-20, 20-30 m)
  * IMTP: Badby et al. 2025 J Sports Sci (professional EFL: 3031 +/- 549 N, 37.4 +/- 5.4 N/kg)
  * VO2max: Tonnessen et al. 2013 IJSPP 8:323 (61-64 ml/kg/min; MF > DEF > FW; wide players set above CD, own assumption);
    Clark et al. 2008 JSSM 7:157 (61.6)
  * RSA 6 x 40 m shuttle: Rampinini et al. 2009 APNM 34:1048 (best 6.86, mean 7.17 s, dec 4.5 %;
    RSA mean vs VO2max r = -0.45)
  * seasonal change from start of pre-season: Silva JR 2022 PeerJ 10:e14082 (review)
  * T-test (change of direction): professional male soccer players 9.48 +/- 0.38 s
    (Kutlu et al. 2012 J Hum Kinet 33:143); squad set slightly slower, 9.65 s at mid-season;
    test-retest ICC 0.90 in men (Sassi et al. 2009 JSCR 23:1644), noise 2 % per test
"""
import sys, os
from datetime import date, timedelta
import numpy as np
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
data = os.path.dirname(here)
rng = np.random.default_rng(2027)

P = pd.read_csv(f"{here}/squad_profiles_KEY.csv").set_index("name")
avail = pd.read_csv(f"{here}/availability_KEY.csv", parse_dates=["date"])
fx = pd.read_csv(f"{data}/catapult_season_fixtures_simulated.csv")
fx["date"] = pd.to_datetime(fx["date"], dayfirst=True)
gps = pd.read_csv(f"{data}/catapult_season_simulated.csv")
gps["date"] = pd.to_datetime(gps["Date"], dayfirst=True)
gps["min"] = pd.to_timedelta(gps["Total Duration"]).dt.total_seconds() / 60
gps["hsr"] = gps["Velocity Band 4 Total Distance"] + gps["Velocity Band 5 Total Distance"]

# ---- roster --------------------------------------------------------------------------
GRP = {"Central Defender": "DEF", "Full Back": "DEF", "Central Midfielder": "MID",
       "Wide Midfielder": "MID", "Forward": "FW"}
MASS = {"Central Defender": 80.2, "Full Back": 73.5, "Central Midfielder": 72.0,   # Keytsman 2024
        "Wide Midfielder": 72.4, "Forward": 79.0}
HEIGHT = {"Central Defender": 188, "Full Back": 179, "Central Midfielder": 180, "Wide Midfielder": 177,
          "Forward": 183}
roster = pd.DataFrame({"player_id": [f"P{i + 1:02d}" for i in range(len(P))], "name": P.index,
                       "position": P.pos.values})
roster["height_cm"] = [round(HEIGHT[p] + rng.normal(0, 4)) for p in roster.position]
roster["body_mass_kg"] = [round(MASS[p] + 0.9 * (h - HEIGHT[p]) + rng.normal(0, 3.5), 1)
                          for p, h in zip(roster.position, roster.height_cm)]
roster["age"] = rng.integers(19, 34, len(roster))
roster.to_csv(f"{data}/squad_roster_simulated.csv", index=False)
R = roster.set_index("name")

# ---- player-level physical qualities (linked to the GPS profile) ---------------------
def z(s):
    return (s - s.mean()) / s.std()

# within-position standing of each player in the GPS model
zpos = lambda col: P.groupby("pos")[col].transform(lambda s: (s - s.mean()) / s.std()).fillna(0)
z_run = (0.5 * zpos("td") + 0.5 * zpos("vhir"))          # aerobic / repeated-effort engine
z_spd = zpos("vmax")                                       # top-speed quality

CMJ_POS = {"FW": (40.0, 4.9), "DEF": (39.5, 5.0), "MID": (37.5, 3.7)}
SPR = {"FW": (1.50, 1.23, 1.13), "DEF": (1.53, 1.25, 1.15), "MID": (1.54, 1.26, 1.16)}
# by position: midfielders highest, forwards lowest (Tonnessen 2013: MF ~2 above FW, ~1 above DEF);
# wide players (FB, WM) above central defenders, as their match running demands more
VO2 = {"Central Midfielder": 63.8, "Wide Midfielder": 63.2, "Full Back": 62.6,
       "Central Defender": 60.9, "Forward": 60.8}
z_run = 0.3 * zpos("td") + 0.7 * zpos("vhir")             # HSR-dominant engine for VO2max
q = pd.DataFrame(index=P.index)
q["grp"] = P.pos.map(GRP)
q["cmj"] = [CMJ_POS[g][0] + CMJ_POS[g][1] * (0.45 * zs + 0.89 * rng.normal()) * 0.85
            for g, zs in zip(q.grp, z_spd)]
q["imtp_rel"] = 37.4 + 4.5 * (0.45 * z(q.cmj) + 0.89 * rng.normal(size=len(q)))
q["mass"] = R.body_mass_kg
q["imtp"] = q.imtp_rel * q.mass
spd = -(0.55 * z_spd + 0.35 * z(q.cmj) + 0.76 * rng.normal(size=len(q)))   # + = slower
q["t10"] = [SPR[g][0] + 0.055 * s for g, s in zip(q.grp, spd)]
q["t30"] = [sum(SPR[g]) + 0.11 * s for g, s in zip(q.grp, spd)]
q["vo2"] = [VO2[p] + 3.0 * (0.8 * zr + 0.6 * rng.normal()) for p, zr in zip(P.pos, z_run)]
q["cod"] = 9.65 + 0.30 * (0.5 * spd + 0.87 * rng.normal(size=len(q)))   # T-test, Kutlu et al. 2012
q["rsa_best"] = 6.86 + 0.13 * (0.7 * spd + 0.71 * rng.normal(size=len(q)))
q["rsa_dec"] = np.clip(4.5 + 1.9 * (-0.65 * z(q.vo2) + 0.76 * rng.normal(size=len(q))), 1.5, 10)
q["rsa_mean"] = q.rsa_best * (1 + q.rsa_dec / 100)

# ---- pre / mid / post-season testing ---------------------------------------------------
# change relative to the MID-season level (norms describe in-season players). Silva 2022:
# from start of pre-season, VO2max +6.4 % to mid, +4.2 % to end; CMJ +4.0 / +3.3 %;
# sprint 30 m 3.1 / 3.3 % faster; COD 2.5 / 2.4 %; RSA mean 1.4 / 1.6 %.
PH = {"Pre-season":  dict(date=date(2025, 7, 7),  vo2=1 / 1.064, cmj=1 / 1.040, spr=1.031, cod=1.025, rsa=1.014, imtp=0.96, mass=1.015),
      "Mid-season":  dict(date=date(2025, 12, 16), vo2=1.0,        cmj=1.0,        spr=1.0,   cod=1.0,   rsa=1.0,   imtp=1.0,  mass=1.0),
      "Post-season": dict(date=date(2026, 4, 14), vo2=1.042 / 1.064, cmj=1.033 / 1.040, spr=1.0 - 0.002, cod=1.001, rsa=0.998, imtp=0.98, mass=1.0)}


def available_on(name, d):
    """Injured if unavailable for the next match after date d (or the last one)."""
    a = avail[(avail["Player Name"] == name) & (avail.date >= pd.Timestamp(d))].sort_values("date")
    return True if a.empty else bool(a.iloc[0].available)


tests = []
for phase, ph in PH.items():
    for name in P.index:
        if not available_on(name, ph["date"]) and phase != "Pre-season":
            continue
        if phase == "Pre-season" and rng.random() < 0.04:       # late return from holiday
            continue
        r = q.loc[name]
        indiv = rng.normal(1, 0.015)                             # individual response to training
        vo2 = r.vo2 * ph["vo2"] * indiv * rng.normal(1, 0.02)   # test-retest ~2-3 %
        cmj = r.cmj * ph["cmj"] * rng.normal(1, 0.035)
        mass = r.mass * ph["mass"] * rng.normal(1, 0.006)
        imtp = r.imtp * ph["imtp"] * rng.normal(1, 0.05)
        t30 = r.t30 * ph["spr"] * rng.normal(1, 0.01)
        t10 = r.t10 * (1 + (ph["spr"] - 1) * 0.6) * rng.normal(1, 0.012)
        ttest = r.cod * ph["cod"] * rng.normal(1, 0.02)          # T-test, ~2 % test-retest noise
        rng.normal(1.0, 0.025)                                   # unused draw: keeps the daily CMJ file unchanged
        best = r.rsa_best * ph["rsa"] * rng.normal(1, 0.01)
        dec = max(r.rsa_dec * (1 + 3 * (1 - ph["vo2"])) * rng.normal(1, 0.10), 1.0)
        times = best * (1 + np.sort(rng.uniform(0, 2 * dec / 100, 6))) ; times[0] = best
        mean6 = times.mean()
        tests.append({
            "date": ph["date"].strftime("%d/%m/%Y"), "phase": phase, "player_id": R.player_id[name],
            "player": name, "position": P.pos[name], "body_mass_kg": round(mass, 1),
            "imtp_peak_force_N": round(imtp), "cmj_cm": round(cmj, 1), "vo2max_ml_kg_min": round(vo2, 1),
            "sprint_10m_s": round(t10, 2), "sprint_30m_s": round(t30, 2),
            "t_test_s": round(ttest, 2),
            **{f"rsa_sprint{k + 1}_s": round(t, 2) for k, t in enumerate(times)},
        })
T = pd.DataFrame(tests)
T.to_csv(f"{data}/fitness_testing_simulated.csv", index=False)

# ---- daily CMJ ---------------------------------------------------------------------------
# match output relative to each player's own season level (>= 45 min, both halves of the export)
pm = gps.groupby(["Activity Name", "Player Name", "date"]).agg(min=("min", "sum"), td=("Total Distance", "sum"),
                                                              hsr=("hsr", "sum")).reset_index()
pm = pm[pm["min"] >= 45].copy()
pm["td_r"] = pm.td / pm["min"]; pm["hsr_r"] = pm.hsr / pm["min"]
for c in ["td_r", "hsr_r"]:
    pm[c + "_z"] = pm.groupby("Player Name")[c].transform(lambda s: (s - s.mean()) / s.std())
pm["perf_z"] = 0.4 * pm.td_r_z + 0.6 * pm.hsr_r_z           # low = poorer than usual

played = gps.groupby(["date", "Player Name"])["min"].sum()    # minutes per player per match date
match_dates = sorted(fx.date)
start, end = pd.Timestamp(2025, 7, 7), pd.Timestamp(2026, 4, 10)
days = pd.date_range(start, end)
break_days = set(pd.date_range("2025-12-17", "2025-12-26"))


def day_type(d):
    """Training-week label relative to matches (MD-n / MD+n) and whether CMJ is tested."""
    if d in match_dates:
        return "MD", False
    if d < match_dates[0]:
        return ("Pre-season", d.weekday() != 6)                 # Sundays off in pre-season
    if d in break_days:
        return "Break", False
    prev = max(m for m in match_dates if m < d)
    nxt = min((m for m in match_dates if m > d), default=None)
    after, before = (d - prev).days, (nxt - d).days if nxt is not None else 99
    if after == 1:
        return "MD+1", True
    if after == 2 and before >= 5:
        return "MD+2", False                                    # day off
    return f"MD-{before}", True


# hidden fatigue episodes: more likely before a match the player then played poorly (perf_z low)
episodes = []
for _, m in pm.iterrows():
    p = 1 / (1 + np.exp(-(-1.9 - 2.4 * m.perf_z)))
    if rng.random() < p:
        length = int(rng.integers(1, 3))            # the last 1-2 days before the match
        first = m.date - pd.Timedelta(days=length)
        episodes.append((m["Player Name"], first, m.date - pd.Timedelta(days=1), rng.uniform(0.07, 0.12),
                         f"before {m['Activity Name']}"))
for name in P.index:                                           # episodes not tied to a match
    for _ in range(rng.poisson(2.0)):
        d0 = start + pd.Timedelta(days=int(rng.integers(0, len(days) - 4)))
        episodes.append((name, d0, d0 + pd.Timedelta(days=int(rng.integers(1, 3))), rng.uniform(0.05, 0.09),
                         "illness, poor sleep or heavy training"))
E = pd.DataFrame(episodes, columns=["player", "start", "end", "drop", "cause"])

rows = []
for name in P.index:
    base = q.cmj[name]
    pre_level, mid_level = 1 / 1.040, 1.0
    unavailable = avail[(avail["Player Name"] == name) & (~avail.available)].date.tolist()
    blocked = set()
    for d_un in unavailable:                                   # injured: from the match before to that match
        prev = max([m for m in match_dates if m < d_un], default=start)
        blocked |= set(pd.date_range(prev + pd.Timedelta(days=1), d_un))
    ep = E[E.player == name]
    for d in days:
        label, tested = day_type(d)
        if not tested or d in blocked or rng.random() < 0.04:  # 4 % missed (treatment, meetings)
            continue
        # seasonal level: rises through pre-season to the mid-season level, slight fade by spring
        t = (d - start).days
        season = pre_level + (mid_level - pre_level) * min(t / 60, 1) - 0.007 * max(0, (d - pd.Timestamp(2026, 1, 1)).days) / 100
        # heavy pre-season training weeks 2-4 depress jump height
        load = -0.03 if 7 <= t <= 28 else 0.0
        # residual match fatigue (Silva 2018), scaled by minutes played in the last match
        prev_m = [m for m in match_dates if m < d]
        mf = 0.0
        if prev_m:
            lm = prev_m[-1]; h = (d - lm).days
            mins = played.get((lm, name), 0.0)
            curve = {1: -0.059, 2: -0.032, 3: -0.020, 4: -0.008}.get(h, 0.0)
            mf = curve * min(mins / 90, 1)
        fat = 0.0
        for _, e in ep.iterrows():
            if e.start <= d <= e.end:
                fat = min(fat, -e["drop"])
        true = base * season * (1 + load + mf + fat)
        j1, j2 = true * rng.normal(1, 0.035, 2)
        rows.append({"date": d.strftime("%d/%m/%Y"), "day_type": label, "player_id": R.player_id[name],
                     "player": name, "position": P.pos[name],
                     "jump1_cm": round(j1, 1), "jump2_cm": round(j2, 1),
                     "cmj_cm": round((j1 + j2) / 2, 1)})
C = pd.DataFrame(rows)
C.to_csv(f"{data}/cmj_daily_simulated.csv", index=False)
E.assign(start=E.start.dt.strftime("%d/%m/%Y"), end=E.end.dt.strftime("%d/%m/%Y")).to_csv(
    f"{here}/cmj_fatigue_KEY.csv", index=False)
print("roster", roster.shape, "tests", T.shape, "cmj", C.shape, "episodes", len(E))
