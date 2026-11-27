"""Simulate a daily readiness (wellness) questionnaire (SIMULATED DATA) for the same squad,
season and mornings as cmj_daily_simulated.csv (Appendix B3).

Questionnaire: the five items of McLean et al. (2010), adapted from Hooper et al. (1995):
fatigue, sleep quality, general muscle soreness, stress, mood. Each item 1 to 5, HIGHER = BETTER
(5 = very fresh / very good sleep / no soreness / very relaxed / very positive); the club app
accepts whole points only. Total wellness = sum of the five items (5 to 25).

Inputs (repository layout): ../cmj_daily_simulated.csv, ../catapult_season_simulated.csv,
../catapult_season_fixtures_simulated.csv, cmj_fatigue_KEY.csv
Outputs: ../readiness_daily_simulated.csv
         readiness_faults_KEY.csv     planted data faults (instructor key)
         readiness_episodes_KEY.csv   hidden episodes: CMJ-linked fatigue felt, life stress

Calibration (Appendix B3, "Where the numbers come from"):
  * the day after a match, total wellness about 1.5 within-player SD below normal
    (McLean et al. 2010: d = -1.64 at 1 day post-match; Rabbani et al. 2019, Hooper index ES 2.43 at MD+1),
    soreness and fatigue the items most affected; back to normal within about 4 days
    (McLean 2010; Rabbani 2019: moderate at MD+3, small at MD+4)
  * effect scaled by minutes played in the match; mood lower after a defeat
  * heavy pre-season weeks 2 to 4: more soreness and fatigue (Fessi et al. 2016)
  * a CMJ fatigue episode is "felt" by the player only about half of the time: subjective and
    objective measures agree only moderately (Saw et al. 2016; Duignan et al. 2020: trivial to moderate
    associations with load)
  * life-stress episodes (stress, sleep, mood) that have nothing to do with training
  * compliance falls across the season (about 95 % in pre-season to about 85 % in spring)
"""
import os
import numpy as np
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
data = os.path.dirname(here)
rng = np.random.default_rng(2030)

cmj = pd.read_csv(f"{data}/cmj_daily_simulated.csv")
cmj["d"] = pd.to_datetime(cmj["date"], dayfirst=True)
fx = pd.read_csv(f"{data}/catapult_season_fixtures_simulated.csv")
fx["d"] = pd.to_datetime(fx["date"], dayfirst=True)
gps = pd.read_csv(f"{data}/catapult_season_simulated.csv")
gps["d"] = pd.to_datetime(gps["Date"], dayfirst=True)
gps["min"] = pd.to_timedelta(gps["Total Duration"]).dt.total_seconds() / 60
played = gps.groupby(["d", "Player Name"])["min"].sum()
E = pd.read_csv(f"{here}/cmj_fatigue_KEY.csv")
E["start"] = pd.to_datetime(E.start, dayfirst=True); E["end"] = pd.to_datetime(E.end, dayfirst=True)

ITEMS = ["fatigue", "sleep_quality", "soreness", "stress", "mood"]
match_dates = sorted(fx.d)
result = dict(zip(fx.d, fx.result))
start = pd.Timestamp(2025, 7, 7)
players = cmj.drop_duplicates("player")[["player_id", "player", "position"]]

# ---- player traits: response style (some players answer high, some low) ---------------------
style = {p: rng.normal(0, 0.30) for p in players.player}
item_lvl = {(p, it): rng.normal({"fatigue": 3.5, "sleep_quality": 3.7, "soreness": 3.4, "stress": 3.9,
                                  "mood": 3.9}[it], 0.20) for p in players.player for it in ITEMS}
compliance_style = {p: rng.normal(0, 0.03) for p in players.player}
compliance_style["Omar Weber"] = -0.18                     # the player who often forgets

# ---- episodes ---------------------------------------------------------------------------------
felt = []                                                 # CMJ fatigue episodes the player also feels
for _, e in E.iterrows():
    if rng.random() < 0.6:
        felt.append((e.player, e.start, e.end, "CMJ episode felt: " + e.cause))
life = []                                                 # life stress, unrelated to training
for p in players.player:
    for _ in range(rng.poisson(0.9)):
        d0 = start + pd.Timedelta(days=int(rng.integers(10, 270)))
        life.append((p, d0, d0 + pd.Timedelta(days=int(rng.integers(3, 10))), "life stress (not training)"))
EP = pd.DataFrame(felt + life, columns=["player", "start", "end", "cause"])

rows = []
for _, r in cmj.iterrows():
    p, d = r.player, r.d
    t = (d - start).days
    prev = [m for m in match_dates if m < d]
    eff = dict.fromkeys(ITEMS, 0.0)
    if prev:
        lm = prev[-1]; h = (d - lm).days
        w = min(played.get((lm, p), 0.0) / 90, 1)
        for it, curve in {"soreness": {1: -1.7, 2: -1.0, 3: -0.5, 4: -0.2},
                          "fatigue": {1: -1.5, 2: -0.8, 3: -0.4, 4: -0.15},
                          "sleep_quality": {1: -0.7, 2: -0.2}}.items():
            eff[it] += curve.get(h, 0.0) * w
        res = result[lm]
        if h <= 2:
            eff["mood"] += {"L": -0.45, "D": -0.1, "W": 0.2}[res] * (1 if h == 1 else 0.5)
            eff["stress"] += {"L": -0.25, "D": 0.0, "W": 0.1}[res] * (1 if h == 1 else 0.5)
        if len([m for m in prev if (d - m).days <= 7]) >= 2:   # two matches in a week
            eff["fatigue"] -= 0.3; eff["soreness"] -= 0.2
    nxt = [m for m in match_dates if m > d]
    if nxt and (nxt[0] - d).days == 1:                        # MD-1: light session, feels fresher
        eff["fatigue"] += 0.2
    if t < 7:                                                 # first week back: DOMS
        eff["soreness"] -= 0.5
    elif t <= 28:                                             # heavy pre-season loading
        eff["soreness"] -= 0.8; eff["fatigue"] -= 0.6; eff["sleep_quality"] -= 0.15
    for _, e in EP[(EP.player == p) & (EP.start <= d) & (EP.end >= d)].iterrows():
        if e.cause.startswith("CMJ"):
            eff["fatigue"] -= 1.9; eff["soreness"] -= 1.4; eff["sleep_quality"] -= 0.5
        else:
            eff["stress"] -= 1.3; eff["sleep_quality"] -= 0.9; eff["mood"] -= 0.7; eff["fatigue"] -= 0.3
    shared = rng.normal(0, 0.35)                              # "how I feel today", common to all items
    vals = {}
    for it in ITEMS:
        x = item_lvl[(p, it)] + style[p] + eff[it] + shared + rng.normal(0, 0.55)
        vals[it] = int(np.clip(np.round(x), 1, 5))
    # compliance: about 95 % in July, about 85 % by April
    p_answer = 0.955 - 0.11 * t / 276 + compliance_style[p]
    if rng.random() > p_answer:
        continue
    mins = int(np.clip(rng.normal(8 * 60 + 45, 22), 7 * 60 + 30, 10 * 60 + 25))
    rows.append({"date": r.date, "day_type": r.day_type, "player_id": r.player_id, "player": p,
                 "position": r.position, "submitted": f"{mins // 60:02d}:{mins % 60:02d}", **vals})
Q = pd.DataFrame(rows)

# ---- planted data faults ------------------------------------------------------------------------
faults = []
d_all = pd.to_datetime(Q.date, dayfirst=True)
# 1. straight-lining: a veteran answers 4-4-4-4-4 on most days from December
m = (Q.player == "Hugo Varga") & (d_all >= "2025-12-01")
sl = m & (rng.random(len(Q)) < 0.85)
Q.loc[sl, ITEMS] = 4
faults.append(("Hugo Varga", "from 01/12/2025", "straight-lining", f"{int(sl.sum())} rows answered 4-4-4-4-4"))
# 2. reversed scale for 9 entries after an app update (1 read as best)
idx = Q.index[(Q.player == "Eli Ito") & (d_all >= "2025-10-06")][:9]
Q.loc[idx, ITEMS] = 6 - Q.loc[idx, ITEMS]
faults.append(("Eli Ito", f"{Q.date[idx[0]]} to {Q.date[idx[-1]]}", "reversed scale", "9 rows, item = 6 - true value"))
# 3. late submissions (after the 10:30 session start)
late = Q.sample(frac=0.03, random_state=7).index
for i in late:
    mm = int(rng.integers(10 * 60 + 40, 13 * 60))
    Q.loc[i, "submitted"] = f"{mm // 60:02d}:{mm % 60:02d}"
faults.append(("several", "season", "late submission", f"{len(late)} rows submitted after 10:30"))
# 4. duplicates: player re-submits the same morning
dup = Q.sample(n=24, random_state=11).copy()
for i in dup.index:
    h, mi = map(int, dup.loc[i, "submitted"].split(":"))
    mm = h * 60 + mi + int(rng.integers(3, 40))
    dup.loc[i, "submitted"] = f"{mm // 60:02d}:{mm % 60:02d}"
    it = ITEMS[int(rng.integers(0, 5))]
    dup.loc[i, it] = int(np.clip(dup.loc[i, it] + rng.choice([-1, 1]), 1, 5))
faults.append(("several", "season", "duplicate submission", "24 second submissions on the same morning (keep the first)"))
# 5. paper forms typed in by hand during an app outage: out-of-range typos
paper = Q.index[d_all.isin(pd.to_datetime(["2026-01-20", "2026-01-21"]))]
bad = rng.choice(paper, 4, replace=False)
for i, (it, v) in zip(bad, [("soreness", 44), ("sleep_quality", 0), ("mood", 35), ("fatigue", 0)]):
    Q.loc[i, it] = v
    faults.append((Q.player[i], Q.date[i], "out-of-range value", f"{it} = {v}"))
# 6. partial submissions: one item left blank
Q[ITEMS] = Q[ITEMS].astype("Int64")
part = Q.sample(frac=0.01, random_state=3).index
for i in part:
    Q.loc[i, ITEMS[int(rng.integers(0, 5))]] = pd.NA
faults.append(("several", "season", "missing item", f"{len(part)} rows with one item blank"))

Q = pd.concat([Q, dup.astype(Q.dtypes.to_dict())])
Q["_d"] = pd.to_datetime(Q.date, dayfirst=True)
Q = Q.sort_values(["_d", "player_id", "submitted"]).drop(columns="_d").reset_index(drop=True)
Q.to_csv(f"{data}/readiness_daily_simulated.csv", index=False)
pd.DataFrame(faults, columns=["player", "when", "fault", "detail"]).to_csv(f"{here}/readiness_faults_KEY.csv", index=False)
EP.assign(start=EP.start.dt.strftime("%d/%m/%Y"), end=EP.end.dt.strftime("%d/%m/%Y")).to_csv(
    f"{here}/readiness_episodes_KEY.csv", index=False)
print("rows", Q.shape, "episodes", len(EP), "of which life stress", len(life))
