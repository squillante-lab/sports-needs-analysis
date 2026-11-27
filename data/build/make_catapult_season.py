"""Simulate one season of Catapult OpenField-style match exports (SIMULATED DATA).

One row per player per period (1st Half, 2nd Half), like an OpenField period export.
Column names imitate a typical OpenField CSV; real exports vary with club settings.

Calibration (see Appendix A, "Where the numbers come from"):
  * positional full-match means and SDs: Bradley et al. 2009, J Sports Sci 27:159-168, Table I
    (total distance, >=14.4, >=19.8, >25.1 km/h)
  * peak match speed by position: Silva et al. 2025, Biol Sport 42:193-200 (10 Hz GNSS)
  * match-to-match CV: Busha et al. (EPL, ProZone): TD <5 %, HSR 14-20 %, sprint 23-32 %
  * substitutes vs full-match starters (per minute) and subs by position: Padron-Cabo et al. 2018,
    J Hum Kinet 65:165-174; substitution timing: Hills et al. 2019 PLoS ONE 14:e0211563
  * home/away, match status, opponent: Lago et al. 2010 Eur J Sport Sci, as tabulated in
    Lago-Penas 2012 J Hum Kinet 35:89-95 (Table 1)
  * second-half decline: Bradley 2009 (HIR about -20 % last vs first 15 min); PlayerLoad per minute
    by 15-min period: Barba et al. 2024 Kinesiology 56:283-290 (male: 12.0 ... 10.0 AU/min)
  * decelerations outnumber accelerations at high intensity: Harper et al. 2019 Sports Med
  * congested fixtures: no change in physical output, higher match injury rate: Dellal et al.
    2015 Br J Sports Med 49:390
  * data-quality faults typical of GNSS exports: unit failure (missing rows), logging stopped
    (truncated period), and implausible speed spikes from signal loss.

Run: python make_catapult_season.py <out_dir>
"""
import sys
from datetime import date, timedelta
import numpy as np
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "."
rng = np.random.default_rng(2026)

# Bradley 2009 Table I: (mean, SD) per full match. hir = >=14.4, vhir = >=19.8, spr = >25.1 km/h
BR = {
    "Central Defender":   dict(td=(9885, 555),  hir=(1834, 256), vhir=(603, 132),  spr=(152, 50)),
    "Full Back":          dict(td=(10710, 589), hir=(2605, 387), vhir=(984, 195),  spr=(287, 98)),
    "Central Midfielder": dict(td=(11450, 608), hir=(2825, 473), vhir=(927, 245),  spr=(204, 89)),
    "Wide Midfielder":    dict(td=(11535, 933), hir=(3138, 565), vhir=(1214, 251), spr=(346, 115)),
    "Forward":            dict(td=(10314, 1175), hir=(2341, 575), vhir=(955, 239), spr=(264, 87)),
}
# Silva et al. 2025: peak match speed (km/h), mean and SD of single-match peaks
VMAX = {"Central Defender": (29.11, 1.64), "Full Back": (31.64, 1.94), "Central Midfielder": (30.26, 2.23),
        "Wide Midfielder": (30.68, 2.61), "Forward": (29.83, 1.88)}
# match-to-match CV within a player (Busha et al.); FB/CM/FW HSR CVs not printed -> 17 % assumed
CV_W = {"Central Defender":   dict(td=0.040, vhir=0.20, spr=0.32),
        "Full Back":          dict(td=0.042, vhir=0.17, spr=0.26),
        "Central Midfielder": dict(td=0.036, vhir=0.17, spr=0.30),
        "Wide Midfielder":    dict(td=0.049, vhir=0.14, spr=0.23),
        "Forward":            dict(td=0.045, vhir=0.17, spr=0.255)}
# accelerations / decelerations >3 m/s2 per full match (decelerations outnumber accelerations)
ACC = {"Central Defender": (24, 38), "Full Back": (33, 50), "Central Midfielder": (29, 46),
       "Wide Midfielder": (36, 58), "Forward": (34, 52)}
FULL_MIN = 99.4           # mean simulated match length (45+45 plus stoppage); Bradley totals = whole match


def between_sd(mean, sd, cv_within):
    """Between-player SD so that between^2 + within^2 = the published total variance."""
    tot = sd / mean
    return mean * np.sqrt(max(tot**2 - cv_within**2, 0.03**2))


# ---- squad: 23 outfield players -----------------------------------------------------
first = ["Leo", "Marco", "Sam", "Diego", "Noah", "Luca", "Kai", "Mateo", "Eli", "Owen", "Rafa", "Theo",
         "Jonah", "Andre", "Milo", "Ivan", "Tomas", "Ezra", "Nico", "Felix", "Hugo", "Omar", "Bruno"]
last = ["Alvarez", "Brennan", "Costa", "Duarte", "Engel", "Ferrari", "Galvin", "Hughes", "Ito", "Jensen",
        "Kovac", "Lindqvist", "Moreau", "Novak", "Okafor", "Pereira", "Quinn", "Rossi", "Silva", "Tanaka",
        "Varga", "Weber", "Yilmaz"]
groups = [("Central Defender", 5), ("Full Back", 4), ("Central Midfielder", 5), ("Wide Midfielder", 4),
          ("Forward", 5)]
players, k = [], 0
for pos, n in groups:
    b, w = BR[pos], CV_W[pos]
    for r in range(n):
        b3_mean = b["hir"][0] - b["vhir"][0]
        players.append(dict(
            name=f"{first[k]} {last[k]}", pos=pos, rank=r,
            td=rng.normal(b["td"][0], between_sd(*b["td"], w["td"])),
            vhir=max(rng.normal(b["vhir"][0], between_sd(*b["vhir"], w["vhir"])), 200),
            spr_share=np.clip(rng.normal(b["spr"][0] / b["vhir"][0], 0.04), 0.12, 0.45),
            b3=max(rng.normal(b3_mean, 0.10 * b3_mean), 600),
            vmax=rng.normal(VMAX[pos][0] + 0.5, 0.5 * VMAX[pos][1]),   # player's typical match peak
            acc=ACC[pos][0] * rng.lognormal(0, 0.15), dec=ACC[pos][1] * rng.lognormal(0, 0.15),
            pl_k=rng.normal(0.1000, 0.009),        # PlayerLoad per metre (gait, unit fit), AU/m
            walk=rng.normal(0.36, 0.02)))         # share of sub-14.4 km/h distance below 7.2 km/h
        k += 1
P = pd.DataFrame(players).set_index("name")
# re-centre each position on the published mean (keeps the between-player spread)
target = {"td": lambda pos: BR[pos]["td"][0], "vhir": lambda pos: BR[pos]["vhir"][0],
          "spr_share": lambda pos: BR[pos]["spr"][0] / BR[pos]["vhir"][0],
          "b3": lambda pos: BR[pos]["hir"][0] - BR[pos]["vhir"][0], "vmax": lambda pos: VMAX[pos][0] + 0.5,
          "acc": lambda pos: ACC[pos][0], "dec": lambda pos: ACC[pos][1]}
P["vmax"] = P["vmax"].clip(upper=33.8)
for col, t in target.items():
    for pos in BR:
        m = P.pos == pos
        P.loc[m, col] = P.loc[m, col] - P.loc[m, col].mean() + t(pos)

# ---- fixtures: 34 league + 4 cup matches, 2025-26 -----------------------------------
fixtures, d = [], date(2025, 8, 9)
league_opps = list(rng.permutation([f"Opponent {i:02d}" for i in range(1, 18)]))
opp_rank = {f"Opponent {i:02d}": int(rank) for i, rank in zip(range(1, 18), rng.permutation(range(1, 18)))}
cup_after = {6: "Cup R3", 12: "Cup R4", 20: "Cup QF", 26: "Cup SF"}
n_cup = 0
for m in range(34):
    opp = league_opps[m % 17]
    ha = "H" if (m % 2 == 0) ^ (m >= 17) else "A"
    fixtures.append(dict(name=f"MD{m + 1:02d} v {opp} ({ha})", date=d, opp=opp, ha=ha, comp="League"))
    if m in cup_after:                                   # midweek cup tie 3-4 days later
        cd = d + timedelta(days=int(rng.choice([3, 4])))
        copp = f"Cup Opponent {chr(65 + n_cup)}"; n_cup += 1
        opp_rank[copp] = int(rng.integers(3, 20))
        cha = "H" if n_cup % 2 else "A"
        fixtures.append(dict(name=f"{cup_after[m]} v {copp} ({cha})", date=cd, opp=copp, ha=cha, comp="Cup"))
        d = cd + timedelta(days=int(rng.choice([3, 4])))
    else:
        d += timedelta(days=7)
    if m == 18:
        d += timedelta(days=14)                          # winter break
fx = pd.DataFrame(fixtures).sort_values("date").reset_index(drop=True)
fx["days_rest"] = pd.to_datetime(fx["date"]).diff().dt.days.fillna(7).astype(int)
fx["opponent_rank"] = fx.opp.map(opp_rank)

gf, ga = [], []
for _, f in fx.iterrows():
    strength = (f.opponent_rank - 9) / 8                 # -1 strong ... +1 weak opponent
    hf = 0.15 if f.ha == "H" else -0.15
    gf.append(rng.poisson(np.exp(np.log(1.35) + 0.30 * strength + hf)))
    ga.append(rng.poisson(np.exp(np.log(1.30) - 0.30 * strength - hf)))
fx["goals_for"], fx["goals_against"] = gf, ga
fx["result"] = np.select([fx.goals_for > fx.goals_against, fx.goals_for < fx.goals_against], ["W", "L"], "D")


def situ(f):
    """Multipliers from Lago 2010 (Lago-Penas 2012 Table 1); match-status effects halved because
    the final result only approximates the time spent winning or losing."""
    home = 1 if f.ha == "H" else -1
    strong = 1 if f.opponent_rank <= 6 else (-1 if f.opponent_rank >= 12 else 0)
    status = {"W": -1, "D": 0, "L": 1}[f.result]
    td = 1 + 0.013 * home + 0.012 * strong - 0.010 * status
    hsr = 1 + 0.028 * home - 0.050 * strong + 0.065 * status
    spr = 1 + 0.060 * home - 0.050 * strong + 0.110 * status
    return td, hsr, spr


def hms(minutes):
    s = int(round(minutes * 60))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


DROP = {"td": 0.06, "hsr": 0.22, "pl": 0.13, "acc": 0.12}   # decline across a full 2nd half


def fat(metric, start, length, second):
    """Average multiplier over a spell [start, start+length] min within a half."""
    if not second:
        return 1.02 if metric in ("hsr", "pl") else 1.01
    a = 0.99 - DROP[metric] * start / 50
    b = 0.99 - DROP[metric] * (start + length) / 50
    return (a + b) / 2


# so that a full match averages out at the published totals
NORM = {m: (fat(m, 0, 49, False) + fat(m, 0, 50, True)) / 2 for m in DROP}

out_until = {n: 0 for n in P.index}
rows, faults = [], []
avail_log = []                                     # who was injured before each match (KEY file)
for i, f in fx.iterrows():
    congested = f.days_rest <= 4
    p_inj = 0.022 * (1.6 if congested else 1.0)          # Dellal 2015: more match injuries
    for n in P.index:
        if out_until[n] <= i and rng.random() < p_inj:
            out_until[n] = i + 1 + int(rng.choice([1, 1, 2, 2, 3, 4, 6, 9]))
    avail = P[[out_until[n] <= i for n in P.index]]
    avail_log += [(f["name"], f.date, n, out_until[n] <= i) for n in P.index]
    rot = 0.5 + (0.9 if congested else 0) + (0.7 if f.comp == "Cup" else 0)
    starters, bench = [], []
    for pos in BR:
        g = avail[avail.pos == pos].copy()
        g["score"] = g["rank"] + rng.normal(0, rot, len(g))
        g = g.sort_values("score")
        starters += list(g.index[:2]); bench += list(g.index[2:])

    h1 = 45 + rng.choice([1, 2, 2, 3, 3, 4, 5]) + rng.uniform(0, 1)
    h2 = 45 + rng.choice([3, 4, 5, 5, 6, 7, 8]) + rng.uniform(0, 1)
    end = h1 + h2
    td_s, hsr_s, spr_s = situ(f)
    tempo_td, tempo_hsr = rng.normal(1, 0.02), rng.normal(1, 0.06)

    # substitutions (5 allowed): count, who, when
    n_subs = int(rng.choice([3, 4, 5], p=[0.15, 0.35, 0.50]))
    w_pos = {"Central Defender": 9, "Full Back": 15, "Central Midfielder": 56, "Wide Midfielder": 77, "Forward": 55}
    w = np.array([w_pos[P.pos[s]] for s in starters], float)
    off = list(rng.choice(starters, size=n_subs, replace=False, p=w / w.sum()))
    windows = sorted(np.clip(rng.normal([60, 70, 78], [8, 8, 6]), 46, 89))
    clock = {}
    for j, s in enumerate(off):
        if rng.random() < 0.10:
            clock[s] = h1                                  # half-time change
        else:
            clock[s] = h1 + windows[min(j // 2, 2)] - 45 + rng.uniform(-0.5, 0.5)
    if rng.random() < 0.04:                                # first-half injury change
        s = starters[int(rng.integers(len(starters)))]
        if s not in clock:
            off.append(s); clock[s] = rng.uniform(12, h1 - 1)

    spell = {s: ("start", 0.0, end) for s in starters}
    near = {"Wide Midfielder": "Forward", "Forward": "Wide Midfielder", "Full Back": "Central Defender",
            "Central Defender": "Full Back", "Central Midfielder": "Wide Midfielder"}
    for s in off:
        cand = [b for b in bench if P.pos[b] == P.pos[s]] or [b for b in bench if P.pos[b] == near[P.pos[s]]]
        if not cand:
            continue
        b = cand[0]; bench.remove(b)
        spell[s] = ("start", 0.0, clock[s])
        spell[b] = ("sub", clock[s], end)

    missing_unit = rng.choice(list(spell)) if rng.random() < 0.25 else None
    for name, (role, t_on, t_off) in spell.items():
        if name == missing_unit:
            faults.append((f["name"], name, "", "unit failure: no rows exported"))
            continue
        pl, cw = P.loc[name], CV_W[P.loc[name].pos]
        z = rng.normal()                                   # shared high-intensity component
        dev_td = rng.normal(0, 0.75 * cw["td"])
        dev_hsr = 0.85 * cw["vhir"] * (0.8 * z + 0.6 * rng.normal())
        dev_spr = rng.normal(0, np.sqrt(max(cw["spr"] ** 2 - cw["vhir"] ** 2, 0.01)))  # on top of HSR
        dev_acc = 0.15 * (0.5 * z + 0.87 * rng.normal())
        sub_td, sub_hsr = (1.045, 1.25) if role == "sub" else (1.0, 1.0)   # Padron-Cabo 2018
        cong = 0.99 if congested else 1.0                                  # Dellal 2015: ~no change
        vmax_match = rng.normal(pl.vmax, 0.9)
        trunc = rng.choice(["1st Half", "2nd Half"]) if rng.random() < 0.008 else None
        for period, p0, p1 in (("1st Half", 0.0, h1), ("2nd Half", h1, end)):
            second = period == "2nd Half"
            a, bnd = max(t_on, p0), min(t_off, p1)
            mins = bnd - a
            if mins < 0.5:
                continue
            start_in_half = a - p0
            logged = mins * rng.uniform(0.25, 0.7) if trunc == period else mins
            r = logged / FULL_MIN
            F = lambda m: fat(m, start_in_half, logged, second) / NORM[m]
            noise_td, noise_hsr = rng.normal(1, 0.03), rng.normal(1, 0.10)   # half-to-half variation
            td = pl.td * r * F("td") * noise_td * (1 + dev_td) * td_s * tempo_td * sub_td * cong
            vhir = max(pl.vhir * r * F("hsr") * noise_hsr * (1 + dev_hsr) * hsr_s * tempo_hsr * sub_hsr * cong, 0)
            spr = 0.0 if vmax_match < 25.2 else min(max(vhir * pl.spr_share * (1 + dev_spr) * spr_s / hsr_s, 0), 0.65 * vhir)
            b3 = max(pl.b3 * r * F("td") * (1 + 0.6 * dev_hsr) * tempo_hsr ** 0.5 * sub_td, 0)
            rest = td - vhir - b3
            b1 = rest * pl.walk * rng.normal(1, 0.03)
            b2 = rest - b1
            v = vmax_match - (0.4 if second else 0) - 1.6 * max(0, 1 - logged / 40) + rng.normal(0, 0.5)
            if spr <= 0:
                v = min(v, 25.0 - rng.uniform(0, 2))
            if rng.random() < 0.006:                       # GNSS signal-loss artefact
                v = rng.uniform(37.5, 44.0)
                faults.append((f["name"], name, period, f"speed spike {v:.1f} km/h"))
            if trunc == period:
                faults.append((f["name"], name, period, f"logging stopped after {logged:.0f} of {mins:.0f} min"))
            acc = rng.poisson(max(pl.acc * r * F("acc") * (1 + dev_acc) * sub_td, 0))
            dec = rng.poisson(max(pl.dec * r * F("acc") * (1 + dev_acc) * sub_td, 0))
            plr = td * pl.pl_k * F("pl") / F("td") * rng.normal(1, 0.03)
            rows.append({
                "Date": f.date.strftime("%d/%m/%Y"),
                "Activity Name": f["name"],
                "Player Name": name,
                "Position Name": pl.pos,
                "Period Name": period,
                "Total Duration": hms(logged),
                "Total Distance": round(td, 1),
                "Meterage Per Minute": round(td / logged, 1),
                "Maximum Velocity": round(v, 2),
                "Velocity Band 1 Total Distance": round(b1, 1),
                "Velocity Band 2 Total Distance": round(b2, 1),
                "Velocity Band 3 Total Distance": round(b3, 1),
                "Velocity Band 4 Total Distance": round(vhir - spr, 1),
                "Velocity Band 5 Total Distance": round(spr, 1),
                "Velocity Band 5 Total Effort Count": int(rng.poisson(spr / 19)) if spr > 0 else 0,
                "Acceleration B3 Total Efforts (Gen 2)": int(acc),
                "Deceleration B3 Total Efforts (Gen 2)": int(dec),
                "Total Player Load": round(plr, 1),
                "Player Load Per Minute": round(plr / logged, 2),
            })

df = pd.DataFrame(rows)
# KEY files (not part of the export): player profiles and availability, used by Appendix B
P.to_csv(f"{out}/build/squad_profiles_KEY.csv")
pd.DataFrame(avail_log, columns=["Activity Name", "date", "Player Name", "available"]).to_csv(
    f"{out}/build/availability_KEY.csv", index=False)
df.to_csv(f"{out}/catapult_season_simulated.csv", index=False)
fo = fx.rename(columns={"name": "Activity Name", "opp": "opponent", "ha": "venue", "comp": "competition"})
fo["date"] = fo["date"].map(lambda x: x.strftime("%d/%m/%Y"))
fo[["date", "Activity Name", "competition", "opponent", "venue", "opponent_rank", "days_rest",
    "goals_for", "goals_against", "result"]].to_csv(f"{out}/catapult_season_fixtures_simulated.csv", index=False)
pd.DataFrame(faults, columns=["Activity Name", "Player Name", "Period", "fault"]).to_csv(
    f"{out}/build/catapult_season_faults_KEY.csv", index=False)
print(df.shape, "faults:", len(faults))
