"""Simulated runner test battery for Appendix D (seed 2028).

Reads track_5000m_simulated.csv (Chapter 5, same 60 runners) and writes:
  runner_battery_simulated.csv    one row per runner: body mass and composition (DXA),
                                  three track time trials (1,200, 2,400, 3,600 m) for critical speed,
                                  critical power from a running power meter
  runner_hrv_daily_simulated.csv  56 mornings of lnRMSSD per runner (8 weeks)
  soccer_body_comp_simulated.csv  pre-season DXA for the 23 soccer players of Appendices A and B
Calibration (see Appendix D, "Where the numbers come from"):
  % fat 11 +/- 2 (DXA; D1 track athletes 10.3-12.6 %, Dengel et al. 2020); body mass 63 +/- 5 kg (assumption)
  field D' 120 +/- 45 m (field test D' 106 +/- 57 m, Galbraith et al. 2014); CS from each runner's 5,000 m
  time-trial noise 0.8 % (CS CV 0.4 %, D' CV 13 %, Galbraith et al. 2014)
  cost of running 1.00 +/- 0.04 J/kg/m, power-meter noise 3 % (CP about 5 % day to day, Dearing & Paton 2023)
  lnRMSSD baseline 4.43 +/- 0.45 (endurance athletes 4.43 +/- 0.50, Krejci et al. 2018); day-to-day SD 0.30
  weeks 5-6 heavy block: -0.10 for everyone, -0.35 and more scatter for 8 runners who struggle; 10 % missed mornings
Mock data, for educational purposes only.
"""
import sys, os
import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rng = np.random.default_rng(2028)
track = pd.read_csv(os.path.join(d, "track_5000m_simulated.csv"))
n = len(track)

# body mass and composition (DXA, overnight fasted)
mass = rng.normal(63, 5, n).clip(52, 76)
fat_pct = rng.normal(11.0, 2.0, n).clip(6.5, 16.5)
fat_kg = mass * fat_pct / 100
bmc = rng.normal(2.9, 0.25, n)                     # bone mineral content, kg
lean_kg = mass - fat_kg - bmc

# critical speed and D' (the "true" values), anchored on each runner's 5,000 m
d_prime = rng.normal(120, 45, n).clip(40, 250)                         # m, field protocol
race_noise = 1 + rng.normal(0, 0.012, n)                               # 5,000 m day is not the CS test day
cs = (5000 - d_prime) / track["time_5k"].to_numpy() * race_noise       # m/s

# three track time trials, 30 min apart (Galbraith et al. 2014): t = (d - D') / CS, with 0.8 % noise
trials = {}
for dist in (3600, 2400, 1200):
    t = (dist - d_prime) / cs * (1 + rng.normal(0, 0.008, n))
    trials[f"tt_{dist}m_s"] = t.round(1)

# running power meter: power = cost of running (J/kg/m) x speed; the device adds its own error
cost = rng.normal(1.00, 0.04, n)
cp_wkg = cs * cost * (1 + rng.normal(0, 0.03, n))
w_prime_jkg = d_prime * cost * (1 + rng.normal(0, 0.10, n))

battery = pd.DataFrame({
    "runner": track["runner"],
    "body_mass_kg": mass.round(1), "fat_pct": fat_pct.round(1), "lean_mass_kg": lean_kg.round(1),
    **trials,
    "cp_w_kg": cp_wkg.round(2), "w_prime_j_kg": w_prime_jkg.round(0),
})
battery.to_csv(os.path.join(d, "runner_battery_simulated.csv"), index=False)

# daily HRV: 56 mornings, lnRMSSD on waking (supine, 1-min stabilization, 5-min recording)
dates = pd.date_range("2026-01-05", periods=56, freq="D")
struggle = set(rng.choice(track["runner"], 8, replace=False))
rows = []
for i, r in enumerate(track["runner"]):
    base = rng.normal(4.43, 0.45)
    for k, day in enumerate(dates):
        week = k // 7 + 1
        shift, sd = 0.0, 0.30
        if week in (5, 6):
            shift = -0.35 if r in struggle else -0.10
            sd = 0.40 if r in struggle else 0.30
        if week == 7 and r in struggle:
            shift = -0.15
        if rng.random() < 0.10:                       # missed morning
            continue
        rows.append({"date": day.strftime("%d/%m/%Y"), "week": week, "runner": r,
                     "ln_rmssd": round(base + shift + rng.normal(0, sd), 2)})
hrv = pd.DataFrame(rows)
hrv.to_csv(os.path.join(d, "runner_hrv_daily_simulated.csv"), index=False)
pd.Series(sorted(struggle), name="runner").to_csv(os.path.join(d, "build", "runner_hrv_struggle_KEY.csv"), index=False)
# soccer squad (Appendices A and B): pre-season DXA, % fat 10.7 +/- 1.8 (EPL, Sutton et al. 2009)
tests = pd.read_csv(os.path.join(d, "fitness_testing_simulated.csv"))
pre = tests[tests["phase"] == "Pre-season"][["player_id", "player", "position", "body_mass_kg"]].copy()
srng = np.random.default_rng(2029)
pre["fat_pct"] = srng.normal(10.7, 1.8, len(pre)).clip(7.0, 15.0).round(1)
pre["lean_mass_kg"] = (pre["body_mass_kg"] * (1 - pre["fat_pct"] / 100) - srng.normal(3.6, 0.3, len(pre))).round(1)
pre.to_csv(os.path.join(d, "soccer_body_comp_simulated.csv"), index=False)

print(battery.describe().round(2).T[["mean", "std", "min", "max"]])
print(hrv.groupby("week")["ln_rmssd"].mean().round(2).to_dict(), "struggling:", sorted(struggle))
