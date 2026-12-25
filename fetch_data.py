import csv
import json
import pathlib
import statistics

D = pathlib.Path(__file__).parent / "data"
runs = lambda s: int(s.split("/")[0])

with open(D / "newlands_tests.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 7, f"expected 7 Tests, found {len(rows)}"
for r in rows:
    if r["margin"].endswith("runs"):
        sa = runs(r["sa_1"]) + runs(r["sa_2"])
        opp = runs(r["opp_1"]) + runs(r["opp_2"])
        assert abs(sa - opp) == int(r["margin"].split()[0]), r["start_date"]

first = [runs(r[k]) for r in rows for k in ("sa_1", "opp_1")]
summary = {
    "tests": len(rows),
    "draws": sum(r["winner"] == "Draw" for r in rows),
    "sa_wins": sum(r["winner"] == "South Africa" for r in rows),
    "mean_first_innings_both_teams": round(statistics.mean(first), 1),
    "median_first_innings_both_teams": statistics.median(first),
}

with open(D / "squads_2026_27.csv", encoding="utf-8") as f:
    for p in csv.DictReader(f):
        assert 0 <= float(p["play_prob"]) <= 1, p["name"]
        assert p["role"] in {"BAT", "WK", "AR", "BOWL"}, p["name"]

with open(D / "venue_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("Step 1 :", summary)