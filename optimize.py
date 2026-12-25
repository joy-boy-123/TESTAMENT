import csv
import itertools
import math
import pathlib
import random
import statistics

D = pathlib.Path(__file__).parent / "data"
K_BAT, K_WKT, SIMS = 8, 4, 8000
RUN, WKT, CATCH = 1, 20, 8
LIMITS = {"WK": (1, 2), "BAT": (4, 5), "AR": (1, 3), "BOWL": (3, 5)}

REGIMES = [
    (0.30, 0.70, 1.25),  # Green seam-friendly shootout
    (0.50, 1.00, 1.00),  # Standard Cape Town Test
    (0.20, 1.35, 0.75),  # Flat high-scoring pitch
]


def poisson(lam: float) -> int:
    if lam <= 0:
        return 0
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= random.random()
        if p <= L:
            return k
        k += 1


def draw_regime():
    u = random.random()
    cum = 0.0
    for prob, bm, wm in REGIMES:
        cum += prob
        if u <= cum:
            return bm, wm
    return REGIMES[-1][1], REGIMES[-1][2]


def main():
    random.seed(2027)
    players = []
    with open(D / "squads_2026_27.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            inns = r["recent_runs"].split() if r["recent_runs"].strip() else []
            wk = [int(x) for x in r["recent_wkts"].split()] if r["recent_wkts"].strip() else []
            total = sum(int(x.rstrip("*")) for x in inns)
            outs = sum(not x.endswith("*") for x in inns)
            players.append({
                "name": r["name"],
                "team": r["team"],
                "role": r["role"],
                "play_prob": float(r["play_prob"]),
                "avg": (K_BAT * float(r["bat_prior"]) + total) / (K_BAT + outs),
                "wpt": (K_WKT * float(r["wkt_prior"]) + sum(wk)) / (K_WKT + len(wk)),
                "catch": float(r["catch_prior"]),
                "scores": [0.0] * SIMS,
            })

    for s in range(SIMS):
        bm, wm = draw_regime()
        for p in players:
            if random.random() > p["play_prob"]:
                continue
            pts = 0.0
            if p["avg"] > 0:
                eff_avg = p["avg"] * bm
                pts += RUN * random.expovariate(1 / eff_avg)
                if random.random() < 0.8:
                    pts += RUN * random.expovariate(1 / eff_avg)
            if p["wpt"] > 0:
                pts += WKT * poisson(p["wpt"] * wm * random.gammavariate(3, 1 / 3))
            pts += CATCH * poisson(p["catch"])
            p["scores"][s] = pts

    for p in players:
        p["mean"] = statistics.fmean(p["scores"])
    players.sort(key=lambda p: -p["mean"])

    groups = {g: [p for p in players if p["role"] == g][:7] for g in LIMITS}
    candidates = []
    for n in itertools.product(*[range(a, b + 1) for a, b in LIMITS.values()]):
        if sum(n) != 11:
            continue
        for combo in itertools.product(
            *[itertools.combinations(groups[g], k) for g, k in zip(LIMITS, n)]
        ):
            xi = [p for c in combo for p in c]
            if not 4 <= sum(p["team"] == "SA" for p in xi) <= 7:
                continue
            mu = sum(p["mean"] for p in xi)
            candidates.append((mu, xi))

    candidates.sort(key=lambda x: -x[0])
    top_candidates = candidates[:150]

    evaluated = []
    tail_k = max(1, int(0.05 * SIMS))
    for _, xi in top_candidates:
        totals = list(map(sum, zip(*(p["scores"] for p in xi))))
        mu = statistics.fmean(totals)
        sd = statistics.stdev(totals, mu)
        totals.sort()
        cvar5 = statistics.fmean(totals[:tail_k])
        evaluated.append((mu, sd, cvar5, xi))

    for lam in (0.0, 0.25, 0.50):
        best_mu, best_sd, best_cvar, best_xi = max(evaluated, key=lambda x: x[0] - lam * x[1])
        names = ", ".join(p["name"] for p in sorted(best_xi, key=lambda p: -p["mean"]))
        print(f"\n=== RISK AVERSION lambda={lam} ===")
        print(f"Expected: {best_mu:.1f} | SD: {best_sd:.1f} | 5% CVaR: {best_cvar:.1f}")
        print(f"XI: {names}")


if __name__ == "__main__":
    main()