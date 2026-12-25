import csv
import itertools
import math
import pathlib
import random

D = pathlib.Path(__file__).parent / "data"
K_BAT, K_WKT, SIMS = 8, 4, 40000
RUN, WKT, CATCH = 1, 20, 8
LIMITS = {"WK": (1, 2), "BAT": (4, 5), "AR": (1, 3), "BOWL": (3, 5)}
random.seed(2027)


def poisson(lam: float) -> int:
    if lam <= 0:
        return 0
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= random.random()
        if p <= L:
            return k
        k += 1


def load_and_simulate():
    players = []
    with open(D / "squads_2026_27.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            inns = r["recent_runs"].split() if r["recent_runs"].strip() else []
            wk = [int(x) for x in r["recent_wkts"].split()] if r["recent_wkts"].strip() else []
            total = sum(int(x.rstrip("*")) for x in inns)
            outs = sum(not x.endswith("*") for x in inns)

            avg = (K_BAT * float(r["bat_prior"]) + total) / (K_BAT + outs)
            wpt = (K_WKT * float(r["wkt_prior"]) + sum(wk)) / (K_WKT + len(wk))
            play_prob = float(r["play_prob"])
            catch_prior = float(r["catch_prior"])

            sims = []
            for _ in range(SIMS):
                if random.random() > play_prob:
                    sims.append(0.0)
                    continue
                pts = 0.0
                if avg > 0:
                    pts += RUN * random.expovariate(1 / avg)
                    if random.random() < 0.8:
                        pts += RUN * random.expovariate(1 / avg)
                if wpt > 0:
                    pts += WKT * poisson(wpt * random.gammavariate(3, 1 / 3))
                pts += CATCH * poisson(catch_prior)
                sims.append(pts)

            s = sorted(sims)
            players.append(dict(
                r,
                avg=avg,
                wpt=wpt,
                mean=sum(s) / SIMS,
                p10=s[SIMS // 10],
                p90=s[9 * SIMS // 10],
                p100=sum(x >= 100 for x in s) / SIMS,
            ))

    players.sort(key=lambda p: -p["mean"])
    return players


def best_xi(pool):
    best = (-1.0, None)
    groups = {g: [p for p in pool if p["role"] == g][:8] for g in LIMITS}
    for n in itertools.product(*[range(a, b + 1) for a, b in LIMITS.values()]):
        if sum(n) != 11:
            continue
        for combo in itertools.product(
            *[itertools.combinations(groups[g], k) for g, k in zip(LIMITS, n)]
        ):
            xi = [p for c in combo for p in c]
            sa = sum(p["team"] == "SA" for p in xi)
            if not 4 <= sa <= 7:
                continue
            v = sum(p["mean"] for p in xi)
            if v > best[0]:
                best = (v, xi)
    assert best[1] is not None, "No valid XI satisfied role/team constraints"
    return best[1]


def pick_bench(players, xi):
    xi_names = {p["name"] for p in xi}
    rest = [p for p in players if p["name"] not in xi_names]
    bench = rest[:5]
    if not any(p["role"] == "WK" for p in bench):
        reserve_wk = next((p for p in rest if p["role"] == "WK"), None)
        if reserve_wk is not None:
            bench = bench[:4] + [reserve_wk]
    return bench


def main():
    players = load_and_simulate()
    xi = sorted(best_xi(players), key=lambda p: -p["mean"])
    bench = pick_bench(players, xi)
    xi_names = {p["name"] for p in xi}
    bench_names = {p["name"] for p in bench}

    with open(D / "projections.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow("pick name team role play_prob bat_est wkts_est mean p10 p90 p_100plus".split())
        for p in players:
            tag = "XI" if p["name"] in xi_names else "BENCH" if p["name"] in bench_names else ""
            row = [
                tag, p["name"], p["team"], p["role"], p["play_prob"],
                f'{p["avg"]:.1f}', f'{p["wpt"]:.1f}', f'{p["mean"]:.0f}',
                f'{p["p10"]:.0f}', f'{p["p90"]:.0f}', f'{p["p100"]:.2f}',
            ]
            w.writerow(row)
            print(",".join(row))


if __name__ == "__main__":
    main()