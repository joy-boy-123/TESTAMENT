import collections
import csv
import pathlib
import random
import statistics
import matplotlib.pyplot as plt
import select_xi
import optimize

ROOT = pathlib.Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "charts"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_projections():
    rows = []
    with open(DATA / "projections.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["pick"] in {"XI", "BENCH"}:
                rows.append({
                    "name": f'{r["name"]} ({r["team"]}, {r["role"]})',
                    "pick": r["pick"],
                    "mean": float(r["mean"]),
                    "p10": float(r["p10"]),
                    "p90": float(r["p90"]),
                })

    # Plot lowest to highest so top pick appears at the top
    rows.sort(key=lambda r: (r["pick"] == "XI", r["mean"]))

    names = [r["name"] for r in rows]
    means = [r["mean"] for r in rows]
    lows = [r["mean"] - r["p10"] for r in rows]
    highs = [r["p90"] - r["mean"] for r in rows]
    colors = ["#1f77b4" if r["pick"] == "XI" else "#ff7f0e" for r in rows]

    fig, ax = plt.subplots(figsize=(9, 6.5))
    y = range(len(rows))
    for i in y:
        ax.errorbar(
            means[i], i, xerr=[[lows[i]], [highs[i]]],
            fmt="o", color=colors[i], ecolor=colors[i],
            elinewidth=2, capsize=4, markersize=6,
        )

    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.set_xlabel("Projected Fantasy Points (p10 – Mean – p90)")
    ax.set_title("TESTAMENT: Player Projection Intervals (XI vs. Bench)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], color="#1f77b4", marker="o", lw=2, label="Playing XI"),
        Line2D([0], [0], color="#ff7f0e", marker="o", lw=2, label="Bench"),
    ]
    ax.legend(handles=legend_items, loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT / "1_player_projections.png", dpi=300)
    plt.close(fig)


def plot_sensitivity():
    xi_count = collections.Counter()
    bench_count = collections.Counter()
    total_runs = 0
    select_xi.SIMS = 8000

    for kb, kw in [(8, 4), (4, 2), (20, 12)]:
        for wkt in (20, 24, 28):
            select_xi.K_BAT = kb
            select_xi.K_WKT = kw
            select_xi.WKT = wkt
            select_xi.random.seed(2027)

            players = select_xi.load_and_simulate()
            xi = select_xi.best_xi(players)
            bench = select_xi.pick_bench(players, xi)

            xi_count.update(p["name"] for p in xi)
            bench_count.update(p["name"] for p in bench)
            total_runs += 1

    names = sorted(
        set(xi_count) | set(bench_count),
        key=lambda n: (xi_count[n], bench_count[n]),
    )
    xi_vals = [xi_count[n] for n in names]
    bench_vals = [bench_count[n] for n in names]

    fig, ax = plt.subplots(figsize=(9, 6.5))
    y = range(len(names))
    ax.barh(y, xi_vals, color="#1f77b4", label="Selected in XI")
    ax.barh(y, bench_vals, left=xi_vals, color="#ff7f0e", label="Selected on Bench")

    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.set_xlim(0, total_runs + 0.5)
    ax.set_xticks(range(0, total_runs + 1))
    ax.set_xlabel(f"Scenarios Selected (out of {total_runs})")
    ax.set_title("TESTAMENT: 3×3 Hyperparameter & Wicket-Weight Sensitivity")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(OUT / "2_sensitivity_counts.png", dpi=300)
    plt.close(fig)


def plot_portfolio_distribution():
    random.seed(2027)
    sims = 8000
    target_xi = {
        "Joe Root", "Marco Jansen", "Kagiso Rabada", "Gus Atkinson",
        "Anrich Nortje", "Harry Brook", "Ben Duckett", "Ryan Rickelton",
        "Wiaan Mulder", "Jofra Archer", "Aiden Markram",
    }

    players = []
    with open(DATA / "squads_2026_27.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["name"] not in target_xi:
                continue
            inns = r["recent_runs"].split() if r["recent_runs"].strip() else []
            wk = [int(x) for x in r["recent_wkts"].split()] if r["recent_wkts"].strip() else []
            total = sum(int(x.rstrip("*")) for x in inns)
            outs = sum(not x.endswith("*") for x in inns)
            players.append({
                "play_prob": float(r["play_prob"]),
                "avg": (optimize.K_BAT * float(r["bat_prior"]) + total) / (optimize.K_BAT + outs),
                "wpt": (optimize.K_WKT * float(r["wkt_prior"]) + sum(wk)) / (optimize.K_WKT + len(wk)),
                "catch": float(r["catch_prior"]),
            })

    totals = []
    for _ in range(sims):
        bm, wm = optimize.draw_regime()
        match_pts = 0.0
        for p in players:
            if random.random() > p["play_prob"]:
                continue
            if p["avg"] > 0:
                eff_avg = p["avg"] * bm
                match_pts += optimize.RUN * random.expovariate(1 / eff_avg)
                if random.random() < 0.8:
                    match_pts += optimize.RUN * random.expovariate(1 / eff_avg)
            if p["wpt"] > 0:
                match_pts += optimize.WKT * optimize.poisson(p["wpt"] * wm * random.gammavariate(3, 1 / 3))
            match_pts += optimize.CATCH * optimize.poisson(p["catch"])
        totals.append(match_pts)

    mu = statistics.fmean(totals)
    sd = statistics.stdev(totals, mu)
    totals_sorted = sorted(totals)
    cvar5 = statistics.fmean(totals_sorted[:max(1, int(0.05 * sims))])

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(totals, bins=45, color="#4c78a8", alpha=0.8, edgecolor="white", linewidth=0.5)
    ax.axvline(mu, color="#2ca02c", linestyle="-", linewidth=2.2, label=f"Mean (μ) = {mu:.1f}")
    ax.axvline(cvar5, color="#d62728", linestyle="--", linewidth=2.2, label=f"5% CVaR = {cvar5:.1f}")

    ax.set_xlabel("Simulated Optimal XI Total Points")
    ax.set_ylabel("Frequency (out of 8,000 matches)")
    ax.set_title(f"Optimal XI Score Distribution — Newlands Pitch Regimes (σ = {sd:.1f})")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(OUT / "3_portfolio_distribution.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot_projections()
    plot_sensitivity()
    plot_portfolio_distribution()
    print("Saved all 3 charts to:", OUT)