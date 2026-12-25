import collections
import select_xi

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

print(f"=== SENSITIVITY SUMMARY ({total_runs} scenarios) ===")
all_names = sorted(set(xi_count) | set(bench_count), key=lambda n: (-xi_count[n], -bench_count[n]))
for name in all_names:
    print(f"{name:22s} | XI: {xi_count[name]}/{total_runs} | Bench: {bench_count[name]}/{total_runs}")