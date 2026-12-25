# TESTAMENT — Portfolio Optimization & Risk Aversion in Test Cricket

**Polygon Winter Project 2026–27** | **IIT Guwahati**  
Case Study: 3rd Test — South Africa vs. England, Newlands Cricket Ground, Cape Town (3–7 January 2027)

## Report
- **Compiled PDF:** [`TESTAMENT_Report.pdf`](./TESTAMENT_Report.pdf)
- **LaTeX Source:** [`main.tex`](./main.tex)

## Headline Results
- **Optimal Playing XI (6 SA / 5 ENG):** R. Rickelton (WK), J. Root, H. Brook, B. Duckett, A. Markram (BAT), M. Jansen, W. Mulder (AR), K. Rabada, G. Atkinson, A. Nortje, J. Archer (BOWL)
- **Portfolio Metrics (8,000 correlated simulations):** $\mu = 1050.9$ pts, $\sigma = 236.3$ pts, $\mathrm{CVaR}_{0.05} = 614.2$ pts
- **Risk-Aversion Invariance:** Identical optimal XI across $\lambda \in \{0.00, 0.25, 0.50\}$ under $\mu - \lambda\sigma$
- **Sensitivity Core Locks:** 9/9 starters locked across the $3\times 3$ hyperparameter and wicket-weight sweep

## Repository Layout
- `fetch_data.py` — Schema and margin validation for historical Newlands Tests (`data/newlands_tests.csv`)
- `select_xi.py` — Baseline Monte Carlo (40,000 draws), Empirical Bayes shrinkage, and initial XI/bench selection
- `sensitivity.py` — $3\times 3$ sweep across $(K_{\mathrm{BAT}}, K_{\mathrm{WKT}}) \in \{(8,4), (4,2), (20,12)\}$ and $\alpha_W \in \{20, 24, 28\}$
- `optimize.py` — Three-regime Newlands latent pitch mixture, covariance decomposition, mean–variance, and $\mathrm{CVaR}_{0.05}$ optimizer
- `plot_results.py` — Generates 300-DPI figures in `charts/`
- `charts/` — `1_player_projections.png`, `2_sensitivity_counts.png`, `3_portfolio_distribution.png`

## Reproducible Run Sequence
```bash
python fetch_data.py
python select_xi.py
python sensitivity.py
python optimize.py
python plot_results.py
