# Risk dashboard validation with market data

The run used adjusted closing prices from Yahoo Finance for SPY, QQQ, GLD, BND and BTC-USD. The sample has 978 returns between 979 common closes, from January 3, 2023 through November 25, 2026. BTC returns span the same intervals as the ETFs, including weekends when they fall between common closes. We excluded 447 dates without prices for all assets and used no forward filling. The 252-period annualization is an approximation for the ETF session calendar. Provider timestamps and security closes can differ within the same date.

Run the preparation from the repository root with the app requirements installed.

```sh
python market_validation.py --start 2023-01-01 --end 2026-11-27 --output data
python -W error -m unittest test_risk_metrics test_walk_forward test_market_dashboard -v
streamlit run streamlit_app.py
```

Set `RISK_DATA_DIR` to an alternate directory containing the generated files. To reproduce from market prices you are authorized to use, add `--prices-csv path/to/file.csv` with a date index and the five ticker columns. The script records dates, the input route and the number of common observations, compares drawdown and CVaR against independent calculations, verifies the optimizer reaches every sampled target and checks that the weights sum to one.

Local evidence includes 41 passing regression and research tests. Streamlit AppTest rendered all four tabs with all three forecast models, including GARCH, the optimization charts and Monte Carlo. It also exercised the 99% terminal risk control and the zero-weight warning. Separate calls checked seven finite forecasts from each model on a recent 300-observation slice. These checks establish execution and data handling. They did not measure prediction accuracy.

## English project explanation

The default equal-weight portfolio had a maximum drawdown of 16.43% in magnitude. Its signed 95% daily VaR was about −1.44% and its CVaR was about −2.01%. VaR marks the observed lower-tail threshold. CVaR averages the worst 5% of the empirical distribution, including a partial observation at the boundary when needed. The portfolio assumes rebalancing at each common close before trading costs.

ARIMA predictions now use the forecast date index without accidental pandas realignment. The efficient frontier stops at the maximum feasible long-only return. Monte Carlo uses correlated log-return shocks from the first simulated day. The portfolio grows from observed spot prices, so the initial movement appears in the scenarios and terminal VaR and CVaR use the corrected empirical estimator. Optimization and simulation use historical sample estimates. The forecasts, scenarios and walk-forward rules cover research and app behavior. Their future accuracy requires separate out-of-sample evaluation.

## Explicación del proyecto en español

La cartera de pesos iguales tuvo un drawdown máximo de 16,43% en magnitud. Su VaR diario al 95% fue aproximadamente −1,44% y su CVaR, −2,01%, ambos expresados como retornos con signo. El VaR marca el umbral inferior observado. El CVaR promedia el peor 5% de la distribución empírica e incluye una fracción de la observación límite cuando hace falta. Se supone rebalanceo en cada cierre común antes de costos.

ARIMA conserva los valores al asignarles fechas. La frontera eficiente termina en el retorno máximo alcanzable con pesos no negativos. Monte Carlo genera choques correlacionados en los retornos logarítmicos desde el primer día y normaliza con los precios observados, de modo que el primer movimiento cuenta. VaR y CVaR terminales comparten el estimador corregido. La optimización y la simulación usan estimaciones históricas. Para medir la precisión futura de los pronósticos o estrategias queda pendiente una evaluación fuera de muestra específica.

## Tableau data sources

`risk_metrics.csv` provides signed daily VaR and CVaR, drawdown and annualized ratios. `correlations_tableau.csv` has Row Asset, Column Asset and Correlation. `allocations_tableau.csv` has Portfolio, Asset and Weight. `efficient_frontier.csv` uses daily return and volatility as in the original CSV export. `provenance.json` documents the sample. These exports are generated locally. Tableau Public makes the workbook and underlying extract publicly accessible, so review source permissions before putting any data in it. Avoid attaching the raw prices or walk-forward traces to a public workbook.
