# Walk-forward evaluation lab (synthetic demo)

This addition is an independent portfolio engineering exercise, not a strategy
recommendation, employment claim or claim of profitable historical performance.
It does not download prices, place trades, or connect financial accounts.

## Reproduce

Install NumPy and pandas, then run:

```powershell
python -m unittest test_walk_forward -v
python walk_forward.py --output synthetic_evidence_run1
```

The new output directory contains labeled synthetic returns, three daily audit
traces and a notice. All strategies use exactly the same out-of-sample dates.
A fixed seed makes the illustration repeatable, not representative of markets.

## Method

- 60 prior observations per training window; allocation sees no current or future return.
- Long-only inverse-volatility allocation versus equal-weight rebalanced and equal-weight buy-and-hold baselines.
- Rebalance every 20 observations; weights drift with holdings between trades.
- Costs of 10 basis points per dollar bought **or** sold: L1 weight change, including initial purchases from cash.
- Fees reduce wealth before that period's return. This is a proportional turnover approximation, not an exact broker execution model.
- Audit traces include training end, trade indicator, opening weights, turnover, fee paid, gross/net return and wealth.
- Zero-volatility windows fall back to equal weights. Invalid data fails rather than being silently filled.

## Limits and next validation

No terminal liquidation charge, tax, bid/ask spread, market impact, borrowing,
currency conversion or liquidity constraint. The fixed universe excludes
survivorship/delisting effects. Periods are observation counts, not exchange
calendar months. Same-close availability of prior observations is assumed;
real deployment must allow data/processing latency. Missing data is rejected.
For real research, supply licensed, point-in-time adjusted total-return data,
freeze the universe and evaluation protocol, document execution timing and
compare robustness across windows and costs before making any conclusions.
These results must never be marketed as realized or expected investment returns.

## Validation update November 27 2026

The original 11 tests passed locally. The expanded suite has 17 passing tests
with warnings treated as errors, including a known nonzero return after fees,
shared strategy dates, invalid boolean parameters, audit-label collisions and
explicit failure on wealth underflow. The CLI generated three synthetic audit
traces with 200 evaluation rows each. No real-market data was downloaded.
CI reproduces the synthetic demonstration and saves the audit files as an artifact.

### English explanation

The loop trains only on observations before each allocation, charges costs on
buys and sells, applies the period return, and lets holdings drift. The analytical
example of 10% growth after a 10-bps opening fee gives wealth 0.999*1.1=1.0989.
All baselines share the same evaluation dates. A constant-weight daily portfolio
and this drifting-holdings lab answer different questions. Input guards now prevent
boolean schedules, ambiguous output columns and silent numerical exhaustion.
The costs remain proportional turnover approximations, not realistic fill models.
Interview question: why is a daily weighted average not buy-and-hold? Because it
implicitly resets weights each day; buy-and-hold weights change with relative returns.

### Explicación en español

El ciclo calcula cada asignación únicamente con observaciones anteriores,
cobra costos por compras y ventas, aplica el retorno y deja variar los pesos
con el valor de las posiciones. Una subida del 10% después de una comisión
inicial de 10 puntos básicos produce riqueza 0.999*1.1=1.0989.
Los tres enfoques usan las mismas fechas. Una cartera de pesos constantes diarios
y este laboratorio con posiciones que derivan representan supuestos distintos.
Las nuevas validaciones evitan calendarios booleanos, columnas ambiguas y
agotamiento numérico silencioso. Los costos siguen siendo aproximaciones, no
simulaciones de órdenes ejecutables. Pregunta de entrevista: ¿por qué pesos
constantes no equivalen a comprar y mantener? Porque suponen restablecer los
pesos cada día, mientras que comprar y mantener permite que cambien.
