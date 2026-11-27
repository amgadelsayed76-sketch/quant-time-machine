# Time Machine Simulation Rules (permanent, set by the user 2026-11-14)

Apply to every Time Machine / Monte Carlo simulation: the platform's `MonteCarloEngine`
and the `trader-timemachine` skill.

1. **Saved seed.** Every simulation has a seed that is stored with its result, so the
   number can be reproduced exactly. Say the seed with every result.
2. **No candle that was not available at the entry decision.** Only bars closed before the
   decision time feed the simulation (history pool, regime labels, volatility). State the
   last bar used. Never "peek" at the entry bar's later data or at the future.
3. **Touching target and stop inside the same candle.** Use finer data if available
   (e.g. 5-minute bars inside a daily bar). If not, assume the most conservative
   scenario: the stop was hit first.
4. **Trading costs and slippage are always included.** Commission and adverse slippage on
   market fills (entry, stop, time exit). A frictionless run is allowed only as an
   explicitly labelled diagnostic, never as a result.
5. **Show confidence intervals and uncertainty, not the probability alone.** Report the
   Monte Carlo sampling interval, and the uncertainty from the limited history the
   simulation was built from (how many sessions / years). A point estimate without its
   range must not be presented.

Related fixed rules: no stop-loss orders in real trading (stops in a simulation are
reference levels, never orders); trade size is the user's decision.
