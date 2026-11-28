"""Analytical regression cases; synthetic returns, not investment results."""
import unittest
import numpy as np
import pandas as pd
from risk import max_drawdown, sortino_ratio, sharpe_ratio, var_cvar, portfolio_series, summarize

class RiskMetricTests(unittest.TestCase):
    def test_initial_loss_is_not_hidden(self):
        self.assertAlmostEqual(max_drawdown(pd.Series([-.1, 0])), -.1)
    def test_monotonic_gains(self):
        self.assertEqual(max_drawdown(pd.Series([.1, .2])), 0)
    def test_recovery_then_new_drawdown(self):
        self.assertAlmostEqual(max_drawdown(pd.Series([-.1, 1/9, -.2])), -.2)
    def test_complete_loss(self):
        self.assertEqual(max_drawdown(pd.Series([-1., 0.])), -1)
    def test_known_downside_deviation(self):
        # excess mean=.005; target downside deviation=sqrt(.0001/2)
        expected=np.sqrt(252)*.005/np.sqrt(.0001/2)
        self.assertAlmostEqual(sortino_ratio(pd.Series([.02, -.01])), expected)
    def test_constant_losses_have_defined_sortino(self):
        self.assertAlmostEqual(sortino_ratio(pd.Series([-.01, -.01])), -np.sqrt(252))
    def test_no_downside_is_undefined(self):
        self.assertTrue(np.isnan(sortino_ratio(pd.Series([.01, .02]))))
    def test_invalid_input(self):
        for values in ([], [np.nan], [np.inf], [-1.1]):
            for function in (max_drawdown, sortino_ratio):
                with self.subTest(values=values, function=function):
                    with self.assertRaises(ValueError): function(pd.Series(values))
    def test_invalid_periods(self):
        with self.assertRaises(ValueError): sortino_ratio(pd.Series([.01]), periods=0)

    def test_all_metrics_reject_invalid_returns(self):
        for values in ([], [np.nan], [np.inf], [-1.1], [[.1, .2]]):
            for function in (max_drawdown, sortino_ratio, sharpe_ratio, var_cvar, summarize):
                with self.subTest(values=values, function=function):
                    with self.assertRaises(ValueError): function(values)

    def test_nonfinite_or_noninteger_annualization_rejected(self):
        for function in (sortino_ratio, sharpe_ratio):
            for periods in (0, -1, np.nan, np.inf, 252.5, True):
                with self.subTest(function=function, periods=periods):
                    with self.assertRaises(ValueError): function([.01, -.02], periods=periods)
            for rf in (np.inf, np.nan):
                with self.assertRaises(ValueError): function([.01, -.02], rf=rf)

    def test_zero_volatility_sharpe_is_undefined(self):
        self.assertTrue(np.isnan(sharpe_ratio(pd.Series([.01, .01]))))

    def test_known_sharpe(self):
        self.assertAlmostEqual(sharpe_ratio(pd.Series([.02, -.01]), periods=4), 2/3)

    def test_tail_mass_includes_fractional_boundary(self):
        # 37.5% of four equally likely outcomes = worst 1.5 observations.
        value, expected_shortfall = var_cvar(pd.Series([-.4, -.2, .1, .2]), level=.625)
        self.assertAlmostEqual(value, -.2)
        self.assertAlmostEqual(expected_shortfall, (-.4-.1)/1.5)

    def test_tied_var_does_not_enlarge_tail(self):
        value, expected_shortfall = var_cvar(pd.Series([-.4, -.2, -.2, .1]), level=.5)
        self.assertAlmostEqual(value, -.2)
        self.assertAlmostEqual(expected_shortfall, -.3)

    def test_tiny_tail_uses_worst_observation(self):
        self.assertEqual(var_cvar(pd.Series([-.4, -.2, .1]), level=.99),(-.4,-.4))

    def test_invalid_confidence(self):
        for level in (0, 1, -1, np.nan, np.inf, True):
            with self.assertRaises(ValueError): var_cvar(pd.Series([-.1,.1]),level)

    def test_single_observation_portfolio_remains_series(self):
        data=pd.DataFrame({'A':[.1], 'B':[-.1]},index=['day'])
        out=portfolio_series(data,np.array([.75,.25]))
        self.assertIsInstance(out,pd.Series)
        self.assertEqual(out.index.tolist(),['day'])
        self.assertAlmostEqual(out.iloc[0],.05)

    def test_invalid_long_only_weights(self):
        data=pd.DataFrame({'A':[.1], 'B':[-.1]})
        for weights in ([0,0],[-.2,1.2],[.2,.2],[np.nan,1],[1],[[.5,.5]]):
            with self.subTest(weights=weights):
                with self.assertRaises(ValueError): portfolio_series(data,weights)

    def test_portfolio_rejects_bad_prices_and_duplicate_assets(self):
        for data in (pd.DataFrame({'A':[np.inf]}),pd.DataFrame({'A':[-1.1]}),pd.DataFrame([[.1,.2]],columns=['A','A'])):
            with self.assertRaises(ValueError): portfolio_series(data,np.ones(data.shape[1])/data.shape[1])

    def test_summary_integrates_portfolio_and_custom_annualization(self):
        data=pd.DataFrame({'A':[.02,-.04], 'B':[0,0]})
        metrics=summarize(portfolio_series(data,[.5,.5]),var_level=.5,periods=4)
        self.assertAlmostEqual(metrics['max_drawdown'],-.02)
        self.assertAlmostEqual(metrics['sharpe'],-2/3)
        self.assertAlmostEqual(metrics['VaR'],-.02)
        self.assertAlmostEqual(metrics['CVaR'],-.02)

    def test_drawdown_does_not_overflow_large_wealth(self):
        self.assertAlmostEqual(max_drawdown([1e200,1e200,-.5]),-.5)

if __name__ == '__main__': unittest.main()
