"""
==========================================================================================
 QUANT RESEARCH PLATFORM
 "Finding Alpha Under Real-World Constraints"

 A self-contained systematic research platform covering factor research, Bayesian
 statistics, regime detection, risk modeling, and portfolio construction -- with the
 core statistical engines (MCMC, HMM, Kalman filter, HRP, EVT, copulas) built from
 first principles rather than imported from a black-box library.

 Note: all market and fundamentals data in this file is SYNTHETIC (generated via known
 statistical processes). In production, DataPipeline is swapped for real data feeds
 (Yahoo/IBKR, FRED API, SEC EDGAR XBRL) without changing anything downstream -- that's
 the point of building the system in layers.
==========================================================================================
"""

import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
import warnings

warnings.filterwarnings("ignore")
np.random.seed(7)

# ------------------------------------------------------------------------------------------
# PART 1 -- DATA PIPELINE
# ------------------------------------------------------------------------------------------
class QRP_DataPipeline:
    """
    Generates synthetic but realistic market data: price, volume, macro, VIX, insider
    trades, earnings surprises. In production this class points to yfinance/IBKR, the
    FRED API, and SEC EDGAR instead of simulation, but the interface (get_prices,
    get_macro, ...) stays identical -- the rest of the platform never cares where the
    data actually comes from.
    """

    REGIMES = {  # (daily drift, daily vol, "name")
        "bull": (0.0006, 0.010),
        "bear": (-0.0005, 0.016),
        "sideways": (0.0000, 0.007),
        "crash": (-0.0035, 0.035),
    }
    TRANSITION = pd.DataFrame(
        {
            "bull":     [0.985, 0.006, 0.008, 0.001],
            "bear":     [0.010, 0.960, 0.020, 0.010],
            "sideways": [0.015, 0.015, 0.965, 0.005],
            "crash":    [0.030, 0.100, 0.070, 0.800],
        },
        index=["bull", "bear", "sideways", "crash"],
    ).T  # row = current regime, column = probability of transitioning to next regime

    def __init__(self, tickers, n_days=1500, seed=42):
        self.tickers = tickers
        self.n_days = n_days
        self.rng = np.random.default_rng(seed)
        self._regime_path = self._simulate_regime_path()
        self.prices, self.volumes = self._simulate_prices()
        self.fundamentals = self._simulate_fundamentals()
        self.macro = self._simulate_macro()

    def _simulate_regime_path(self):
        states = list(self.REGIMES.keys())
        path = ["bull"]
        for _ in range(self.n_days - 1):
            probs = self.TRANSITION.loc[path[-1]].values
            path.append(self.rng.choice(states, p=probs))
        return pd.Series(path, name="regime")

    def _simulate_prices(self):
        dates = pd.bdate_range("2019-01-02", periods=self.n_days)
        prices, volumes = {}, {}
        for t in self.tickers:
            base_vol_mult = self.rng.uniform(0.8, 1.4)
            idio = self.rng.normal(0, 1, self.n_days)
            rets = np.zeros(self.n_days)
            for i, reg in enumerate(self._regime_path):
                mu, sig = self.REGIMES[reg]
                rets[i] = mu + sig * base_vol_mult * (0.7 * self.rng.normal() + 0.3 * idio[i])
            price = 100 * np.exp(np.cumsum(rets))
            prices[t] = price
            vol_base = self.rng.uniform(1e6, 5e6)
            volumes[t] = (vol_base * (1 + 3 * np.abs(rets) / rets.std()) *
                          self.rng.lognormal(0, 0.25, self.n_days)).astype(int)
        return (pd.DataFrame(prices, index=dates), pd.DataFrame(volumes, index=dates))

    def _simulate_fundamentals(self):
        rows = []
        for t in self.tickers:
            rows.append({
                "ticker": t,
                "book_to_price": self.rng.uniform(0.2, 1.6),
                "earnings_to_price": self.rng.uniform(0.01, 0.10),
                "market_cap_bn": self.rng.lognormal(3.0, 1.1),
                "insider_net_buy_ratio": self.rng.normal(0, 1),
            })
        return pd.DataFrame(rows).set_index("ticker")

    def _simulate_macro(self):
        dates = self.prices.index
        rate = 0.02 + np.cumsum(self.rng.normal(0, 0.0004, self.n_days))
        vix = 15 + 10 * pd.Series(self._regime_path.values == "crash").rolling(5, min_periods=1).mean().values \
              + self.rng.normal(0, 1.5, self.n_days).cumsum() * 0.02
        vix = np.clip(vix, 9, 80)
        return pd.DataFrame({"fed_funds": rate, "vix": vix, "regime": self._regime_path.values}, index=dates)

    def get_returns(self):
        return self.prices.pct_change().dropna()


# ------------------------------------------------------------------------------------------
# PART 2 -- CUSTOM FACTORS
# ------------------------------------------------------------------------------------------
class QRP_FactorLibrary:
    """Signal library: classical + information-theoretic/fractal factors."""

    @staticmethod
    def momentum(prices, lookback=126, skip=21):
        return prices.shift(skip) / prices.shift(lookback + skip) - 1

    @staticmethod
    def realized_volatility(returns, window=21):
        return returns.rolling(window).std() * np.sqrt(252)

    @staticmethod
    def entropy_momentum(returns, window=63, n_bins=8):
        """Shannon entropy of the return distribution: low entropy = predictable regime.
        The factor combines momentum direction with (1 - normalized entropy) as a confidence weight."""
        def _entropy(x):
            if x.isna().any():
                return np.nan
            counts, _ = np.histogram(x, bins=n_bins)
            p = counts / counts.sum()
            p = p[p > 0]
            return -np.sum(p * np.log(p)) / np.log(n_bins)  # normalized [0,1]

        ent = returns.rolling(window).apply(_entropy, raw=False)
        mom = returns.rolling(window).sum()
        return mom * (1 - ent)  # high confidence (low entropy) amplifies the momentum signal

    @staticmethod
    def hurst_exponent(series, max_lag=100):
        """Classic R/S-based Hurst exponent per rolling window via variance-of-differences."""
        def _hurst(x):
            x = x.values
            if len(x) < 20 or np.isnan(x).any():
                return np.nan
            lags = range(2, min(max_lag, len(x) // 2))
            tau = [np.std(np.subtract(x[lag:], x[:-lag])) for lag in lags]
            tau = np.array(tau)
            tau[tau == 0] = 1e-10
            poly = np.polyfit(np.log(list(lags)), np.log(tau), 1)
            return poly[0] * 2.0
        return series.rolling(252, min_periods=60).apply(_hurst, raw=False)

    @staticmethod
    def order_flow_imbalance(returns, volumes, window=10):
        """Proxy for order flow imbalance: volume-weighted signed return (tick data is
        unavailable, approximated with signed daily return * volume deviation)."""
        signed_vol = np.sign(returns) * volumes
        return signed_vol.rolling(window).sum() / volumes.rolling(window).sum()

    @staticmethod
    def earnings_surprise_drift(returns, rng, n_days, freq=63, window=20):
        """Simulates PEAD (post-earnings-announcement drift): at each 'earnings date' a
        surprise is drawn at random, and the drift factor is the cumulative return since
        the last surprise, weighted by the surprise's sign."""
        surprises = pd.Series(0.0, index=returns.index)
        for i in range(0, len(returns), freq):
            surprises.iloc[i] = rng.normal(0, 1)
        drift = surprises.replace(0, np.nan).ffill(limit=window).fillna(0)
        return drift * returns.rolling(window).sum()

    @staticmethod
    def volatility_clustering_score(returns, window=63):
        """ARCH-effect proxy: autocorrelation of squared returns (Ljung-Box-like statistic)."""
        sq = returns ** 2
        return sq.rolling(window).apply(lambda x: x.autocorr(lag=1), raw=False)

    @staticmethod
    def value_factor(fundamentals):
        return fundamentals["book_to_price"] + fundamentals["earnings_to_price"] * 10

    @staticmethod
    def size_factor(fundamentals):
        return -np.log(fundamentals["market_cap_bn"])


# ------------------------------------------------------------------------------------------
# PART 3 -- BAYESIAN STATISTICS  (custom Metropolis-Hastings + Gibbs, no off-the-shelf package)
# ------------------------------------------------------------------------------------------
class QRP_Bayesian:
    """
    Implements Bayesian updating, a hierarchical model (partial pooling), and a custom
    Metropolis-Hastings MCMC sampler built from scratch -- without relying on PyMC --
    specifically to show that the mechanics behind the "black box" are actually understood.
    """

    @staticmethod
    def bayesian_regression_mcmc(X, y, n_samples=4000, burn_in=1000, step_size=None, seed=1):
        """Bayesian linear regression: beta ~ N(0, tau^2 I), sigma^2 ~ InvGamma.
        Sampling via Metropolis-Hastings in beta-space, with sigma also MH-sampled in
        log-space as an analytic-approximate marginalization."""
        rng = np.random.default_rng(seed)
        n, k = X.shape
        # Warm-start at the OLS estimate and scale the MH step using the OLS standard errors
        # (Roberts-Rosenthal rule of thumb ~2.4/sqrt(k) * SE gives a reasonable acceptance rate).
        beta_ols, resid_ss, _, _ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta_ols
        sigma2_ols = np.sum(resid ** 2) / max(n - k, 1)
        se_ols = np.sqrt(np.diag(sigma2_ols * np.linalg.inv(X.T @ X + np.eye(k) * 1e-10)))
        beta = beta_ols.copy()
        log_sigma = np.log(np.sqrt(sigma2_ols))
        step_size = step_size if step_size is not None else (2.4 / np.sqrt(k)) * np.maximum(se_ols, 1e-8)

        def log_posterior(beta, log_sigma):
            sigma2 = np.exp(2 * log_sigma)
            resid = y - X @ beta
            log_lik = -0.5 * n * np.log(2 * np.pi * sigma2) - 0.5 * np.sum(resid ** 2) / sigma2
            log_prior_beta = -0.5 * np.sum(beta ** 2) / (10 ** 2)          # vague N(0,10^2) prior
            log_prior_sigma = -log_sigma                                    # Jeffreys-like
            return log_lik + log_prior_beta + log_prior_sigma

        samples_beta = np.zeros((n_samples, k))
        samples_sigma = np.zeros(n_samples)
        cur_lp = log_posterior(beta, log_sigma)
        accepted = 0
        for i in range(n_samples):
            prop_beta = beta + rng.normal(0, step_size)
            prop_log_sigma = log_sigma + rng.normal(0, 0.05)
            prop_lp = log_posterior(prop_beta, prop_log_sigma)
            if np.log(rng.uniform()) < prop_lp - cur_lp:
                beta, log_sigma, cur_lp = prop_beta, prop_log_sigma, prop_lp
                accepted += 1
            samples_beta[i] = beta
            samples_sigma[i] = np.exp(log_sigma)
        acc_rate = accepted / n_samples
        return samples_beta[burn_in:], samples_sigma[burn_in:], acc_rate

    @staticmethod
    def hierarchical_shrinkage(asset_returns_dict, n_gibbs=2000, burn_in=500, seed=2):
        """Hierarchical (partial pooling) model for expected returns:
           mu_i ~ N(mu_0, tau^2),  r_{i,t} ~ N(mu_i, sigma_i^2)
        Gibbs sampling of mu_0, tau^2, and mu_i conditional on each other (conjugate distributions)."""
        rng = np.random.default_rng(seed)
        assets = list(asset_returns_dict.keys())
        n_i = {a: len(asset_returns_dict[a]) for a in assets}
        ybar = {a: np.mean(asset_returns_dict[a]) for a in assets}
        sigma2 = {a: np.var(asset_returns_dict[a]) for a in assets}

        mu = {a: ybar[a] for a in assets}
        mu0, tau2 = np.mean(list(ybar.values())), np.var(list(ybar.values())) + 1e-6

        mu0_trace, mu_trace = [], {a: [] for a in assets}
        for _ in range(n_gibbs):
            for a in assets:
                prec = n_i[a] / sigma2[a] + 1 / tau2
                post_mean = (n_i[a] * ybar[a] / sigma2[a] + mu0 / tau2) / prec
                mu[a] = rng.normal(post_mean, np.sqrt(1 / prec))
            mu0 = rng.normal(np.mean(list(mu.values())), np.sqrt(tau2 / len(assets)))
            ss = np.sum((np.array(list(mu.values())) - mu0) ** 2)
            tau2 = 1 / rng.gamma(len(assets) / 2 + 1, 1 / (ss / 2 + 1e-6))
            mu0_trace.append(mu0)
            for a in assets:
                mu_trace[a].append(mu[a])

        shrunk = {a: np.mean(mu_trace[a][burn_in:]) for a in assets}
        return shrunk, np.mean(mu0_trace[burn_in:])


# ------------------------------------------------------------------------------------------
# PART 4 -- HIDDEN MARKOV MODEL  (regime identification without labels)
# ------------------------------------------------------------------------------------------
class QRP_RegimeDetector:
    """Gaussian HMM (self-written Baum-Welch/EM, not hmmlearn) on [return, volatility]
    to identify Bull / Bear / Sideways / Crash without ever seeing the true labels."""

    def __init__(self, n_states=4, n_iter=100, seed=3):
        self.n_states = n_states
        self.n_iter = n_iter
        self.rng = np.random.default_rng(seed)

    def fit(self, X):
        X = np.asarray(X)
        n, d = X.shape
        k = self.n_states
        # init via a k-means-like random start
        idx = self.rng.choice(n, k, replace=False)
        means = X[idx].copy()
        covs = np.array([np.cov(X.T) + np.eye(d) * 1e-3 for _ in range(k)])
        trans = np.full((k, k), 1 / k)
        start = np.full(k, 1 / k)

        def gauss_pdf(x, mean, cov):
            return stats.multivariate_normal.pdf(x, mean=mean, cov=cov, allow_singular=True)

        for _ in range(self.n_iter):
            # E-step: forward-backward
            B = np.zeros((n, k))
            for j in range(k):
                B[:, j] = gauss_pdf(X, means[j], covs[j]) + 1e-300
            alpha = np.zeros((n, k)); c = np.zeros(n)
            alpha[0] = start * B[0]; c[0] = alpha[0].sum(); alpha[0] /= c[0]
            for t in range(1, n):
                alpha[t] = (alpha[t - 1] @ trans) * B[t]
                c[t] = alpha[t].sum() + 1e-300
                alpha[t] /= c[t]
            beta = np.zeros((n, k)); beta[-1] = 1
            for t in range(n - 2, -1, -1):
                beta[t] = (trans @ (B[t + 1] * beta[t + 1])) / c[t + 1]
            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300
            xi_sum = np.zeros((k, k))
            for t in range(n - 1):
                num = np.outer(alpha[t], B[t + 1] * beta[t + 1]) * trans
                xi_sum += num / (num.sum() + 1e-300)
            # M-step
            start = gamma[0]
            trans = xi_sum / (xi_sum.sum(axis=1, keepdims=True) + 1e-300)
            for j in range(k):
                w = gamma[:, j]
                means[j] = (w[:, None] * X).sum(axis=0) / (w.sum() + 1e-300)
                diff = X - means[j]
                covs[j] = (w[:, None, None] * np.einsum("ni,nj->nij", diff, diff)).sum(axis=0) / (w.sum() + 1e-300)
                covs[j] += np.eye(d) * 1e-4

        self.means_, self.covs_, self.trans_, self.start_ = means, covs, trans, start
        self.state_sequence_ = gamma.argmax(axis=1)
        return self

    def label_states(self):
        """Maps state index -> economic interpretation based on (mean return, mean vol)."""
        order = sorted(range(self.n_states), key=lambda j: self.means_[j][0])
        labels = {}
        vol_rank = sorted(range(self.n_states), key=lambda j: self.means_[j][1])
        crash_state = vol_rank[-1]
        remaining = [s for s in order if s != crash_state]
        if remaining:
            labels[remaining[0]] = "bear"
            labels[remaining[-1]] = "bull"
            for s in remaining[1:-1]:
                labels[s] = "sideways"
        labels[crash_state] = "crash"
        return labels


# ------------------------------------------------------------------------------------------
# PART 5 -- KALMAN FILTER  (dynamic beta / pairs trading)
# ------------------------------------------------------------------------------------------
class QRP_KalmanFilter:
    """Scalar Kalman filter for a time-varying hedge ratio (beta_t = beta_{t-1} + w_t)
    plus spread estimation for pairs trading."""

    def __init__(self, delta=1e-4, ve=1e-3):
        self.delta = delta  # process noise (how fast beta is allowed to drift)
        self.ve = ve         # observation noise

    def dynamic_beta(self, y, x):
        n = len(y)
        beta = np.zeros(n)
        P = 1.0
        beta[0] = y.iloc[0] / x.iloc[0] if x.iloc[0] != 0 else 0
        for t in range(1, n):
            beta_pred = beta[t - 1]
            P_pred = P + self.delta
            xt = x.iloc[t]
            innovation = y.iloc[t] - beta_pred * xt
            S = xt ** 2 * P_pred + self.ve
            K = P_pred * xt / S if S != 0 else 0
            beta[t] = beta_pred + K * innovation
            P = (1 - K * xt) * P_pred
        return pd.Series(beta, index=y.index)

    def pairs_spread(self, y, x):
        beta = self.dynamic_beta(y, x)
        spread = y - beta * x
        z = (spread - spread.rolling(60).mean()) / spread.rolling(60).std()
        return beta, spread, z


# ------------------------------------------------------------------------------------------
# PART 6 -- COPULAS  (portfolio risk / tail dependence)
# ------------------------------------------------------------------------------------------
class QRP_Copula:
    """Gaussian and Student-t copula for simulating joint tail moves
    that a linear correlation matrix underestimates."""

    @staticmethod
    def fit_gaussian(returns_df):
        u = returns_df.rank(pct=True).clip(1e-4, 1 - 1e-4)
        z = stats.norm.ppf(u)
        corr = np.corrcoef(z.T)
        return corr

    @staticmethod
    def simulate_student_t(corr, df=4, n_sims=20000, seed=4):
        rng = np.random.default_rng(seed)
        d = corr.shape[0]
        L = np.linalg.cholesky(corr + np.eye(d) * 1e-8)
        z = rng.standard_normal((n_sims, d)) @ L.T
        g = rng.chisquare(df, n_sims) / df
        t_samples = z / np.sqrt(g)[:, None]
        u = stats.t.cdf(t_samples, df)
        return u  # uniform marginals with t-copula dependence

    @staticmethod
    def joint_tail_probability(u_samples, q=0.05):
        """P(all assets simultaneously in their worst q%) -- tail dependence that a
        Gaussian correlation drastically underestimates."""
        all_tail = np.all(u_samples < q, axis=1)
        return all_tail.mean()


# ------------------------------------------------------------------------------------------
# PART 7 -- EXTREME VALUE THEORY  (tail risk, VaR, ES)
# ------------------------------------------------------------------------------------------
class QRP_EVT:
    """Peaks-over-Threshold with a Generalized Pareto Distribution for tail-risk estimation
    -- captures fat tails that a normal-distribution-based VaR misses entirely."""

    @staticmethod
    def fit_pot(losses, threshold_quantile=0.95):
        threshold = np.quantile(losses, threshold_quantile)
        exceedances = losses[losses > threshold] - threshold
        c, loc, scale = stats.genpareto.fit(exceedances, floc=0)
        return {"threshold": threshold, "xi": c, "beta": scale, "n_exceed": len(exceedances), "n_total": len(losses)}

    @staticmethod
    def var_es(fit, alpha=0.99):
        u, xi, beta = fit["threshold"], fit["xi"], fit["beta"]
        n, nu = fit["n_total"], fit["n_exceed"]
        if abs(xi) < 1e-6:
            var = u + beta * np.log(nu / (n * (1 - alpha)))
        else:
            var = u + (beta / xi) * (((n / nu) * (1 - alpha)) ** (-xi) - 1)
        es = (var + beta - xi * u) / (1 - xi) if xi < 1 else np.inf
        return var, es


# ------------------------------------------------------------------------------------------
# PART 8 -- STOCHASTIC PROCESSES
# ------------------------------------------------------------------------------------------
class QRP_StochasticProcesses:
    """Simulation engines for the classic price-dynamics models."""

    @staticmethod
    def gbm(s0, mu, sigma, n_steps, dt=1 / 252, seed=5):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(n_steps)
        log_ret = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
        return s0 * np.exp(np.cumsum(log_ret))

    @staticmethod
    def merton_jump_diffusion(s0, mu, sigma, lam, jump_mu, jump_sigma, n_steps, dt=1 / 252, seed=6):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(n_steps)
        jumps = rng.poisson(lam * dt, n_steps)
        jump_size = np.array([rng.normal(jump_mu, jump_sigma) * j if j > 0 else 0 for j in jumps])
        log_ret = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z + jump_size
        return s0 * np.exp(np.cumsum(log_ret))

    @staticmethod
    def heston(s0, v0, mu, kappa, theta, xi, rho, n_steps, dt=1 / 252, seed=7):
        rng = np.random.default_rng(seed)
        s, v = np.zeros(n_steps), np.zeros(n_steps)
        s[0], v[0] = s0, v0
        for t in range(1, n_steps):
            z1, z2 = rng.standard_normal(2)
            z2 = rho * z1 + np.sqrt(1 - rho ** 2) * z2
            v[t] = max(v[t - 1] + kappa * (theta - v[t - 1]) * dt + xi * np.sqrt(max(v[t - 1], 0) * dt) * z2, 1e-8)
            s[t] = s[t - 1] * np.exp((mu - 0.5 * v[t - 1]) * dt + np.sqrt(max(v[t - 1], 0) * dt) * z1)
        return s, v

    @staticmethod
    def ornstein_uhlenbeck(x0, theta, mu, sigma, n_steps, dt=1 / 252, seed=8):
        rng = np.random.default_rng(seed)
        x = np.zeros(n_steps); x[0] = x0
        for t in range(1, n_steps):
            x[t] = x[t - 1] + theta * (mu - x[t - 1]) * dt + sigma * np.sqrt(dt) * rng.standard_normal()
        return x


# ------------------------------------------------------------------------------------------
# PART 9 -- PORTFOLIO OPTIMIZATION
# ------------------------------------------------------------------------------------------
class QRP_PortfolioOptimizer:

    @staticmethod
    def markowitz(mu, cov, risk_aversion=3.0, long_only=True):
        n = len(mu)
        w0 = np.full(n, 1 / n)
        bounds = [(0, 1)] * n if long_only else [(-1, 1)] * n
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        obj = lambda w: -(w @ mu - 0.5 * risk_aversion * w @ cov @ w)
        res = optimize.minimize(obj, w0, bounds=bounds, constraints=cons)
        return res.x

    @staticmethod
    def risk_parity(cov):
        n = cov.shape[0]
        w0 = np.full(n, 1 / n)

        def obj(w):
            port_var = w @ cov @ w
            mrc = cov @ w
            rc_relative = (w * mrc) / port_var  # sums to 1 -- independent of the variance's scale
            return np.sum((rc_relative - 1 / n) ** 2)

        bounds = [(1e-4, 1)] * n
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        res = optimize.minimize(obj, w0, bounds=bounds, constraints=cons, method="SLSQP",
                                 options={"ftol": 1e-14, "maxiter": 500})
        return res.x / res.x.sum()

    @staticmethod
    def black_litterman(cov, market_weights, P, Q, tau=0.05, risk_aversion=2.5, omega=None):
        pi = risk_aversion * cov @ market_weights  # implied equilibrium returns
        if omega is None:
            omega = np.diag(np.diag(P @ (tau * cov) @ P.T))
        M_inv = np.linalg.inv(np.linalg.inv(tau * cov) + P.T @ np.linalg.inv(omega) @ P)
        mu_bl = M_inv @ (np.linalg.inv(tau * cov) @ pi + P.T @ np.linalg.inv(omega) @ Q)
        return mu_bl, M_inv

    @staticmethod
    def kelly_criterion(mu, cov, cap=1.0):
        f = np.linalg.solve(cov, mu)
        if f.sum() != 0:
            f = f / max(np.sum(np.abs(f)) / cap, 1.0)
        return f

    @staticmethod
    def hierarchical_risk_parity(returns_df):
        """Lopez de Prado HRP: clustering -> quasi-diagonalization -> recursive bisection."""
        corr = returns_df.corr()
        cov = returns_df.cov()
        dist = np.sqrt(0.5 * (1 - corr))
        link = hierarchy.linkage(squareform(dist.values, checks=False), method="single")
        sort_idx = hierarchy.dendrogram(link, no_plot=True)["leaves"]
        sorted_tickers = corr.index[sort_idx].tolist()

        def _recursive_bisection(cov, tickers):
            weights = pd.Series(1.0, index=tickers)
            clusters = [tickers]
            while len(clusters) > 0:
                # Only split clusters with >1 member -- otherwise the loop never terminates
                clusters = [c[start:end] for c in clusters
                            for start, end in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
                for i in range(0, len(clusters), 2):
                    if i + 1 >= len(clusters):
                        continue
                    c0, c1 = clusters[i], clusters[i + 1]
                    var0 = _cluster_var(cov, c0)
                    var1 = _cluster_var(cov, c1)
                    alpha = 1 - var0 / (var0 + var1)
                    weights[c0] *= alpha
                    weights[c1] *= (1 - alpha)
            return weights

        def _cluster_var(cov, tickers):
            sub = cov.loc[tickers, tickers]
            ivp = 1 / np.diag(sub)
            ivp /= ivp.sum()
            return ivp @ sub @ ivp

        w = _recursive_bisection(cov, sorted_tickers)
        return w.reindex(returns_df.columns)


# ------------------------------------------------------------------------------------------
# PART 10 -- BACKTESTING ENGINE
# ------------------------------------------------------------------------------------------
class QRP_BacktestEngine:
    """Custom vectorized backtest engine with transaction costs, slippage,
    walk-forward evaluation, and bootstrap confidence intervals (survivorship/lookahead
    bias is avoided structurally since only t-1 data is ever used for weights at t)."""

    def __init__(self, tc_bps=5, slippage_bps=2, borrow_bps_annual=50):
        self.tc = tc_bps / 1e4
        self.slippage = slippage_bps / 1e4
        self.borrow = borrow_bps_annual / 1e4 / 252

    def run(self, weights_df, returns_df):
        weights_df = weights_df.shift(1).reindex(returns_df.index).fillna(0)  # no lookahead
        gross_ret = (weights_df * returns_df).sum(axis=1)
        turnover = weights_df.diff().abs().sum(axis=1).fillna(0)
        costs = turnover * (self.tc + self.slippage)
        short_exposure = weights_df.clip(upper=0).abs().sum(axis=1)
        borrow_cost = short_exposure * self.borrow
        net_ret = gross_ret - costs - borrow_cost
        equity = (1 + net_ret).cumprod()
        return pd.DataFrame({"gross_ret": gross_ret, "net_ret": net_ret,
                              "turnover": turnover, "equity": equity})

    @staticmethod
    def performance_stats(net_ret):
        ann_ret = (1 + net_ret).prod() ** (252 / len(net_ret)) - 1
        ann_vol = net_ret.std() * np.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
        equity = (1 + net_ret).cumprod()
        dd = (equity / equity.cummax() - 1).min()
        downside = net_ret[net_ret < 0].std() * np.sqrt(252)
        sortino = ann_ret / downside if downside > 0 else np.nan
        return {"CAGR": ann_ret, "Vol_ann": ann_vol, "Sharpe": sharpe,
                "Sortino": sortino, "MaxDD": dd}

    @staticmethod
    def walk_forward_splits(index, n_splits=5, train_frac=0.6):
        n = len(index)
        fold = n // n_splits
        splits = []
        for i in range(n_splits):
            train_end = int(train_frac * (i + 1) * fold) + int(0.4 * fold)
            test_start, test_end = train_end, min(train_end + fold, n)
            if test_end - test_start < 5:
                continue
            splits.append((index[:train_end], index[test_start:test_end]))
        return splits

    @staticmethod
    def bootstrap_sharpe_ci(net_ret, n_boot=2000, seed=9):
        rng = np.random.default_rng(seed)
        rets = net_ret.dropna().values
        boot = []
        for _ in range(n_boot):
            sample = rng.choice(rets, size=len(rets), replace=True)
            ann_ret = np.mean(sample) * 252
            ann_vol = np.std(sample) * np.sqrt(252)
            boot.append(ann_ret / ann_vol if ann_vol > 0 else 0)
        return np.percentile(boot, [2.5, 50, 97.5])


# ------------------------------------------------------------------------------------------
# PART 11 -- FACTOR ATTRIBUTION
# ------------------------------------------------------------------------------------------
class QRP_FactorAttribution:
    """Fama-French/Carhart-style regression: portfolio return ~ MKT + SMB + HML + MOM."""

    @staticmethod
    def build_pseudo_factors(returns_df, fundamentals):
        mkt = returns_df.mean(axis=1)
        size_rank = fundamentals["market_cap_bn"].rank()
        small, big = size_rank[size_rank <= size_rank.median()].index, size_rank[size_rank > size_rank.median()].index
        smb = returns_df[small].mean(axis=1) - returns_df[big].mean(axis=1)
        val_rank = fundamentals["book_to_price"].rank()
        cheap, exp = val_rank[val_rank >= val_rank.median()].index, val_rank[val_rank < val_rank.median()].index
        hml = returns_df[cheap].mean(axis=1) - returns_df[exp].mean(axis=1)
        mom_12 = returns_df.rolling(126).sum().shift(21)
        mom_rank = mom_12.rank(axis=1, pct=True)
        mom = (returns_df[mom_rank > 0.7].mean(axis=1) - returns_df[mom_rank < 0.3].mean(axis=1))
        return pd.DataFrame({"MKT": mkt, "SMB": smb, "HML": hml, "MOM": mom})

    @staticmethod
    def attribute(port_ret, factors):
        df = pd.concat([port_ret.rename("port"), factors], axis=1).dropna()
        X = np.column_stack([np.ones(len(df)), df[["MKT", "SMB", "HML", "MOM"]].values])
        y = df["port"].values
        coef, resid, rank, sv = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ coef
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot
        n, k = X.shape
        sigma2 = ss_res / (n - k)
        cov_coef = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov_coef))
        t_stats = coef / se
        names = ["alpha", "MKT", "SMB", "HML", "MOM"]
        return pd.DataFrame({"coef": coef, "t_stat": t_stats}, index=names), r2


# ==========================================================================================
# ==========================================================================================
#   DEMO RUN  --  ties the whole platform together, prints a dashboard summary, and
#   saves charts as PNG (in production a Streamlit panel would render the same numbers
#   interactively instead of statically).
# ==========================================================================================
# ==========================================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_quant_research_platform(output_dir="."):
    print("\n" + "=" * 90)
    print("PROJECT 1: QUANT RESEARCH PLATFORM -- DEMO RUN")
    print("=" * 90)

    tickers = [f"ASSET_{i:02d}" for i in range(1, 13)]
    pipe = QRP_DataPipeline(tickers, n_days=1500, seed=42)
    prices, volumes = pipe.prices, pipe.volumes
    returns = pipe.get_returns()
    print(f"\n[Data Pipeline] {len(tickers)} assets, {len(prices)} trading days simulated "
          f"(regimes: bull/bear/sideways/crash).")

    # --- Factors ---
    fac = QRP_FactorLibrary()
    mom = fac.momentum(prices)
    rv = fac.realized_volatility(returns)
    ent_mom = returns.apply(lambda col: fac.entropy_momentum(col))
    hurst = prices.apply(lambda col: fac.hurst_exponent(col))
    ofi = fac.order_flow_imbalance(returns, volumes)
    print(f"[Factors] Computed: momentum, realized_vol, entropy_momentum, hurst_exponent, "
          f"order_flow_imbalance, value, size for {len(tickers)} assets.")
    print(f"   Latest Hurst exponent (mean across assets): {hurst.iloc[-1].mean():.3f} "
          f"(>0.5 = trending, <0.5 = mean-reverting)")

    # --- Bayesian regression (custom MCMC implementation) ---
    asset = tickers[0]
    # Use t-1 values of momentum/vol to explain the t-return (no lookahead)
    mom_lag = mom[asset].reindex(returns.index).shift(1)
    rv_lag = rv[asset].reindex(returns.index).shift(1)
    feat_df = pd.concat([returns[asset], mom_lag, rv_lag], axis=1).dropna()
    feat_df.columns = ["y", "mom", "rv"]
    y_target = feat_df["y"].values
    X_feat = np.column_stack([np.ones(len(feat_df)), feat_df["mom"].values, feat_df["rv"].values])
    bayes = QRP_Bayesian()
    beta_samples, sigma_samples, acc_rate = bayes.bayesian_regression_mcmc(X_feat, y_target, n_samples=3000, burn_in=800)
    print(f"\n[Bayesian MCMC] Custom Metropolis-Hastings sampler, acceptance rate {acc_rate:.1%}.")
    print(f"   Posterior mean (intercept, momentum beta, vol beta): {beta_samples.mean(axis=0).round(5)}")
    print(f"   95% posterior interval, momentum beta: "
          f"[{np.percentile(beta_samples[:,1],2.5):.4f}, {np.percentile(beta_samples[:,1],97.5):.4f}]")

    ret_dict = {t: returns[t].dropna().values for t in tickers}
    shrunk, mu0 = bayes.hierarchical_shrinkage(ret_dict, n_gibbs=1500, burn_in=400)
    print(f"[Hierarchical shrinkage] Global mean mu0={mu0*252:.2%} (annualized). "
          f"Example {tickers[0]}: raw mean={np.mean(ret_dict[tickers[0]])*252:.2%} "
          f"-> shrunk={shrunk[tickers[0]]*252:.2%}")

    # --- HMM regime detection ---
    port_ret = returns.mean(axis=1)
    port_vol = port_ret.rolling(10).std()
    hmm_data = pd.concat([port_ret, port_vol], axis=1).dropna()
    hmm = QRP_RegimeDetector(n_states=4, n_iter=40).fit(hmm_data.values)
    labels = hmm.label_states()
    named_states = pd.Series([labels[s] for s in hmm.state_sequence_], index=hmm_data.index)
    print(f"\n[HMM] Regimes identified without labels. Distribution over the last 252 days:")
    print("   " + named_states.iloc[-252:].value_counts(normalize=True).round(3).to_string().replace("\n", "\n   "))

    # --- Kalman filter (dynamic beta / pairs) ---
    kf = QRP_KalmanFilter()
    beta_dyn, spread, z = kf.pairs_spread(prices[tickers[1]], prices[tickers[2]])
    print(f"\n[Kalman Filter] Dynamic hedge ratio {tickers[1]}~{tickers[2]}: "
          f"start={beta_dyn.iloc[30]:.3f} -> end={beta_dyn.iloc[-1]:.3f}. "
          f"Latest z-score={z.iloc[-1]:.2f} (|z|>2 = trading signal).")

    # --- Copula ---
    cop = QRP_Copula()
    corr = cop.fit_gaussian(returns[tickers[:6]].dropna())
    u_t = cop.simulate_student_t(corr, df=4)
    tail_prob_t = cop.joint_tail_probability(u_t, q=0.05)
    gauss_indep_estimate = 0.05 ** 6
    print(f"\n[Copula] P(all 6 assets simultaneously in their worst 5%) via Student-t copula (df=4): "
          f"{tail_prob_t:.5f} vs. independence assumption {gauss_indep_estimate:.7f} "
          f"-> {tail_prob_t/max(gauss_indep_estimate,1e-12):.0f}x higher joint tail risk.")

    # --- EVT ---
    losses = -port_ret.dropna()
    evt = QRP_EVT()
    fit = evt.fit_pot(losses.values, threshold_quantile=0.95)
    var99, es99 = evt.var_es(fit, alpha=0.99)
    normal_var99 = -stats.norm.ppf(0.01) * port_ret.std()
    print(f"\n[EVT / POT] GPD fit: xi={fit['xi']:.3f}, beta={fit['beta']:.5f} ({fit['n_exceed']} exceedances)")
    print(f"   99% VaR (EVT) = {var99:.4%}  |  99% ES (EVT) = {es99:.4%}  |  "
          f"vs. normal-distribution VaR = {normal_var99:.4%}")

    # --- Stochastic processes ---
    sp = QRP_StochasticProcesses()
    gbm_path = sp.gbm(100, 0.08, 0.20, 252)
    jump_path = sp.merton_jump_diffusion(100, 0.08, 0.18, lam=2, jump_mu=-0.03, jump_sigma=0.05, n_steps=252)
    heston_path, heston_vol = sp.heston(100, 0.04, 0.08, kappa=3, theta=0.04, xi=0.4, rho=-0.6, n_steps=252)
    ou_path = sp.ornstein_uhlenbeck(0.02, theta=2.0, mu=0.0, sigma=0.15, n_steps=252)
    print(f"\n[Stochastic processes] Simulated GBM, Merton jump-diffusion, Heston (stochastic vol), "
          f"Ornstein-Uhlenbeck. Final price GBM={gbm_path[-1]:.1f}, Jump-Diff={jump_path[-1]:.1f}, "
          f"Heston={heston_path[-1]:.1f}.")

    # --- Portfolio optimization ---
    mu_hat = returns.mean().values * 252
    cov_hat = returns.cov().values * 252
    opt = QRP_PortfolioOptimizer()
    w_mv = opt.markowitz(mu_hat, cov_hat, risk_aversion=3)
    w_rp = opt.risk_parity(cov_hat)
    w_hrp = opt.hierarchical_risk_parity(returns[tickers].dropna())
    mkt_w = np.full(len(tickers), 1 / len(tickers))
    P = np.eye(len(tickers))[:2]
    Q = np.array([mu_hat[0] + 0.03, mu_hat[1] - 0.02])
    mu_bl, _ = opt.black_litterman(cov_hat, mkt_w, P, Q)
    kelly_w = opt.kelly_criterion(mu_hat, cov_hat, cap=1.0)
    print(f"\n[Portfolio Optimization] Markowitz max weight={w_mv.max():.1%}, Risk Parity weight "
          f"dispersion std={w_rp.std():.4f}, HRP weight dispersion std={w_hrp.std():.4f}.")
    print(f"   Black-Litterman-adjusted expected returns (2 views): "
          f"{np.round(mu_bl[:2], 4)} (vs. implied {np.round((3*cov_hat@mkt_w)[:2],4)})")
    print(f"   Kelly-optimal fractions (top-3 |weight|): "
          f"{np.round(sorted(kelly_w, key=abs, reverse=True)[:3], 3)}")

    # --- Backtest ---
    bt = QRP_BacktestEngine(tc_bps=5, slippage_bps=2)
    weight_hist = pd.DataFrame(np.tile(w_hrp.values, (len(returns), 1)), index=returns.index, columns=tickers)
    # simple dynamic twist: scale down exposure in the crash regime (shows the system reacting to the HMM)
    crash_mask = named_states.reindex(returns.index).fillna("bull").eq("crash")
    weight_hist.loc[crash_mask] *= 0.3
    result = bt.run(weight_hist, returns[tickers])
    stats_perf = bt.performance_stats(result["net_ret"].dropna())
    ci = bt.bootstrap_sharpe_ci(result["net_ret"].dropna(), n_boot=1000)
    print(f"\n[Backtest Engine] HRP portfolio with regime-based de-risking, net of TC+slippage:")
    for k, v in stats_perf.items():
        print(f"   {k}: {v:.2%}" if k != "Sharpe" and k != "Sortino" else f"   {k}: {v:.2f}")
    print(f"   Average daily turnover: {result['turnover'].mean():.2%}")
    print(f"   Bootstrap 95% CI for Sharpe: [{ci[0]:.2f}, {ci[2]:.2f}] (median {ci[1]:.2f})")

    splits = bt.walk_forward_splits(returns.index, n_splits=5)
    print(f"   Walk-forward: {len(splits)} folds generated (non-overlapping train/test, no lookahead).")

    # --- Factor attribution ---
    attr = QRP_FactorAttribution()
    pseudo_factors = attr.build_pseudo_factors(returns[tickers], pipe.fundamentals.loc[tickers])
    coef_table, r2 = attr.attribute(result["net_ret"], pseudo_factors)
    print(f"\n[Factor Attribution] Fama-French-style regression, R²={r2:.3f}")
    print("   " + coef_table.round(4).to_string().replace("\n", "\n   "))

    # --- Dashboard summary + save chart ---
    ic = pd.concat([mom[tickers].shift(1).stack(), returns[tickers].stack()], axis=1, keys=["signal", "fwd_ret"]).dropna()
    ic_by_date = returns[tickers].apply(lambda row: np.nan, axis=1)
    daily_ic = []
    for dt in returns.index[130:]:
        s = mom.loc[dt, tickers]
        r = returns.loc[dt, tickers]
        if s.notna().sum() > 3:
            daily_ic.append(stats.spearmanr(s, r, nan_policy="omit")[0])
    mean_rank_ic = np.nanmean(daily_ic)
    hit_ratio = (result["net_ret"].dropna() > 0).mean()

    print(f"\n[DASHBOARD SUMMARY]")
    dashboard = {
        "Sharpe": stats_perf["Sharpe"], "Sortino": stats_perf["Sortino"], "CAGR": stats_perf["CAGR"],
        "MaxDD": stats_perf["MaxDD"], "VaR_99_EVT": var99, "ES_99_EVT": es99,
        "Turnover_daily": result["turnover"].mean(), "Rank_IC_momentum": mean_rank_ic,
        "Hit_ratio": hit_ratio, "Alpha_ann": coef_table.loc["alpha", "coef"] * 252,
    }
    for k, v in dashboard.items():
        print(f"   {k}: {v:.4f}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    result["equity"].plot(ax=axes[0, 0], title="Portfolio: cumulative return (net)")
    (result["equity"] / result["equity"].cummax() - 1).plot(ax=axes[0, 1], title="Drawdown", color="crimson")
    named_states.iloc[-500:].map({"bull": 0, "sideways": 1, "bear": 2, "crash": 3}).plot(
        ax=axes[1, 0], title="HMM regime over time (0=bull,1=sideways,2=bear,3=crash)", drawstyle="steps-post")
    axes[1, 1].hist(losses.dropna(), bins=60, alpha=0.6, label="Historical losses")
    axes[1, 1].axvline(var99, color="red", linestyle="--", label=f"EVT VaR99={var99:.3f}")
    axes[1, 1].set_title("Loss distribution + EVT-based VaR")
    axes[1, 1].legend()
    plt.tight_layout()
    fig.savefig(f"{output_dir}/qrp_dashboard.png", dpi=130)
    plt.close(fig)
    print(f"\n[Chart] Dashboard figure saved: {output_dir}/qrp_dashboard.png")

    return dashboard


if __name__ == "__main__":
    import os
    out_dir = os.environ.get("QRP_OUTPUT_DIR", ".")
    os.makedirs(out_dir, exist_ok=True)
    summary = run_quant_research_platform(out_dir)
    print("\n" + "=" * 90)
    print("DONE. Quant Research Platform ran end-to-end on synthetic data.")
    print("=" * 90)
