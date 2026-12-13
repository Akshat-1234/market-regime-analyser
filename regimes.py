"""Fit Gaussian market states and filter them without future prices."""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits


STATES = ("Lower volatility", "Higher volatility")
VOLATILITY_WINDOW = 20
REFIT_SESSIONS = 252
TRAINING_LIMIT = 3 * REFIT_SESSIONS
DEFAULT_SEEDS = (42, 7, 19)


def filter_probabilities(model, observations, previous, *, scores=None):
    """Update the last training posterior one new observation at a time."""
    variances = np.diagonal(model.covars_, axis1=1, axis2=2)
    residuals = observations[:, None, :] - model.means_
    log_likelihood = -0.5 * (np.log(2 * np.pi * variances) + residuals**2 / variances).sum(axis=2)
    probabilities = np.empty_like(log_likelihood)

    for row, likelihood in enumerate(log_likelihood):
        prior = previous @ model.transmat_
        log_weights = np.log(prior) + likelihood
        peak = log_weights.max()
        weights = np.exp(log_weights - peak)
        total = weights.sum()
        previous = weights / total
        if scores is not None:
            scores[row] = peak + np.log(total)
        probabilities[row] = previous
    return probabilities


def classify_history(
    close: pd.Series, states=STATES, seeds=DEFAULT_SEEDS, *, track_seeds=False, features=None, pca_components=None
) -> tuple[pd.DataFrame, pd.Series]:
    """Return walk-forward state labels and the final model's next-session probabilities."""
    close = close.dropna().sort_index()
    close = close[~close.index.duplicated(keep="last")]
    minimum_prices = VOLATILITY_WINDOW + REFIT_SESSIONS + 1
    if len(close) < minimum_prices:
        raise ValueError(f"The HMM needs at least {minimum_prices} daily prices. This ticker has {len(close)}.")
    if not np.isfinite(close).all() or close.le(0).any():
        raise ValueError("The HMM needs finite, positive closing prices to calculate returns.")

    log_returns = np.log(close).diff()
    volatility = log_returns.rolling(VOLATILITY_WINDOW).std()
    if features is None:
        features = pd.concat([log_returns, volatility], axis=1).dropna()
    if (len(features) <= REFIT_SESSIONS or not features.index.is_unique
            or not features.index.is_monotonic_increasing or not features.index.isin(close.index).all()
            or features.shape[1] < 2 or not np.isfinite(features.to_numpy()).all()):
        raise ValueError("Expected at least 253 aligned feature rows with return and volatility first.")
    values = features.to_numpy()
    classified_blocks = []

    for start in range(REFIT_SESSIONS, len(features), REFIT_SESSIONS):
        end = start + REFIT_SESSIONS
        train = values[max(0, start - TRAINING_LIMIT):start]
        center, scale = train.mean(axis=0), train.std(axis=0)
        if (scale < 1e-12).any():
            raise ValueError("The HMM needs variation in daily returns and volatility to fit market regimes.")

        scaled_train = (train - center) / scale
        test = (values[start:end] - center) / scale
        pca = None
        if pca_components is not None:
            pca = PCA(n_components=pca_components, svd_solver="full").fit(scaled_train)
            scaled_train = pca.transform(scaled_train)
            test = pca.transform(test)
        with threadpool_limits(limits=1):
            fits = [
                GaussianHMM(
                    n_components=len(states), covariance_type="diag", n_iter=100,
                    random_state=seed, implementation="scaling", transmat_prior=1.1,
                ).fit(scaled_train)
                for seed in seeds
            ]
            model = max(fits, key=lambda fit: fit.score(scaled_train))
        scores = np.empty(len(test))
        # The smoothed terminal posterior equals the filtered posterior at the end of training.
        training_posteriors = model.predict_proba(scaled_train)
        filtered = filter_probabilities(model, test, training_posteriors[-1], scores=scores)

        # State IDs are arbitrary, so relabel each fit by its mean of the volatility feature.
        means = model.means_ if pca is None else pca.inverse_transform(model.means_)
        order = np.argsort(means[:, 1], kind="stable")
        ranked = filtered[:, order]
        next_probs = (filtered @ model.transmat_)[:, order].clip(0, 1)
        block = pd.DataFrame(
            np.column_stack([ranked, next_probs]),
            columns=[*states, *(f"Next {state}" for state in states)],
            index=features.index[start:end],
        )
        block["State"] = np.asarray(states)[ranked.argmax(axis=1)]
        block["Regime probability"] = ranked.max(axis=1)
        if pca is None:
            block["Log score"] = scores - np.log(scale).sum()
        else:
            block["PCA explained variance"] = pca.explained_variance_ratio_.sum()
        block["Fit start"] = block.index[0]
        block["Volatility baseline"] = np.where(
            values[start:end, 1] > np.median(train[:, 1]), STATES[1], STATES[0]
        )
        if track_seeds:
            for seed, fit in zip(seeds, fits, strict=True):
                if fit is model:
                    block[f"State seed {seed}"] = block["State"]
                else:
                    seed_means = fit.means_ if pca is None else pca.inverse_transform(fit.means_)
                    seed_order = np.argsort(seed_means[:, 1], kind="stable")
                    filtered_fit = filter_probabilities(fit, test, fit.predict_proba(scaled_train)[-1])
                    block[f"State seed {seed}"] = np.asarray(states)[filtered_fit[:, seed_order].argmax(axis=1)]
        classified_blocks.append(block)

    history = close.rename("Close").to_frame()
    history["50-day average"] = close.rolling(50).mean()
    history["20-day volatility"] = volatility
    history["63-session return"] = close.pct_change(63)
    trend = history["63-session return"]
    history["Trend"] = np.select([trend > .02, trend < -.02], ["Uptrend", "Downtrend"], default="Sideways")
    forecast = pd.Series(next_probs[-1], index=states)
    history = history.join(pd.concat(classified_blocks), how="inner")
    likelihoods = list(model.monitor_.history)
    training_counts = np.bincount(training_posteriors[:, order].argmax(axis=1), minlength=len(states))
    history.attrs["fit"] = {
        "training_start": features.index[max(0, start - TRAINING_LIMIT)].isoformat(),
        "training_end": features.index[start - 1].isoformat(),
        "training_sessions": len(scaled_train),
        "training_counts": training_counts.tolist(),
        "last_change": likelihoods[-1] - likelihoods[-2] if len(likelihoods) > 1 else None,
        "tolerance": model.tol,
        "iterations": model.monitor_.iter,
        "transitions": model.transmat_[np.ix_(order, order)].tolist(),
    }
    return history, forecast
