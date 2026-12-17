"""Nested multi-view kernel ridge for small, heterogeneous acquisition sites."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize

from study.connectivity import UPPER
from study.fit import weights
from study.validation import threshold


MIXES = {
    'static': (.65, .25, .10),
    'balanced': (.40, .35, .25),
    'dynamic': (.20, .40, .40),
}
RIDGE = (1., .1, 10.)


def views(graphs, static):
    """No population statistics are estimated here."""
    mean = np.empty_like(static)
    spread = np.empty_like(static)
    for i, subject in enumerate(graphs):
        edges = subject[..., UPPER[0], UPPER[1]].reshape(-1, static.shape[1])
        mean[i] = edges.mean(0)
        spread[i] = edges.std(0)
    return static, mean, spread


def candidates(features, fit, held, y, site):
    """Only training inputs determine the kernel parameters and ridge solution."""
    assert not np.intersect1d(site[fit], site[held]).size
    n = len(fit)
    indices = np.r_[fit, held]
    parts = []
    for view in features:
        x = view[indices].astype(np.float64)
        x -= x.mean(1, keepdims=True)
        z = StandardScaler().fit(x[:n]).transform(x)
        z = normalize(np.clip(z, -5., 5.))
        parts.append(z @ z[:n].T)
    penalty = np.diag(1 / weights(site[fit], y[fit]))
    target = 2.*y[fit]-1.
    scores = {}
    for name, mix in MIXES.items():
        kernel = sum(a*k for a, k in zip(mix, parts))
        for ridge in RIDGE:
            beta = solve(kernel[:n] + ridge*penalty, target, assume_a='pos')
            scores[f'{name}-{ridge:g}'] = expit(2*(kernel[n:] @ beta))
    frame = pd.DataFrame(scores, index=held)
    if not np.isfinite(frame.to_numpy()).all():
        raise FloatingPointError('Nonfinite kernel scores')
    return frame


def select(oof, dev):
    """Use mean within-site AUC. The first grid entry wins exact ties."""
    aucs = {}
    for col in oof:
        aucs[col] = np.mean([roc_auc_score(g.label, oof.loc[g.index, col])
                             for _, g in dev.groupby('site')])
    return max(aucs, key=aucs.get), aucs


def extend(meta, graphs, static, eligible, base, original, seeds):
    site = meta.site.to_numpy(int)
    y = meta.label.to_numpy(int)
    valid = np.isin(site, eligible)
    features = views(graphs, static)
    cache, params, audit, rows = {}, [], [], []
    for pair in combinations(sorted(eligible), 2):
        test = np.isin(site, pair)
        cache[pair] = candidates(features, np.flatnonzero(valid & ~test),
                                 np.flatnonzero(test), y, site)
    for outer in eligible:
        train = np.flatnonzero(valid & (site != outer))
        test = np.flatnonzero(site == outer)
        inner = []
        paired = {s: [] for s in seeds}
        for val in eligible:
            if val == outer:
                continue
            pair = tuple(sorted((outer, val)))
            idx = np.flatnonzero(site == val)
            inner.append(cache[pair].loc[idx])
            folder = base / f'exclude_{pair[0]}_{pair[1]}'
            for seed in seeds:
                scores = pd.read_csv(folder/f'Paired_{seed}'/'scores.csv', index_col=0)
                paired[seed].append(scores.loc[idx, 'score'])
        oof = pd.concat(inner, verify_integrity=True).sort_index()
        if not np.array_equal(oof.index, train):
            raise ValueError('Incomplete kernel development predictions')
        dev = meta.loc[train]
        best, aucs = select(oof, dev)
        params.extend((outer, name, auc, name == best) for name, auc in aucs.items())
        print(f'Site {outer} | MultiKernel {best}', flush=True)
        held = candidates(features, train, test, y, site)[best]
        subjects = meta.loc[test, ['subject','site','label']]
        models = [('MultiKernel', 0, oof[best], held)]
        for seed in seeds:
            g = original[(original.site == outer) & (original.model == 'Paired') &
                         (original.seed == seed)].set_index('subject')
            p = g.loc[subjects.subject.tolist(), 'score'].to_numpy()
            inner_p = pd.concat(paired[seed], verify_integrity=True).loc[train]
            models.append(('KernelGraph', seed, .5*(oof[best]+inner_p), .5*(held+p)))
        for name, seed, selection, scores in models:
            cut, ba = threshold(selection.to_numpy(), y[train], site[train])
            audit.append((outer, name, seed, len(train), cut, ba))
            rows.append(subjects.assign(model=name, seed=seed, score=scores,
                                        threshold=cut, decision=(scores >= cut).astype(int)))
    search = pd.DataFrame(params, columns=['site','candidate','inner_macro_auc','selected'])
    return pd.concat(rows, ignore_index=True), audit, search


def check_kernel():
    """Check view dimensions, training isolation and grid selection before GPU fits."""
    rng = np.random.default_rng(2026)
    y = np.tile([0, 1], 6)
    sites = np.repeat([1, 3, 5], 4)
    graphs = rng.normal(size=(12, 2, 3, 190, 190)).astype(np.float32)
    raw = rng.normal(size=(12, len(UPPER[0]))).astype(np.float32)
    features = views(graphs, raw)
    train, held = np.arange(8), np.arange(8, 12)
    a = candidates(features, train, held, y, sites)
    alternate = y.copy()
    alternate[held] = 1 - y[held]
    b = candidates(features, train, held, alternate, sites)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy())
    best, scores = select(a, pd.DataFrame({'label':y[held], 'site':sites[held]}, index=held))
    if best not in a or len(scores) != 9:
        raise ValueError('Kernel candidate check failed')
    print('Synthetic kernel checks passed.', flush=True)
