"""Cross-fitted threshold selection with equal weight per development site."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from .connectivity import coordinates, UPPER
from .fit import weights


def static_scores(features, train, held, y, site):
    raw, corr = features
    idx = np.r_[train, held]
    n = len(train)
    w = weights(site[train], y[train])
    outputs = {}
    for kind in ('raw', 'shrink', 'tangent'):
        if kind == 'raw':
            x = raw[idx]
        elif kind == 'shrink':
            x = np.arctanh(np.clip(corr[idx][:, UPPER[0], UPPER[1]], -.999, .999))
        else:
            x = coordinates(corr, train, idx)
        x = StandardScaler().fit(x[:n]).transform(x)
        models = {'Logistic' if kind == 'raw' else kind.title()+'LR':
                  LogisticRegression(C=.001, solver='liblinear', max_iter=2000, random_state=2026)}
        if kind == 'raw':
            models['RBF-SVM'] = SVC(C=2, gamma='scale')
            models['ExtraTrees'] = ExtraTreesClassifier(n_estimators=400, min_samples_leaf=4,
                                                         random_state=2026, n_jobs=4)
        for name, model in models.items():
            model.fit(x[:n], y[train], sample_weight=w)
            outputs[name] = (expit(model.decision_function(x[n:])) if name == 'RBF-SVM'
                             else model.predict_proba(x[n:])[:, 1])
    return pd.DataFrame(outputs, index=held)


def threshold(scores, labels, sites):
    grid = np.linspace(.2, .8, 61)
    correct = (scores[:, None] >= grid) == labels[:, None]
    cells = sites*2 + labels
    performance = np.mean([correct[cells == k].mean(0) for k in np.unique(cells)], axis=0)
    # Penalize unstable large departures from the default boundary.
    objective = performance - .10 * np.abs(grid-.5)
    candidates = np.flatnonzero(np.isclose(objective, objective.max(), atol=1e-10, rtol=0))
    k = candidates[np.argmin(np.abs(grid[candidates]-.5))]
    return float(grid[k]), float(performance[k])
