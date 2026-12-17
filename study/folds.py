"""Cache by excluded sites so reciprocal inner folds share a fitted model."""
import numpy as np
import pandas as pd
import torch

from .explain import forward, evaluate
from .fit import train, ARCH
from .validation import static_scores, threshold


@torch.no_grad()
def predict(model, graphs, ids, device):
    return np.concatenate([
        forward(model, torch.as_tensor(graphs[ids[i:i+8]], device=device))[0].sigmoid().cpu().numpy()
        for i in range(0, len(ids), 8)])


def excluded_scores(excluded, eligible, data, out, settings):
    graphs, features, meta = data
    sites = meta.site.to_numpy(int)
    y = meta.label.to_numpy(int)
    valid = np.isin(sites, eligible)
    held = np.flatnonzero(np.isin(sites, excluded))
    fit = np.flatnonzero(valid & ~np.isin(sites, excluded))
    assert not set(sites[fit]).intersection(sites[held])
    fold = out / ('exclude_' + '_'.join(map(str, sorted(excluded))))
    fold.mkdir(exist_ok=True)
    print(f'{fold.name}  train={len(fit)}  held={len(held)}', flush=True)
    cache = fold/'static.csv'
    if not cache.exists():
        frame = static_scores(features, fit, held, y, sites)
        frame.to_csv(cache.with_suffix('.tmp'))
        cache.with_suffix('.tmp').replace(cache)
    frame = pd.read_csv(cache, index_col=0)
    if not np.array_equal(frame.index, held):
        raise ValueError(f'Invalid index in {cache}')
    result = {(name, 0): pd.DataFrame({'score': frame[name]}) for name in frame}
    maps = {}
    device = settings['device']
    for name in ARCH:
        for seed in settings['seeds']:
            dest = fold / f'{name}_{seed}'
            dest.mkdir(exist_ok=True)
            if not (dest/'complete').exists():
                print(dest.name, flush=True)
                path = dest/'weights.pt'
                if path.exists():
                    model = ARCH[name]().to(device)
                    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                    model.eval()
                else:
                    model, history = train(graphs, y, sites, fit, seed, name, settings['epochs'], device)
                    pd.DataFrame(history, columns=['epoch','bce','pair','alignment','scale']).to_csv(
                        dest/'history.csv', index=False)
                    torch.save(model.state_dict(), dest/'weights.tmp')
                    (dest/'weights.tmp').replace(path)
                if len(excluded) == 1:
                    rows, edges = evaluate(model, graphs, held, device, seed)
                    scores = pd.DataFrame(rows, index=held)
                    np.save(dest/'edges.npy', edges)
                else:
                    scores = pd.DataFrame({'score': predict(model, graphs, held, device)}, index=held)
                del model
                scores.to_csv(dest/'scores.csv')
                (dest/'complete').touch()
            scores = pd.read_csv(dest/'scores.csv', index_col=0)
            if not np.array_equal(scores.index, held):
                raise ValueError(f'Invalid row order in {dest}')
            result[name, seed] = scores
            if len(excluded) == 1:
                maps[excluded[0], name, seed] = dest/'edges.npy'
    for seed in settings['seeds']:
        members = [('ExtraTrees', 0), ('TangentLR', 0), ('Paired', seed)]
        result['Ensemble', seed] = pd.DataFrame({'score': sum(result[k].score for k in members)/3})
    if any(not np.isfinite(df.score).all() for df in result.values()):
        raise FloatingPointError(f'Nonfinite scores in {fold}')
    return result, maps


def validate(data, eligible, out, settings):
    meta = data[2]
    predictions, audit, maps = [], [], {}
    for site in eligible:
        inside = []
        for val in eligible:
            if val == site:
                continue
            scores, _ = excluded_scores([site, val], eligible, data, out, settings)
            ids = meta.index[meta.site == val]
            inside.append({k: df.loc[ids, 'score'] for k, df in scores.items()})
        cutoffs = {}
        for key in inside[0]:
            oof = pd.concat([part[key] for part in inside], verify_integrity=True)
            dev = meta.loc[oof.index]
            assert site not in set(dev.site)
            cut, ba = threshold(oof.to_numpy(), dev.label.to_numpy(int), dev.site.to_numpy(int))
            cutoffs[key] = cut
            audit.append((site, *key, len(dev), cut, ba))
        outer, paths = excluded_scores([site], eligible, data, out, settings)
        maps.update(paths)
        for key, scores in outer.items():
            frame = meta.loc[scores.index, ['subject','site','label']].join(scores)
            predictions.append(frame.assign(model=key[0], seed=key[1], threshold=cutoffs[key],
                                             decision=(frame.score >= cutoffs[key]).astype(int)))
    audit = pd.DataFrame(audit, columns=['site','model','seed','n_dev','threshold','inner_ba_at_selection'])
    return pd.concat(predictions, ignore_index=True), maps, audit
