"""Aggregate seeds within site before computing equal-site summaries."""
from itertools import combinations, product
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from .explain import similarity, I, J
from .plots import figures

METRICS = ['balanced_accuracy', 'auc', 'sensitivity', 'specificity']
EXPLAIN = ['rho', 'jaccard', 'top_shift', 'matched_shift', 'shift_gap',
           'random_model_rho', 'entropy', 'ig_abs_error', 'half_rho', 'half_jaccard',
           'ig_pass', 'ig_steps', 'null_error', 'null_pass']


def report(pred, maps, paper, prep, seeds, variants, sites):
    rows, curves, agreement, ranking = [], [], [], []
    grid = np.linspace(0, 1, 201)
    if pred.duplicated(['model','subject','seed']).any():
        raise ValueError('Repeated predictions')
    for (model, site, seed), g in pred.groupby(['model','site','seed']):
        ref = pred[(pred.model == 'Paired') & (pred.seed == seeds[0]) & (pred.site == site)]
        if dict(zip(g.subject, g.label)) != dict(zip(ref.subject, ref.label)):
            raise ValueError('Model cohort mismatch')
        tn, fp, fn, tp = confusion_matrix(g.label, g.decision, labels=[0,1]).ravel()
        tpr, tnr = tp/(tp+fn), tn/(tn+fp)
        fixed = (g.score >= .5).astype(int)
        fixed_ba = (fixed[g.label == 1].mean()+1-fixed[g.label == 0].mean())/2
        rows.append(dict(fixed_ba=fixed_ba, threshold=g.threshold.iloc[0], model=model, site=site, seed=seed, n=len(g), tn=tn, fp=fp, fn=fn, tp=tp,
                         balanced_accuracy=(tpr+tnr)/2, auc=roc_auc_score(g.label, g.score),
                         sensitivity=tpr, specificity=tnr, positive_fraction=g.decision.mean()))
        fpr, recall, _ = roc_curve(g.label, g.score)
        curves.append(pd.DataFrame(dict(model=model, site=site, fpr=grid,
                                        recall=np.interp(grid, fpr, recall))))
    raw = pd.DataFrame(rows)
    raw.to_csv(paper/'fold_metrics.csv', index=False)
    bysite = raw.groupby(['model','site'])[METRICS + ['positive_fraction','fixed_ba']].mean()
    bysite.to_csv(paper/'site_metrics.csv')
    summary = bysite.groupby(level=0)[METRICS].mean()
    summary.to_csv(paper/'model_summary.csv')
    fixed = raw.groupby(['model','site']).fixed_ba.mean().groupby(level=0).mean()
    pd.DataFrame({'fixed_ba':fixed,'tuned_ba':summary.balanced_accuracy,
                  'difference':summary.balanced_accuracy-fixed}).to_csv(paper/'threshold_effect.csv')
    raw.groupby(['model','site'])[METRICS].std().to_csv(paper/'seed_sd.csv')
    print(summary.round(4), flush=True)
    labels = json.loads((prep/'provenance.json').read_text())['roi_order']
    for site in sites:
        for name in variants:
            arrays = [np.load(maps[site,name,s], mmap_mode='r') for s in seeds]
            for a,b in combinations(arrays,2):
                agreement.extend((name,site,*similarity(u,v)) for u,v in zip(a,b))
            if name == 'Paired':
                mean = np.mean([a.mean(0) for a in arrays], axis=0)
                ranking.append(mean / max(float(mean.sum()), 1e-20))
    repeat = pd.DataFrame(agreement, columns=['model','site','rho','jaccard'])
    grouped = pred[pred.model.isin(variants)].groupby(['model','site'])
    xai = repeat.groupby(['model','site']).mean().join(grouped[EXPLAIN[2:]].mean())
    xai['rho_minus_random'] = xai.rho - xai.random_model_rho
    xai.to_csv(paper/'site_xai.csv')
    xai.groupby(level=0).mean().to_csv(paper/'xai_summary.csv')
    pd.DataFrame({'roi_a':np.array(labels)[I], 'roi_b':np.array(labels)[J],
                  'relative_ig':np.mean(ranking,axis=0)}).sort_values(
                      'relative_ig',ascending=False).to_csv(paper/'edge_ranking.csv',index=False)
    contrasts = []
    rng = np.random.default_rng(2026)
    for table, metrics in [(bysite, METRICS + ['fixed_ba']), (xai, ['rho','jaccard','shift_gap','half_rho','rho_minus_random'])]:
        models = table.index.get_level_values(0).unique()
        comparisons = [('Paired', other) for other in models if other != 'Paired']
        comparisons.append(('GT-Paired', 'GraphTransformer'))
        for target, other in comparisons:
            for metric in metrics:
                d = (table.loc[target,metric] - table.loc[other,metric]).dropna().to_numpy()
                if not len(d):
                    continue
                draws = rng.choice(d, (10000, len(d))).mean(1)
                signs = np.array(list(product([-1,1],repeat=len(d))))
                p = (np.abs((signs*d).mean(1)) >= abs(d.mean())-1e-12).mean()
                contrasts.append(dict(target=target, reference=other, metric=metric, sites=len(d),
                                      target_minus_reference=d.mean(), lower=np.quantile(draws,.025),
                                      upper=np.quantile(draws,.975), exploratory_sign_flip=p))
    pd.DataFrame(contrasts).to_csv(paper/'contrasts.csv',index=False)
    counts = pd.read_csv(prep/'site_counts.csv')
    counts['evaluated'] = counts.site.isin(sites)
    counts.to_csv(paper/'site_counts.csv',index=False)
    pd.read_csv(prep/'exclusions.csv').groupby(['site','reason'],dropna=False).size().rename(
        'n').reset_index().to_csv(paper/'exclusions_by_site.csv',index=False)
    pd.read_csv(prep/'durations.csv').groupby('site').frames.describe().to_csv(paper/'duration_audit.csv')
    with (paper/'tables.tex').open('w') as stream:
        for table in (summary, xai.groupby(level=0).mean()[['rho','jaccard','shift_gap','random_model_rho']]):
            stream.write(r'\begin{tabular}{lrrrr}\hline'+'\n')
            stream.write('Model & '+' & '.join(table.columns).replace('_',r'\_')+r'\\\hline'+'\n')
            for name, row in table.iterrows():
                stream.write(name+' & '+' & '.join(f'{v:.5f}' for v in row)+r'\\'+'\n')
            stream.write(r'\hline\end{tabular}'+'\n\n')
    figures(paper, counts, bysite, pd.concat(curves), xai, pred)
