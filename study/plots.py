"""Vector and high-resolution figures for the manuscript."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .prepare import SITE_CODES


def figures(folder, counts, metrics, curves, xai, pred):
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'pdf.fonttype':42, 'axes.titlelocation':'left'})
    palette = ['#165983','#e98a3b','#248b78','#944f82','#57589b','#986334','#b13852','#507924', '#976612', '#577695', '#b43384', '#364245']

    def save(name):
        fig = plt.gcf()
        fig.tight_layout()
        for ext in ('pdf','png'):
            fig.savefig(folder/f'{name}.{ext}', dpi=350, bbox_inches='tight')
        plt.close(fig)

    n = counts.pivot(index='site', columns='label', values='retained').fillna(0)
    n.index = n.index.map(SITE_CODES)
    n.columns = ['Control','ADHD']
    n.plot.barh(stacked=True, color=palette[:2], figsize=(6,3.8))
    plt.xlabel('Participants after graph preparation')
    plt.ylabel('')
    save('01_cohort')
    for col, title, filename in [('balanced_accuracy','Balanced accuracy','02_accuracy'),
                                 ('auc','ROC AUC','03_auc')]:
        pivot = metrics[col].unstack()
        pivot.columns = [SITE_CODES[s] for s in pivot.columns]
        pivot['Mean'] = pivot.mean(axis=1)
        fig, ax = plt.subplots(figsize=(8,6))
        ax.imshow(pivot, cmap='RdBu', vmin=.2, vmax=.8, aspect='auto')
        ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=25, ha='right')
        ax.set_yticks(range(len(pivot)), pivot.index)
        for (i,j), val in np.ndenumerate(pivot.to_numpy()):
            ax.text(j,i,f'{val:.3f}', ha='center', va='center',
                    color='white' if abs(val-.5)>.19 else '#182333')
        ax.set_title(title+' by held-out site')
        save(filename)
    fig, ax = plt.subplots(figsize=(7.6,4.2))
    ax.plot([0,1],[0,1], '--',color='.65')
    roc = curves.groupby(['model','site','fpr']).recall.mean().groupby(['model','fpr']).mean()
    for color, (model, values) in zip(palette, roc.groupby(level=0)):
        ax.plot(values.index.get_level_values(1), values.values, label=model, color=color)
    ax.set(xlabel='False positive rate', ylabel='True positive rate', title='Site-averaged ROC curves')
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1,1))
    save('04_roc')
    fig, axes = plt.subplots(1,2,figsize=(10,4.3))
    for ax, col, title in zip(axes,['rho','jaccard'],['Spearman correlation','Top 10% Jaccard index']):
        xai[col].unstack(0).rename(index=SITE_CODES).plot.bar(ax=ax,color=palette[:6],rot=35,legend=False)
        ax.set(title=title,xlabel='')
    axes[0].legend(frameon=False,fontsize=8, loc='upper center', bbox_to_anchor=(1.03,-.33), ncol=3)
    save('05_seed_repeatability')
    paired = xai.loc['Paired'].rename(index=SITE_CODES)
    ax = paired[['top_shift','matched_shift']].plot.bar(figsize=(6,3.5),color=palette[:2],rot=25)
    ax.legend(['Highest IG','Magnitude-matched random'],frameon=False)
    ax.set(xlabel='',ylabel='Mean absolute probability change')
    save('06_perturbation')
    edges = pd.read_csv(folder/'edge_ranking.csv').head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6,4))
    names = (edges.roi_a+' / '+edges.roi_b).str.replace('Mean_', '',regex=False)
    ax.barh(names, edges.relative_ig*100, color=palette[2])
    ax.set(xlabel='Relative absolute integrated gradients (%)',ylabel='CC200 label pair')
    save('07_edge_importance')
    p = pred[pred.model=='Paired'].groupby(['site','subject','label'],as_index=False).score.mean()
    fig, ax = plt.subplots(figsize=(6.4,3.6))
    for j,(site, part) in enumerate(p.groupby('site')):
        for label in (0,1):
            box = ax.boxplot(part.loc[part.label==label,'score'],positions=[j+.18*(2*label-1)],
                             widths=.30,patch_artist=True,showfliers=False)
            box['boxes'][0].set_facecolor(palette[label])
    ax.axhline(.5,ls='--',color='.5')
    ax.set_xticks(range(p.site.nunique()),[SITE_CODES[s] for s in sorted(p.site.unique())],rotation=20)
    ax.set_ylabel('Paired model score, mean across seeds')
    ax.legend([matplotlib.patches.Patch(color=c) for c in palette[:2]],['Control','ADHD'],frameon=False)
    save('08_scores')
    effects = pd.read_csv(folder/'threshold_effect.csv', index_col=0)
    ax = effects[['fixed_ba','tuned_ba']].plot.barh(figsize=(7,5),color=palette[:2])
    ax.legend(['Fixed 0.50','Nested selection'],frameon=False,loc='lower right')
    ax.set(xlabel='Mean balanced accuracy', ylabel='')
    save('09_thresholds')
    means = xai.groupby(level=0).mean()
    ax = means[['rho','random_model_rho','half_rho']].plot.barh(figsize=(7,4),color=palette[:3])
    ax.legend(['Between seeds','Random initialization','Between halves'],
              frameon=False,loc='lower left',bbox_to_anchor=(0,1),ncol=3,fontsize=8)
    ax.set(xlabel='Mean Spearman correlation',ylabel='')
    save('10_attribution_controls')
    deltas = metrics.loc['Paired','balanced_accuracy']
    delta = pd.DataFrame({name:100*(deltas-metrics.loc[name,'balanced_accuracy'])
                          for name in ['Zero','Shuffled']}).rename(index=SITE_CODES)
    ax = delta.plot.barh(figsize=(6,3.8), color=palette[:2])
    ax.axvline(0,color='black',lw=.8)
    ax.set(xlabel='Paired minus comparator (percentage points)',ylabel='')
    save('11_site_contrasts')
