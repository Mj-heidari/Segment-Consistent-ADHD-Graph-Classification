"""All-model ROC panels and an audit of training-site model selection."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from study.prepare import SITE_CODES


def save(fig, folder, name):
    fig.tight_layout()
    for ext in ('pdf','png'):
        fig.savefig(folder/f'{name}.{ext}', dpi=350, bbox_inches='tight')
    plt.close(fig)


def update_figures(pred, search, folder):
    grid = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, 2, figsize=(10,5.8))
    groups = [['Logistic','RBF-SVM','ExtraTrees','ShrinkLR','TangentLR','MultiKernel','Ensemble'],
              ['Zero','Shuffled','Paired','GraphTransformer','GT-Paired','BrainPool','KernelGraph']]
    assert set(sum(groups, [])) == set(pred.model)
    for ax, names, title in zip(axes, groups, ['Connectivity and ensemble','Neural and hybrid']):
        ax.plot([0,1],[0,1], '--',color='.65')
        for name in names:
            curves = []
            for _, g in pred.loc[pred.model == name].groupby(['site','seed']):
                x, y, _ = roc_curve(g.label, g.score)
                curves.append(np.interp(grid, x, y))
            ax.plot(grid,np.mean(curves,0),label=name,lw=1.6)
        ax.set(xlabel='False positive rate', ylabel='True positive rate', title=title)
        ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5,-.14),ncol=2,fontsize=8)
    save(fig, folder, '04_roc')
    table = search.pivot(index='candidate',columns='site',values='inner_macro_auc')
    fig, ax = plt.subplots(figsize=(7,5))
    ax.imshow(table,cmap='RdBu',aspect='auto',vmin=.35,vmax=.65)
    ax.set_xticks(range(len(table.columns)),[SITE_CODES[s] for s in table.columns])
    ax.set_yticks(range(len(table)),table.index)
    winners = search[search.selected].set_index('site').candidate
    for (i,j), v in np.ndenumerate(table.to_numpy()):
        star = '*' if winners.loc[table.columns[j]] == table.index[i] else ''
        ax.text(j,i,f'{v:.3f}{star}',ha='center',va='center',
                color='white' if abs(v-.5)>.10 else 'black')
    ax.set(title='Development-site AUC (* selected)',xlabel='Excluded outer site')
    save(fig,folder,'12_kernel_selection')
