"""Rebuild the tables and comparison figure from aggregate scores alone."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = ['choi2014','drichoutis2020','norway','chorus']
NAMES = ['Choi et al.','Drichoutis & Nayga','Norway','Bangladesh']
NETS = ['lines','ces','qrum','mix']
ARMS = NETS + ['rate','logit']
ARM = {'lines':'Lines','ces':'CES','qrum':'QRUM','mix':'Mix','rate':'Rate','logit':'Logit',
       'permuted':'Permuted','lr':'Logit','rf':'Forest'}
SEEDS = [42,314,2718]

def table(header, rows):
    def fmt(row):
        return '| ' + ' | '.join(map(str,row)) + ' |'
    return '\n'.join([fmt(header),fmt(['---'] + ['---:']*(len(header)-1)), *map(fmt,rows)])

def cols(keys):
    return [ARM[key] for key in keys]

def primary_chart(scores):
    ink, muted, paper = '#102e3b', '#415d69', '#FAF9F5'
    teal, red, rule = '#006C67','#AC442B','#d7dfdc'
    fig = plt.figure(figsize=(12,6.5),facecolor=paper)
    def label(x,y,s,size,color=ink,bold=False,**kw):
        fig.text(x,y,s,fontsize=size,color=color,fontweight='bold' if bold else 'normal',
                 va='center',**kw)
    label(.045,.93,'ECONOMICS   /   NANOTABPFN                                      02    •    HELD-OUT CHOICES',10,teal,True)
    label(.045,.842,'How well did the models predict real choices?',23,ink,True)
    label(.045,.764,'Mean log loss in nats across three seeds. Lower is better. The lowest score in each row is underlined.',12,muted)
    centers = np.linspace(.329,.900,6)
    for cx,arm in zip(centers,ARMS):
        label(cx,.66,ARM[arm],13,ink,True,ha='center')
    for i, (name,row) in enumerate(zip(NAMES,scores.to_numpy())):
        y = [.55,.445,.295,.19][i]
        label(.045,y,name,12,ink,True)
        for j,(cx,val) in enumerate(zip(centers,row)):
            winning = val==min(row)
            fig.add_artist(plt.Rectangle((cx-.049,y-.042),.098,.084,transform=fig.transFigure,
                           fc='#D6EDE7' if winning else '#F6DED3' if j==0 else '#E9EEEC',ec='none'))
            label(cx,y,f'{val:.4f}',12,teal if winning else red if j==0 else ink,winning,ha='center')
            if winning:
                fig.add_artist(plt.Line2D([cx-.027,cx+.027],[y-.027]*2,color=teal,lw=1.6,transform=fig.transFigure))
    for y in (.608,.373,.120):
        fig.add_artist(plt.Line2D([.045,.953],[y,y],color=rule,lw=1,transform=fig.transFigure))
    label(.045,.065,'Top two rows predict spending direction. Bottom two predict declining both offers. Rate is smoothed context prevalence.',10.4,muted)
    fig.savefig('reports/comparison.png',dpi=160,facecolor=paper)
    plt.close(fig)

def price_chart(perm):
    from matplotlib.colors import LinearSegmentedColormap
    grid=pd.read_csv('results/fee_grid.csv')
    assert len(grid)==64
    ink, muted, paper = '#102e3b','#415d69','#FAF9F5'
    cmap=LinearSegmentedColormap.from_list('fees',['#eef6f1','#9ce7cc','#006c67','#103743'])
    fig = plt.figure(figsize=(11,8.7),facecolor=paper)
    def label(x,y,text,size,color=ink,bold=False,ha='left'):
        fig.text(x,y,text,fontsize=size,color=color,fontweight='bold' if bold else 'normal',va='center',ha=ha)
    label(.054,.952,'ECONOMICS   /   NANOTABPFN                                     01    •    EXPLORATORY TEST',10,'#006C67',True)
    label(.054,.886,'When do people decline both offers?',23,ink,True)
    label(.054,.832,'Predicted opt-out probability at every pair of fees. Darker cells show higher probabilities.',12,muted)
    for j,arm in enumerate(['qrum','permuted']):
        x=.212+.396*j
        label(x+.164,.758,'Quasilinear training' if not j else 'Shuffled training labels',13,ink,True,'center')
        for i,name in enumerate(DATA[2:]):
            y=.486-.327*i
            sel=(grid.dataset==name)&(grid.arm==arm)
            tab=grid[sel].pivot(index='fee_1',columns='fee_2',values='probability')
            prob=tab.to_numpy()
            expected=perm[(perm.dataset==name)&(perm.arm==arm)].corner_change.mean()
            assert abs(prob[-1,-1]-prob[0,0]-expected)<1e-6
            ax=fig.add_axes([x,y,.328,.233])
            ax.imshow(prob,cmap=cmap,aspect='auto',vmin=0,vmax=.50,origin='lower')
            ticks=tab.index//1000 if i==0 else tab.index
            ax.set_xticks(range(4),ticks)
            ax.set_yticks(range(4),ticks)
            ax.tick_params(length=0,pad=7,labelsize=10,colors=muted)
            for border in ax.spines.values():
                border.set_visible(False)
            for edge in [.5,1.5,2.5]:
                ax.axhline(edge,color=paper,lw=2)
                ax.axvline(edge,color=paper,lw=2)
            for (r,c),v in np.ndenumerate(prob):
                ax.text(c,r,f'{v:.1%}',fontsize=11,ha='center',va='center',
                        color='white' if v>.244 else ink,fontweight='bold' if r==c else 'normal')
            if j==0:
                label(.045,y+.131,NAMES[i+2],12,ink,True)
                label(.045,y+.094,'NOK 1,000s' if not i else 'BDT',10,muted)
    label(.045,.069,'Rows show offer 1 and columns show offer 2. Both fees rise toward the top right. Each cell averages',10.6,muted)
    label(.045,.040,'25 contexts and 3 seeds. Some fee pairs are hypothetical. The cells show model forecasts.',10.6,muted)
    fig.savefig('reports/fees.png',dpi=160,facecolor=paper)
    plt.close(fig)

def run():
    real, ctl, perm, ratio, splits = (pd.read_csv(f'results/{f}.csv')
                                    for f in ('real','controls','placebo','ratio','splits'))
    assert [len(t) for t in (real,ctl,perm,ratio,splits)] == [196,84,12,6,680]
    for t, keys in ((real,['dataset','condition','support']),(ctl,['task']),(splits,['dataset','split'])):
        assert not t.duplicated(keys+['arm','seed']).any()
        for _,group in t.groupby(keys):
            assert len(group)==(17 if t is splits else 14)
            for a in (NETS+['permuted'] if t is splits else NETS):
                assert set(group[group.arm==a].seed)==set(SEEDS)
    main = real[real.condition=='main']
    assert main.groupby('dataset').queries.first().sum()==38575
    assert main.groupby('dataset').people.first().sum()==2904
    agg = main.groupby(['dataset','arm']).mean(numeric_only=True)
    loss = agg.nll.unstack().loc[DATA,ARMS]
    primary_chart(loss)
    price_chart(perm)
    bits = ['# Results on held-out choices',
            'All scores use final checkpoints. Differences below are descriptive. Lower log loss, Brier score and calibration error are better. Percentages are displayed to one or two decimal places. See the [comparison plan](../PROTOCOL.md) for the decision rule.',
            '## Primary log loss in nats',
            table(['Study',*cols(ARMS)],[[n,*[f'{x:.4f}' for x in row]] for n,row in zip(NAMES,loss.values)]),
            'Rate adds half a positive and half a negative to the observed counts. Logit uses context-standardized features, an unpenalized intercept and L2 penalty with C = 1. It uses the rate for single-class contexts.',
            '## Paired differences from Lines',
            'Negative values favor the alternative. Each difference uses the same seed, contexts and questions. The three seeds vary the training randomness. They share all evaluation splits.']
    rows = []
    for d,n in zip(DATA,NAMES):
        pair = main[main.dataset==d].pivot_table(values='nll',columns='arm',index='seed').loc[SEEDS]
        for arm in (('ces' if d in DATA[:2] else 'qrum'),'mix'):
            delta = pair[arm]-pair.lines
            rows.append([n,ARM[arm],*[f'{v:+.4f}' for v in [*delta,delta.mean()]]])
    bits.append(table(['Study','Model',*SEEDS,'Mean'],rows))
    bits.extend(['## Accuracy and calibration',
                 'ECE groups predictions into ten bins of width 0.1. It weights each absolute gap between mean probability and observed frequency by its bin share. In the surveys, all five draws enter each seed’s ECE. A high share of correct classifications can reflect a low event rate.'])
    rows = []
    for d,n in zip(DATA,NAMES):
        for a in ARMS:
            r = agg.loc[d,a]
            rows.append([n,ARM[a],f'{r.brier:.4f}',f'{r.accuracy:.1%}',f'{r.mean_prob:.2%}',f'{r.event_rate:.2%}',f'{r.ece10:.4f}'])
    bits.append(table(['Study','Model','Brier','Accuracy','Forecast','Observed','ECE'],rows))
    bits.extend(['## Number of examples and shuffled context labels',
                 'Mean log loss by support size. The same query choices are scored throughout. Shuffling reassigns real labels within each main context and preserves its event count. The five-example budget task extrapolates below the pretraining minimum of ten.'])
    rows = []
    for d,n in zip(DATA,NAMES):
        part = real[real.dataset==d]
        for (condition, support),f in part.groupby(['condition','support'],sort=False):
            scores = f.groupby('arm').nll.mean().loc[ARMS]
            rows.append([n,support,condition,*[f'{x:.4f}' for x in scores]])
    bits.append(table(['Study','Rows','Condition',*cols(ARMS)], rows))
    bits.extend(['## Predictions under hypothetical price changes',
                 'For budgets, drift is the mean absolute change in probability when both normalized prices rise by a factor of exp(0.25) with context fixed. For surveys, report the fraction of 24 adjacent edges on which opt-out probability decreases and of nine elementary rectangles with negative increments. An increment is the sum at the high–high and low–low corners minus the other two. Both violation counts use a tolerance of 0.00001. A flat forecast passes all three checks.'])
    rows=[]
    for a in ARMS:
        f = agg.xs(a,level='arm').loc[DATA]
        rows.append([ARM[a],*[f'{v:.2%}' for v in [*f.scale_drift[:2], *f.decrease_rate[2:], *f.rectangle_rate[2:]]]])
    bits.append(table(['Model','Choi drift','D&N drift','Norway edges','Bangladesh edges','Norway rect.','Bangladesh rect.'],rows))
    bits.extend(['## Transfer beyond choice experiments',
                 'Forty stratified context labels per task. The first three are the course examples. The other tasks use only two features. Breast cancer and wine use the first two columns, wine compares classes 0 and 1, and digits compares 3 and 8 through mean brightness of the top and bottom halves. These fixed test splits measure narrow transfer. The control logistic regression follows the course and uses the original feature scales.'])
    rows=[]
    for task,f in ctl.groupby('task',sort=False):
        arms = NETS+['lr','rf']
        rows.append([task,int(f.n_query.iloc[0]),*[f'{x:.4f}' for x in f.groupby('arm').nll.mean().loc[arms]]])
    bits.append(table(['Task','Queries',*cols(arms)],rows))
    bits.extend(['## Exploratory checks added after seed 42',
                 'The [permutation experiment](PLACEBO.md) removes the price signal during QRUM training. The corner gap is the mean forecast at the highest pair of fees minus that at the lowest pair. The main QRUM rows are repeated here for comparison.'])
    rows=[]
    for d,n in zip(DATA[2:],NAMES[2:]):
        for a in ['qrum','permuted']:
            f = perm[(perm.dataset==d)&(perm.arm==a)].mean(numeric_only=True)
            if a=='qrum':
                assert np.isclose(f.nll,agg.loc[d,a].nll,atol=1e-7)
            rows.append([n,ARM[a],f'{f.nll:.4f}',f'{f.corner_change:+.2%}',f'{f.decrease_rate:.2%}',f'{f.rectangle_rate:.2%}'])
    bits.append(table(['Study','Training','Log loss','Corner gap','Edges','Rectangles'],rows))
    bits.append('For budgets, apply the same logistic regression to one standardized feature, log(p₁/p₂). This imposes the scale restriction exactly. Compare the original two-price regression and CES at ten observations.')
    rows=[]
    for d,n in zip(DATA[:2],NAMES[:2]):
        v=ratio[(ratio.dataset==d)&(ratio.support==10)].nll.item()
        rows.append([n,f'{v:.4f}',f'{loss.loc[d,"logit"]:.4f}',f'{loss.loc[d,"ces"]:.4f}'])
    bits.append(table(['Study','Ratio logit','Two-price logit','CES'],rows))
    bits.append('For surveys, redraw the five folds and five context samples per fold with 20 new split seeds (227–246). Average over the three training seeds first. Each reported range spans the minimum and maximum over these splits. The same respondents recur, so the ranges describe design sensitivity.')
    rows=[]
    for d,n in zip(DATA[2:],NAMES[2:]):
        f=splits[splits.dataset==d].groupby(['split','arm']).nll.mean().unstack()
        for a in ARMS+['permuted']:
            v=f[a]
            rows.append([n,ARM[a],f'{v.mean():.4f}',f'{v.min():.4f}',f'{v.max():.4f}',str(int((v<f.rate).sum())) if a!='rate' else '—',str(int((v<f.qrum).sum())) if a!='qrum' else '—'])
    bits.append(table(['Study','Model','Mean','Min','Max','Wins vs rate / 20','Wins vs QRUM / 20'],rows))
    bits.extend(['## Machine-readable results',
                 'Full precision is in [real](../results/real.csv), [controls](../results/controls.csv), [permutation](../results/placebo.csv), [ratio](../results/ratio.csv), [fee predictions](../results/fee_grid.csv) and [split sensitivity](../results/splits.csv). A blank seed denotes one deterministic reference. No personal observations appear in these tables.'])
    Path('reports/RESULTS.md').write_text('\n\n'.join(bits)+'\n')

if __name__ == '__main__':
    run()
