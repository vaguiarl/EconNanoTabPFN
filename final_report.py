"""Rebuild the final comparison from aggregate CSVs. No checkpoints or raw inputs required."""
from pathlib import Path

import numpy as np
import pandas as pd

from report import DATA, NAMES, SEEDS, ARM, table, plt

LABEL = {**ARM, 'adaptive': 'Revised', 'ratio': 'Ratio logit'}
STUDIES = dict(zip(DATA, NAMES))
PRIMARY = ['lines', 'ces', 'qrum', 'mix', 'adaptive', 'rate', 'logit']
REFERENCES = ['ratio', 'ratio', 'permuted', 'permuted']


def read(name, count):
    frame = pd.read_csv(f'results/{name}.csv')
    if len(frame) != count or ('nll' in frame and not np.isfinite(frame.nll).all()):
        raise ValueError(f'Incomplete scores in {name}')
    return frame


def chart(loss):
    navy, gray, paper, teal = '#102e3b', '#425e67', '#faf9f5', '#006c67'
    fig = plt.figure(figsize=(12, 6.3), facecolor=paper)

    def text(x, y, s, size=12, color=navy, bold=False, align='left'):
        fig.text(x, y, s, color=color, fontsize=size, fontweight='bold' if bold else 'normal',
                 va='center', ha=align)

    def box(x, y, w, h, c):
        fig.add_artist(plt.Rectangle((x, y), w, h, facecolor=c, edgecolor='none',
                                     transform=fig.transFigure))

    text(.045, .935, 'ECONOMICS    /    NANOTABPFN', 10, teal, True)
    text(.954, .935, 'FOUR CHOICE STUDIES     •     THREE SEEDS', 10, teal, True, 'right')
    headline = ('The revised mixture reduced log loss in all four studies'
                if (loss.adaptive < loss.mix).all() else 'How did the revised mixture affect log loss?')
    text(.045, .842, headline, 21, navy, True)
    text(.045, .765, 'Both mixtures use the same small transformer. Only the simulated training decisions changed.', 12, gray)
    centers = [.343, .459, .575]
    for x, model in zip(centers, ('Lines', 'Mix', 'Revised')):
        text(x, .657, model, 12, teal if model == 'Revised' else navy, True, 'center')
    text(.045, .657, 'Study', 12, navy, True)
    text(.684, .657, 'Reduction from Mix', 12, navy, True)
    for y in [.614, .391, .167]:
        box(.045, y, .91, .002, '#ced9d5')
    for y, (key, name) in zip([.557, .45, .33, .223], STUDIES.items()):
        text(.045, y, name, 12, navy, True)
        values = loss.loc[key, ['lines', 'mix', 'adaptive']]
        box(.522, y-.04, .106, .08, '#d8eee6')
        for j, value in enumerate(values):
            text(centers[j], y, f'{value:.4f}', 13, teal if j == 2 else navy, j == 2, 'center')
        reduction = 1 - values.adaptive / values.mix
        if reduction > 0:
            box(.684, y-.014, .19 * reduction / max(.30, (1-loss.adaptive/loss.mix).max()), .028, teal)
        text(.955, y, f'{reduction:.1%}', 12, teal, True, 'right')
    text(.045, .105, 'Mean log loss in nats. Lower is better. Top rows predict spending direction. Bottom rows predict opt-outs.', 11, gray)
    text(.045, .054, 'The revision used lessons from these studies. Results describe a follow-up on familiar data.', 10.5, gray)
    fig.savefig('reports/final.png', dpi=170, facecolor=paper)
    plt.close(fig)


def run():
    real = pd.concat([read('real', 196), read('adaptive', 42)])
    controls = pd.concat([read('controls', 84), read('adaptive_controls', 18)])
    redraw = pd.concat([read('splits', 680), read('adaptive_splits', 120)])
    grids = pd.concat([read('fee_grid', 64), read('adaptive_grid', 32)])
    perm = read('placebo', 12).query('arm == "permuted"')
    ratio = read('ratio', 6).query('support == 10').assign(arm='ratio')
    for df, keys in [(real, ['dataset', 'support', 'condition']), (redraw, ['dataset', 'split']),
                     (controls, ['task'])]:
        if df.duplicated(keys + ['arm', 'seed']).any():
            raise ValueError('Duplicate result')
        for _, group in df.groupby(keys):
            for arm in ('lines', 'mix', 'adaptive'):
                if set(group[group.arm == arm].seed) != set(SEEDS):
                    raise ValueError(f'Missing paired seed for {arm}')
    main = real.query('condition == "main"')
    agg = pd.concat([main, perm, ratio]).groupby(['dataset', 'arm']).mean(numeric_only=True)
    loss = agg.nll.unstack()
    chart(loss)
    paired = main.pivot_table(index=['dataset','seed'], columns='arm', values='nll')
    success = int((paired.adaptive < paired.mix).sum())
    transfer = controls.groupby(['task','arm']).nll.mean().unstack()
    setbacks = int((transfer.adaptive > transfer.mix).sum())
    ratio_wins = sum(loss.loc[d,'adaptive'] < loss.loc[d,'ratio'] for d in DATA[:2])
    bangladesh = 'lower' if loss.loc['chorus','permuted'] < loss.loc['chorus','adaptive'] else 'equal or higher'
    doc = ['# One revision, four choice studies',
           f'**Revised had lower log loss than Mix in {success} of 12 matched comparisons.** It also beat the price-ratio regression in {ratio_wins} of 2 spending studies. In Bangladesh, the model trained with permuted labels had {bangladesh} loss than Revised on the main split. Revised had higher loss than Mix on {setbacks} of 6 transfer tasks.',
           '![Log loss by study and relative improvement over Mix](final.png)',
           '## What changed',
           'Each model reads examples and forecasts the next binary choice. Lines uses the course’s random boundaries. CES simulates spending by a consumer with constant elasticity of substitution. QRUM simulates declining both offers under quasilinear random utility. Mix uses equal numbers of CES and QRUM tables. Revised (called `adaptive` in the files) keeps that balance while adding more varied spending rules, persistent individual differences and weaker fee responses. Network size, training budget and optimizer stay fixed.',
           'The [revision plan](../FINAL_PLAN.md) followed inspection of earlier results and survey frequencies. Training used synthetic rows only. These are exploratory results on familiar studies. The joint revision cannot tell us which ingredient helped.',
           '## Probability forecasts',
           'Mean log loss in nats penalizes confident mistakes. Smaller values are better. Each network score averages three separately trained models’ losses. Rate smooths the example frequency. Logit fits the two prices. Ratio logit uses just their log ratio. Permuted keeps each original QRUM training table’s event count and randomly reassigns its labels.',
           table(['Study', *[LABEL[a] for a in PRIMARY], 'Extra reference', 'Loss'],
                 [[n, *[f'{loss.loc[d,a]:.4f}' for a in PRIMARY], LABEL[ref], f'{loss.loc[d,ref]:.4f}']
                  for (d,n), ref in zip(STUDIES.items(), REFERENCES)]),
           'In the budget studies, the event is spending more on the first account. Ten earlier decisions by the same person form the context. In the two surveys, the event is declining both offers. Each context uses five other people. Only posted costs are visible. Other attributes vary.',
           '## Matched training seeds',
           'Revised minus Mix in nats. Negative values favor Revised. Seeds change training randomness while the questions stay fixed.']
    rows = []
    for d, n in STUDIES.items():
        scores = main[main.dataset == d].pivot_table(index='seed', columns='arm', values='nll').loc[SEEDS]
        delta = scores.adaptive - scores.mix
        rows.append([n, *[f'{v:+.4f}' for v in [*delta,delta.mean()]],
                     f'{1 - scores.adaptive.mean()/scores.mix.mean():.1%}'])
    doc += [table(['Study', *SEEDS, 'Mean', 'Reduction'], rows),
            '## Twenty survey redraws',
            'Each redraw changes the five folds and the five context samples per fold. We average losses over training seeds before counting strictly lower losses. These splits reuse the same respondents. The ranges describe sensitivity to the split.']
    rows = []
    for d in DATA[2:]:
        f = redraw[redraw.dataset == d].groupby(['split','arm']).nll.mean().unstack()
        if set(f.index) != set(range(227,247)) or f.isna().any().any():
            raise ValueError('Missing redraw')
        for a in ['adaptive', 'mix', 'permuted', 'rate', 'logit', 'qrum', 'lines']:
            v = f[a]
            rows.append([STUDIES[d], LABEL[a], f'{v.mean():.4f}', f'{v.min():.4f}', f'{v.max():.4f}',
                         '—' if a == 'adaptive' else f'{(f.adaptive < v).sum()}/20'])
    doc += [table(['Study','Model','Mean loss','Minimum','Maximum','Revised wins vs model'], rows),
            '## Calibration and accuracy',
            'Brier score is mean squared probability error. ECE averages absolute gaps between forecasts and event rates in ten equal-width bins, weighted by bin size. Lower is better for both. Rare opt-outs make accuracy alone misleading.']
    rows = []
    for (d,n), ref in zip(STUDIES.items(), REFERENCES):
        for a in ['adaptive','mix','lines','rate','logit',ref]:
            v = agg.loc[d,a]
            rows.append([n,LABEL[a],f'{v.brier:.4f}',f'{v.accuracy:.1%}',f'{v.mean_prob:.2%}',
                         f'{v.event_rate:.2%}',f'{v.ece10:.4f}'])
    doc += [table(['Study','Model','Brier','Accuracy','Mean forecast','Observed','ECE'], rows),
            '## Context size and label shuffling',
            'Each entry is log loss on the same questions. Shuffled permutes the real example labels at prediction time, keeping the event count fixed. Revised loses substantial predictive information on budgets after shuffling. Survey losses barely move, so a gain there is weak evidence of learning a relationship between fees and choices. Five examples are below the training minimum of ten.']
    rows = []
    for d,n in STUDIES.items():
        for (condition,size),f in real[real.dataset == d].groupby(['condition','support'],sort=False):
            loss_at_size = f.groupby('arm').nll.mean()
            rows.append([n,size,condition,*[f'{loss_at_size[a]:.4f}' for a in PRIMARY]])
    doc += [table(['Study','Rows','Context',*[LABEL[a] for a in PRIMARY]],rows),
            '## Do the predictions obey the economic restrictions?',
            'For spending, multiply both normalized prices by exp(0.25) with context fixed. Mean absolute forecast drift is measured in percentage points. A ratio-only rule is invariant by construction. The revised generator includes some preferences that permit scale effects.',
            table(['Study','Revised','Mix','CES','Ratio logit'],
                  [[STUDIES[d],*[f'{100*agg.loc[d,a].scale_drift:.2f}' for a in ('adaptive','mix','ces','ratio')]]
                   for d in DATA[:2]]),
            'For opt-outs, a joint valuation distribution implies a nondecreasing probability in either fee and nonnegative probability in each rectangle. We check 24 edges and nine rectangles per four-by-four grid at tolerance 0.00001. Negative mass sums the magnitudes of all negative rectangle increments per grid and averages across contexts and seeds. It measures severity alongside violation frequency.']
    rows = []
    for d in DATA[2:]:
        for a in ('adaptive','mix','qrum','permuted'):
            v=agg.loc[d,a]
            f=grids[(grids.dataset==d)&(grids.arm==a)]
            gap='—'
            if len(f):
                matrix=f.pivot(index='fee_1',columns='fee_2',values='probability').to_numpy()
                gap=f'{100*(matrix[-1,-1]-matrix[0,0]):+.2f}'
            rows.append([STUDIES[d],LABEL[a],gap,f'{v.decrease_rate:.1%}',f'{v.rectangle_rate:.1%}',f'{v.negative_mass:.5f}'])
    doc += [table(['Study','Model','Corner gap (pp)','Falling edges','Negative rectangles','Negative mass'],rows),
            'The corner gap compares the most expensive pair with the cheapest, in percentage points. The original grid export omits Mix. Revised has a small positive gap but frequently violates the local restrictions. Some fee pairs are hypothetical. These forecasts do not identify a causal price response.',
            '## Six transfer checks',
            'Each model sees 40 stratified examples. Cells give **log loss / accuracy**. The first three rows reproduce course tasks. The remaining rows use two fixed features from each scikit-learn dataset. We use the first two columns for breast cancer and wine (classes 0 and 1), and upper and lower mean pixel brightness for digits 3 and 8. Logistic regression and random forest fit the 40 examples directly.']
    rows = []
    arms = ['lines','mix','adaptive','lr','rf']
    for task,f in controls.groupby('task',sort=False):
        av=f.groupby('arm').mean(numeric_only=True)
        rows.append([{'wine_0_1': 'Wine 0 vs 1', 'digits_3_8': 'Digits 3 vs 8'}.get(task,task.replace('_',' ').capitalize()),int(f.n_query.iloc[0]),
                     *[f'{av.loc[a].nll:.4f} / {av.loc[a].accuracy:.1%}' for a in arms]])
    doc += [table(['Task','Queries',*[LABEL[a] for a in arms]],rows),
            '## Reproduce the comparison',
            'Run `python final_report.py` from the repository root. The [original results](RESULTS.md) and [permutation control](PLACEBO.md) provide the first-round comparisons. Revised scores are in [choices](../results/adaptive.csv), [redraws](../results/adaptive_splits.csv), [control tasks](../results/adaptive_controls.csv) and [fee grids](../results/adaptive_grid.csv).']
    Path('reports/FINAL.md').write_text('\n\n'.join(doc)+'\n')


if __name__ == '__main__':
    run()
