from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
CACHED_GRID_PATHS = []

def turchet_grid_coordinates(frame):
    import re
    folder = Path('static/stimulis/segments_5s/Turchet_baseline_pk1p2_v1')
    settings = {}
    for path in CACHED_GRID_PATHS:
        source = '_'.join(path.name.split('_')[:2])
        match = re.search('__H2H_([0-9.]+)ms__PK_([0-9.]+)dB', path.name)
        h2h, pk = map(float, match.groups())
        values = settings.setdefault(source, {'h2h': set(), 'pk': set()})
        values['h2h'].add(h2h)
        values['pk'].add(pk)
    if len(settings) != 6 or any((len(v['h2h']) != 8 or len(v['pk']) != 8 for v in settings.values())):
        raise ValueError('Expected six exact 8 × 8 source grids.')
    rows = []
    for source, values in settings.items():
        for rank, (h2h, pk) in enumerate(zip(sorted(values['h2h']), sorted(values['pk'])), 1):
            rows.append({'source': source, 'grid_index': rank, 'H2H_ms': h2h, 'PK_dB': pk})
    coordinates = pd.DataFrame(rows)
    result = frame.copy()
    result['grid_source'] = result['transformed'].map(lambda sound: '_'.join(Path(sound['audioPath']).name.split('_')[:2]))
    for name, column, output in [('h2h', 'h2h_ms', 'H2H index'), ('pk', 'pk_db', 'PK index')]:
        mapping = {(source, round(value, 2)): index for source, v in settings.items() for index, value in enumerate(sorted(v[name]), 1)}
        result[output] = [mapping.get((source, round(value, 2))) for source, value in zip(result.grid_source, result[column])]
    if result[['H2H index', 'PK index']].isna().any().any():
        raise ValueError('Trial coordinate does not match its source grid.')
    return (result, coordinates)

def draw_turchet_grid(frame, value, ax, title, colorbar=True):
    groups = ['PK index', 'H2H index']
    person_means = frame.groupby([*groups, 'participant'])[value].mean()
    means = person_means.groupby(groups).mean().unstack().reindex(index=range(1, 9), columns=range(1, 9))
    counts = frame.groupby(groups)[value].count().unstack().reindex_like(means).fillna(0)
    annotations = means.copy().astype(object)
    for y, x in np.ndindex(means.shape):
        annotations.iloc[y, x] = f'{means.iloc[y, x]:+.1f}\nn={int(counts.iloc[y, x])}' if counts.iloc[y, x] else ''
    sns.heatmap(means, annot=annotations, fmt='', mask=counts.eq(0), cmap='RdBu_r', center=0, vmin=-100, vmax=100, linewidths=0.5, annot_kws={'fontsize': 7}, cbar=colorbar, cbar_kws={'label': value}, ax=ax)
    ax.invert_yaxis()
    ax.set(title=title, xlabel='H2H grid index (short → long)', ylabel='PK grid index (low → high)')