"""Build curated, multi-phase listening examples from the public library manifest.
Run after demo/build_library.py and demo/fetch_library.py. No private database is
needed: only the public aggregate ratings and lossless playback files are used.
"""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
FAMILIES = ['Walker2 diverse', 'Walker2 shared', 'Youtube isolated', 'Youtube with background']
PER_FAMILY = 4
ALPHA_LIMIT = 10


def weighted(items, key):
    values = [i['metrics'][key] for i in items if key in i['metrics']]
    n = sum(v['n'] for v in values)
    return (sum(v['mean'] * v['n'] for v in values) / n, n) if n else (None, 0)


def score(items, phase):
    if phase == 'emotion':
        neg, nn = weighted([i for i in items if i['alpha'] < 0], 'emotion')
        pos, pn = weighted([i for i in items if i['alpha'] > 0], 'emotion')
        if min(nn, pn) < 3 or neg >= 0 or pos <= 0:
            return None
        return pos - neg
    if phase == 'naturalness':
        natural, n = weighted(items, 'naturalness')
        defects, _ = weighted(items, 'artefacts')
        return natural - defects if n >= 3 and defects is not None else None
    ground, gn = weighted(items, 'ground')
    walker, wn = weighted(items, 'walker')
    return (ground + walker) / 2 if min(gn, wn) >= 3 else None


def build():
    catalog = json.loads((ROOT / 'library.json').read_text())['items']
    by_id = {i['id']: i for i in catalog}
    groups = defaultdict(list)
    for item in catalog:
        if item['kind'] == 'edits' and abs(item['alpha']) <= ALPHA_LIMIT:
            groups[(item['family'], item['source'], item['segment'])].append(item)
    manifest = {'version': 2, 'alphaLimit': ALPHA_LIMIT, 'recordings': {},
                'selection': {'perFamily': PER_FAMILY, 'families': FAMILIES,
                              'note': 'Source halves are curated using aggregate ratings. All available coefficients within ±10 are retained, including unrated or unsuccessful edits.'}}

    def recording(item):
        if item['id'] not in manifest['recordings']:
            path = ROOT / item['url']
            audio, rate = sf.read(path, always_2d=True)
            mono_peak = np.max(np.abs(audio), axis=1)
            envelope = [round(float(chunk.max()), 5) for chunk in np.array_split(mono_peak, 100)]
            manifest['recordings'][item['id']] = {k: item[k] for k in
                ['id', 'url', 'title', 'family', 'segment', 'duration', 'metrics']}
            manifest['recordings'][item['id']].update(alpha=item.get('alpha'), waveform=envelope)
        return item['id']

    for phase in ['emotion', 'naturalness', 'preservation']:
        cases = []
        for family in FAMILIES:
            eligible = []
            for (fam, source, segment), items in groups.items():
                if fam != family:
                    continue
                value = score(items, phase)
                if value is not None:
                    eligible.append((value, source, segment, items))
            eligible.sort(key=lambda t: (-t[0], t[1], t[2]))
            used = set()
            for value, source, segment, items in eligible:
                if source in used:
                    continue
                used.add(source)
                reference_ids = {i['referenceId'] for i in items}
                assert len(reference_ids) == 1, (family, source, segment, reference_ids)
                reference = by_id[next(iter(reference_ids))]
                ordered = sorted(items, key=lambda i: (i['alpha'], i['id']))
                clips = ([i for i in ordered if i['alpha'] < 0] + [reference]
                         + [i for i in ordered if i['alpha'] >= 0])
                edits = [i for i in ordered if i['metrics'].get(
                    {'emotion': 'emotion', 'naturalness': 'naturalness', 'preservation': 'ground'}[phase])]
                # Start the overview on its original; task illustrations use a
                # rated edit nearest |alpha|=3, not the highest-rated individual clip.
                default = min(edits, key=lambda i: (abs(abs(i['alpha']) - 3), i['id']))
                cases.append(dict(id=f'{family}/{source}/{segment}', title=items[0]['title'],
                    family=family, source=source, segment=segment, selectionScore=round(value, 3),
                    clips=[recording(i) for i in clips], defaultClip=default['id'],
                    description=f'{"0–5 s" if segment == "first" else "5–10 s"} excerpt · {len(items)} edits + original · all available α within −10 to +10'))
                if len(used) == PER_FAMILY:
                    break
            assert len(used) == PER_FAMILY, (phase, family, len(used))
        manifest[phase] = cases
    (ROOT / 'samples.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for phase in ['emotion', 'naturalness', 'preservation']:
        print(phase, len(manifest[phase]), 'source examples;',
              sum(len(c['clips'])-1 for c in manifest[phase]), 'edits')
    print('Unique playback files:', len(manifest['recordings']))


if __name__ == '__main__':
    build()
