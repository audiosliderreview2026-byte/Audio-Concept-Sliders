"""Prepare complete prompt-dataset listening previews and transparent source ordering.
Uses public CLAP scores as a browsing heuristic, never a realism ground truth.
All previews use identical Opus settings; original lossless corpora remain in releases.
"""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / 'demo'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generated-root', type=Path, default=ROOT/'data/generated_prompt_audio')
    args = parser.parse_args()
    catalog = json.loads((DEMO/'library.json').read_text())
    scores = list(csv.DictReader((ROOT/'evaluation/prompt_comparison/clip_scores.csv').open()))
    score_groups = defaultdict(list)
    for r in scores:
        score_groups[r['method'], r['source']].append(float(r['generic_footsteps_cosine']))
    ranking = {key: sum(values)/len(values) for key, values in score_groups.items()}
    jobs = []
    previews = []
    for item in catalog['items']:
        if item['kind'] != 'training':
            continue
        lossless = item.get('losslessFile', item['url'])
        jobs.append((DEMO/lossless, dict(id=item['id'], method='editing', source=item['source'],
                    adjective=item['adjective'], pole=item['role'], duration=item['duration'],
                    referenceId=item.get('referenceId'), losslessFile=lossless)))
    for path in sorted(args.generated_root.rglob('*.wav')):
        pole, adjective, name = path.relative_to(args.generated_root).parts
        seed = name.split('__seed_')[1].split('__')[0]
        ident = hashlib.sha256(('generated/'+path.relative_to(args.generated_root).as_posix()).encode()).hexdigest()[:20]
        jobs.append((path, dict(id=ident, method='generation', source=seed, adjective=adjective,
                              pole=pole, duration=10.0)))
    out = DEMO/'prompt-audio'
    out.mkdir(exist_ok=True)

    def encode(job):
        path, item = job
        dest = out/(item['id']+'.webm')
        if not dest.exists():
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
                '-i', str(path), '-map_metadata', '-1', '-vn', '-c:a', 'libopus',
                '-b:a', '56k', '-vbr', 'constrained', '-application', 'audio',
                '-threads', '1', '-y', str(dest)], check=True, capture_output=True)
        item.update(url='prompt-audio/'+dest.name, bytes=dest.stat().st_size)
        return item

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for n, item in enumerate(pool.map(encode, jobs), 1):
            previews.append(item)
            if n % 500 == 0:
                print('Encoded', n, '/', len(jobs), flush=True)
    preview_ids = {i['id']: i for i in previews}
    for item in catalog['items']:
        if item['kind'] == 'training':
            p = preview_ids[item['id']]
            item.update(losslessFile=p['losslessFile'], url=p['url'], audioFormat='Opus listening preview · 56 kb/s constrained VBR')
    # Include generations in the complete browser, preserving all existing entries.
    catalog['items'] = [i for i in catalog['items'] if i['kind'] != 'generated']
    for p in previews:
        if p['method'] == 'generation':
            catalog['items'].append(dict(id=p['id'], kind='generated', source=p['source'],
                title='Seed '+p['source'], family='Prompt generation', metrics={}, adjective=p['adjective'],
                role=p['pole'], url=p['url'], duration=10.0, sampleRate=16000,
                audioFormat='Opus listening preview · 56 kb/s constrained VBR'))
    catalog['counts']['generated'] = sum(i['method']=='generation' for i in previews)
    catalog['audioFormat'] = 'Study audio: lossless FLAC. Prompt datasets: identical 56 kb/s Opus previews; lossless WAV datasets available in releases. No loudness normalization.'
    (DEMO/'library.json').write_text(json.dumps(catalog, separators=(',', ':'), ensure_ascii=False)+'\n')
    groups = defaultdict(lambda: defaultdict(dict))
    originals = {}
    for p in previews:
        if p['method']=='editing' and p['pole']=='neutral':
            originals[p['source']] = p['id']
        else:
            groups[p['method']][p['source']][p['adjective']] = p['id']
    words = sorted({p['adjective'] for p in previews if p['pole'] in ['calm','angry']})
    order = ['maniacal', 'tranquil']+[w for w in words if w not in ['maniacal','tranquil']]
    sources = {}
    for method in ['editing','generation']:
        label = 'Edited' if method=='editing' else 'Generated'
        rows = [dict(id=source, clips=clips, original=originals.get(source) if method=='editing' else None,
                     footstepScore=round(ranking.get((label,source), -1), 6))
                for source, clips in groups[method].items()]
        rows.sort(key=lambda r: (-r['footstepScore'], r['id']))
        sources[method] = rows
    manifest = dict(adjectives=order, sources=sources, recordings={p['id']: p for p in previews},
        ordering='Sources/seeds ordered by mean CLAP similarity to the generic word footsteps across all 20 adjective outputs. Same heuristic for both pipelines; not a validated realism score. All sources/seeds remain accessible.',
        audio='Both prompt datasets and neutral editing references use identical Opus 56 kb/s constrained-VBR encoding, with no loudness normalization. Lossless original WAVs remain downloadable from the research release.',
        losslessRelease='https://github.com/audiosliderreview2026-byte/Audio-Concept-Sliders/releases/tag/research-snapshot-2026-11-29')
    (DEMO/'prompt-samples.json').write_text(json.dumps(manifest, separators=(',',':'))+'\n')
    # The site excludes training FLAC duplicates; the verified lossless archive stays available.
    study_bytes = sum((DEMO/i['url']).stat().st_size for i in catalog['items'] if i['kind'] not in ['training','generated'])
    total = study_bytes+sum(p['bytes'] for p in previews)
    print('Prompt previews:', len(previews), 'MB:', round(sum(p['bytes'] for p in previews)/1e6, 1), flush=True)
    print('Study audio + prompt previews:', round(total/1e6,1), 'MB', flush=True)
    assert total < 980_000_000, 'Leave room for website metadata under the Pages size limit.'


if __name__ == '__main__':
    main()
