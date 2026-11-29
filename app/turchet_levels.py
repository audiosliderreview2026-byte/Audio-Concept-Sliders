"""Route new sessions to validated PK-controlled grids; preserve legacy assets."""
import argparse
import json
import hashlib
from functools import lru_cache
import math
import re
import shutil
import struct
import wave
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = 'Turchet_baseline'
LEGACY_VERSION = 'Turchet_baseline_pk1p2_v1'
VERSION = 'Turchet_baseline_pk_rebuilt_v2'
GRID_VERSIONS = (SOURCE, LEGACY_VERSION, VERSION)
FACTOR = 1.2
PATTERN = re.compile(r'(.+)__PK_([\d.]+)dB__(.+\.wav)')


def versioned_stimulus(value):
    if isinstance(value, dict):
        result = {key: versioned_stimulus(item) for key, item in value.items()}
        path = result.get('audioPath')
        if isinstance(path, str) and f'/{SOURCE}/' in path:
            result['audioPath'] = path.replace(f'/{SOURCE}/', f'/{VERSION}/')
            result['turchet_level_version'] = VERSION
            result['audio_level_version'] = VERSION
            result['audio_level_policy'] = 'preserve_grid_PK_no_per_file_RMS'
            match = re.search(r'__PK_([\d.]+)dB', path)
            if match:
                result['pk_target_paper'] = float(match[1]) + grid_metadata()['global_paper_offset']
        return result
    if isinstance(value, list):
        return [versioned_stimulus(item) for item in value]
    return value


def read_pcm(path):
    with wave.open(str(path), 'rb') as stream:
        params = stream.getparams()
        if params.sampwidth != 2:
            raise ValueError(f'Expected 16-bit PCM in {path}')
        data = stream.readframes(params.nframes)
    samples = struct.unpack(f'<{len(data)//2}h', data)
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
    if not rms:
        raise ValueError(f'Silent source {path}')
    return params, samples, rms


def build_legacy(root=ROOT):
    segments = root / 'static/stimulis/segments_5s'
    groups = defaultdict(list)
    for path in sorted((segments / SOURCE).glob('*.wav')):
        group, pk, excerpt = PATTERN.fullmatch(path.name).groups()
        groups[group, excerpt].append((float(pk), path))
    if not groups or any(len(group) != 4 for group in groups.values()):
        raise ValueError('Expected four PK settings per Turchet source, cadence and excerpt.')
    target = segments / LEGACY_VERSION
    target.mkdir(exist_ok=True)
    for group in groups.values():
        group.sort()
        high_pk, high_path = group[-1]
        _, _, high_rms = read_pcm(high_path)
        for pk, path in group:
            output = target / path.name
            temporary = output.with_suffix('.tmp')
            if path == high_path:
                shutil.copyfile(path, temporary)
            else:
                params, samples, original_rms = read_pcm(path)
                delta = FACTOR * (pk - high_pk)
                desired_rms = high_rms * 10 ** (delta / 20)
                gain = desired_rms / original_rms
                if gain > 1:
                    raise ValueError(f'Unexpected amplification for {path}')
                with wave.open(str(temporary), 'wb') as stream:
                    stream.setparams(params)
                    stream.writeframes(struct.pack(f'<{len(samples)}h', *(round(sample * gain) for sample in samples)))
                measured = read_pcm(temporary)[2]
                if abs(20 * math.log10(measured / high_rms) - delta) > .05:
                    raise ValueError(f'RMS verification failed for {path}')
            temporary.replace(output)
    return sum(map(len, groups.values()))


@lru_cache(maxsize=1)
def grid_metadata():
    path = ROOT / 'static/stimulis/segments_5s' / VERSION / 'manifest.json'
    if not path.exists():
        raise ValueError('Rebuilt grid missing. Run rebuild_turchet_grid.py locally and upload the new version folder.')
    data = json.loads(path.read_text())
    if data.get('version') != VERSION or not data.get('validated'):
        raise ValueError('Rebuilt grid has not passed validation.')
    current = json.loads((ROOT/'static/stimulis/calibration/sources.json').read_text())['calibration_order'][:3]
    if current != data['calibration_audio']:
        raise ValueError('Calibration selection changed; rebuild the PK grid before starting new sessions.')
    for url, checksum in data['calibration_sha256'].items():
        if hashlib.sha256((ROOT/url.lstrip('/')).read_bytes()).hexdigest() != checksum:
            raise ValueError('Calibration audio changed; rebuild the PK grid before starting new sessions.')
    return data


def build(root=ROOT):
    """Ship already validated PCM assets; no scientific libraries on the server."""
    source = ROOT / 'static/stimulis/segments_5s' / VERSION
    target = Path(root) / 'static/stimulis/segments_5s' / VERSION
    manifest = grid_metadata()
    for record in manifest['files']:
        filename = source / record['filename']
        if hashlib.sha256(filename.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('Rebuilt grid checksum mismatch: ' + filename.name)
    if source.resolve() != target.resolve():
        shutil.copytree(source, target, dirs_exist_ok=True)
    return len(manifest['files'])


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(f'Verified {build()} WAVs in {VERSION}.')
