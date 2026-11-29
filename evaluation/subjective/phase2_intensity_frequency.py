"""Reproducible candidate footstep measurements for the Phase 2 grid comparison."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.optimize import least_squares
from scipy.special import expit
ROOT = Path(__file__).resolve().parents[2] / "app"
DETECTOR_VERSION = 'local_log_prominence_v2'
INVENTORY_VERSION = 'legacy_and_rebuilt_grid_v2'

def envelope(path):
    rate, raw = wavfile.read(path)
    x = raw.astype(float)
    if raw.dtype.kind in 'iu':
        scale = 2**(raw.dtype.itemsize*8-1)
        if raw.dtype.kind == 'u':
            x -= scale
        x /= scale
    if x.ndim == 1:
        x = x[:,None]
    x -= x.mean(axis=0)
    width = round(rate*.01)
    frames = x[:len(x)//width*width].reshape(-1,width,x.shape[1])
    rms = gaussian_filter1d(np.sqrt(np.mean(frames**2,axis=(1,2))),1)
    return rate,x,(np.arange(len(rms))+.5)*width/rate,rms

def estimate(path):
    rate,x,t,rms = envelope(path)
    # Retain strong events, then recover quieter events between them.
    strong,_ = find_peaks(rms,distance=18,prominence=max(rms.max()*.12,1e-7))
    floor = max(float(np.percentile(rms, 15)), float(rms.max())*.008, 1e-7)
    envelope_db = 20*np.log10(np.maximum(rms, floor))
    weak,_ = find_peaks(envelope_db,distance=35,prominence=8,
                        height=20*np.log10(floor)+6)
    selected = list(strong)
    strong_gaps = np.diff(strong)
    irregular = len(strong)<3 or (len(strong_gaps)>1 and strong_gaps.std()/strong_gaps.mean()>.10)
    for candidate in sorted(weak if irregular else [],key=lambda index:rms[index],reverse=True):
        if all(abs(candidate-index)>=35 for index in selected):
            selected.append(candidate)
    peaks = np.array(sorted(selected),dtype=int)
    times=t[peaks]
    windows=[(max(0,time-.12),min(len(x)/rate,time+.12)) for time in times]
    levels=[20*np.log10(max(np.abs(x[round(a*rate):round(b*rate)]).max(),1e-12)) for a,b in windows]
    gaps=np.diff(times)
    h2h=gaps.mean()*1000 if len(gaps) else np.nan
    return dict(detector_version=DETECTOR_VERSION,n_peaks=len(times),intensity_dbfs=np.median(levels) if levels else np.nan,
                h2h_mean_ms=h2h,h2h_closest_ms=gaps.min()*1000 if len(gaps) else np.nan,
                h2h_ms=h2h,frequency_hz=1000/h2h if h2h>0 else np.nan,
                interval_cv=gaps.std()/gaps.mean() if len(gaps)>1 else np.nan,
                peak_times=times.tolist(),peak_dbfs=levels,windows=windows)

def inventory():
    root=ROOT/'static/stimulis'
    folders={'grid':root/'segments_5s/Turchet_baseline_pk1p2_v1',
             'alpha':root/'rms_matched_v1/segments_5s/test_plugin_turchet_centers_edits',
             'reference':root/'rms_matched_v1/segments_5s/test_plugin_turchet_centers_edits/originals'}
    rows=[]
    for kind,folder in folders.items():
        paths=sorted(folder.glob('*.wav'))
        if not paths:
            raise FileNotFoundError(folder)
        for path in paths:
            source=re.match(r'(dress|sneakers)_(gravel|metal|wood)',path.name)
            params=re.search(r'__H2H_([\d.]+)ms__PK_([\d.]+)dB',path.name)
            alpha=re.search(r'__alpha_([mp])(\d+)p(\d+)',path.name)
            rows.append(dict(path='/'+path.relative_to(ROOT).as_posix(),kind=kind,
                source='_'.join(source.groups()),segment='first' if '__first_' in path.name else 'second',
                alpha=float(alpha[2]+'.'+alpha[3])*(-1 if alpha[1]=='m' else 1) if alpha else np.nan,
                pk_known=float(params[2]) if params and kind=='grid' else np.nan,
                h2h_known=float(params[1]) if params and kind=='grid' else np.nan,
                coordinate=path.stem.rsplit('__',1)[0],
                grid_version=folder.name if kind=='grid' else 'not_grid',
                inventory_version=INVENTORY_VERSION,**estimate(path)))
    # These records were measured from written PCM without supplied event times.
    import json
    folder=root/'segments_5s/Turchet_baseline_pk_rebuilt_v2'
    manifest=folder/'manifest.json'
    if manifest.exists():
        data=json.loads(manifest.read_text())
        if not data.get('validated'):
            raise ValueError('The rebuilt grid has not passed validation.')
        for record in data['files']:
            path=folder/record['filename']
            rows.append(dict(record,path='/'+path.relative_to(ROOT).as_posix(),kind='grid',
                source=record['source'],segment='first' if record['segment'].startswith('first') else 'second',
                alpha=np.nan,grid_version=data['version'],inventory_version=INVENTORY_VERSION,
                coordinate=path.stem.rsplit('__',1)[0]))
    return pd.DataFrame(rows)

def predict(beta,di,df):
    return 200*expit(-(beta[0]*np.asarray(di)+beta[1]*np.asarray(df)))-100

def fit(frame):
    x=frame[['delta_i','delta_f']].to_numpy(float)
    y=frame['observed'].to_numpy(float)
    #scale=x.std(axis=0)
    #scale[scale==0]=1
    result=least_squares(lambda b:predict(b,*x.T)-y,np.zeros(2))
    return result.x

# Turchet & Bresin (2015), Section 2.5, DOI 10.1109/TAFFC.2015.2416724.
PK_VERSION = 'turchet_2015_hann20_hop10_mean_event_v1'

def _pk_audio(path):
    rate, raw = wavfile.read(path)
    x = raw.astype(np.float64)
    if raw.dtype.kind in 'iu':
        scale = 2.0 ** (raw.dtype.itemsize * 8 - 1)
        if raw.dtype.kind == 'u':
            x -= scale
        x /= scale
    if x.ndim == 1:
        x = x[:, None]
    # No peak/RMS normalization, channel cancellation, or DC subtraction.
    return rate, x


def turchet_envelope(x, rate):
    """Paper's attack/release envelope; rate-adjusted time constants if needed.

    Used for inspection, not to replace previously reviewed event detections.
    """
    if x.ndim == 1:
        x = x[:, None]
    rectified = np.abs(x).mean(axis=1)
    up, down = .8 ** (44100.0 / rate), .995 ** (44100.0 / rate)
    result = np.empty(len(rectified))
    previous = 0.0
    for index, amplitude in enumerate(rectified):
        beta = up if amplitude > previous else down
        previous = (1.0 - beta) * amplitude + beta * previous
        result[index] = previous
    return result


def turchet_pk(path, peak_times):
    """Windowed peak level per reviewed event, then arithmetic mean in dB.

    The printed paper equation uses 20*log10(windowed mean square), not the
    conventional 10*log10(power). Export both explicitly; never label the
    literal paper scale as calibrated SPL or conventional dBFS.

    Event assignment is an adaptation: frame centers are partitioned at the
    midpoints between reviewed events. The paper's numerical segmentation
    thresholds are not specified. No first/last steps are discarded from these
    short excerpts, and no reviewed cadence/detection labels are changed.
    """
    rate, x = _pk_audio(path)
    width, hop = max(2, round(.020 * rate)), max(1, round(.010 * rate))
    window = np.hanning(width)
    starts = np.arange(0, max(0, len(x) - width + 1), hop)
    # Accumulate channel powers instead of averaging waveforms.
    energy = np.asarray([np.sum((x[s:s+width] * window[:, None]) ** 2)
                         / (np.sum(window ** 2) * x.shape[1]) for s in starts])
    frame_dbfs = 10 * np.log10(np.maximum(energy, 1e-24))
    centers = (starts + width / 2.) / rate
    times = np.asarray(peak_times, dtype=float)
    if times.size and (not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
                       or times.min() < 0 or times.max() > len(x) / rate):
        raise ValueError('Event times must be finite, increasing, and inside the WAV.')
    bounds = np.r_[0., (times[:-1] + times[1:]) / 2., len(x) / rate] if times.size else np.array([])
    levels = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        selected = frame_dbfs[(centers >= left) & (centers < right)]
        levels.append(float(selected.max()) if selected.size else np.nan)
    finite = np.asarray(levels)[np.isfinite(levels)]
    average = float(finite.mean()) if finite.size else np.nan
    return dict(pk_version=PK_VERSION, pk_turchet_paper_db=2 * average,
                pk_windowed_dbfs=average, pk_event_windowed_dbfs=levels,
                pk_event_paper_db=(2 * np.asarray(levels)).tolist(),
                pk_event_windows=list(zip(bounds[:-1].tolist(), bounds[1:].tolist())),
                pk_events_used=len(finite), wav_peak_dbfs=float(20 * np.log10(max(np.abs(x).max(), 1e-12))),
                wav_rms_dbfs=float(10 * np.log10(max(np.mean(x*x), 1e-24))),
                wav_near_full_scale_fraction=float(np.mean(np.abs(x) >= 1 - 1/32768.)))


def add_turchet_pk(features, cache_path=None):
    """Augment existing detections; cache by WAV stat, event times, and method."""
    import json
    import hashlib
    cache_path = Path(cache_path) if cache_path else ROOT / 'phase2_audio_pk_features.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    records = []
    for row in features.itertuples():
        path = ROOT / row.path.lstrip('/')
        stat = path.stat()
        signature = hashlib.sha256(json.dumps([PK_VERSION, stat.st_size, stat.st_mtime_ns,
            np.asarray(row.peak_times, dtype=float).tolist()]).encode()).hexdigest()
        old = cache.get(row.path, {})
        if old.get('signature') != signature:
            old = dict(signature=signature, **turchet_pk(path, row.peak_times))
            cache[row.path] = old
        records.append({key:value for key,value in old.items() if key != 'signature'})
    temporary = cache_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(cache, indent=2))
    temporary.replace(cache_path)
    added = pd.DataFrame(records, index=features.index)
    return features.drop(columns=added.columns, errors='ignore').join(added)
