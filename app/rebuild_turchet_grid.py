"""Offline synthesis and validation of the PK-controlled Turchet grid.

No online dependencies are added. Generate locally, then ship the validated WAVs.
Nominal filename PK is preserved with one global digital offset, using the
literal paper-equation scale (20 log10 windowed mean-square energy).
"""
from pathlib import Path
import hashlib,json,re
import numpy as np
from scipy.io import wavfile
import phase2_intensity_frequency as measurements

ROOT=Path(__file__).resolve().parent
VERSION='Turchet_baseline_pk_rebuilt_v2'
SOURCES={'dress_gravel':'dress_gravel_neutral_0010','dress_metal':'dress_metal_neutral_0241',
         'dress_wood':'dress_wood_neutral_0071','sneakers_gravel':'sneakers_gravel_neutral_0018',
         'sneakers_metal':'sneakers_metal_neutral_0244','sneakers_wood':'sneakers_wood_neutral_0014'}
PK_TOLERANCE=.05
H2H_TOLERANCE_MS=6.

def file_hash(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def build(root=ROOT):
    root=Path(root);stimuli=root/'static/stimulis';segments=stimuli/'segments_5s'
    legacy=segments/'Turchet_baseline_pk1p2_v1';destination=segments/VERSION
    files=sorted(legacy.glob('*.wav'))
    if len(files)!=768:raise ValueError('Expected 768 existing five-second grid filenames.')
    # Select a complete central footstep, one immutable template per category.
    templates={};provenance={}
    refs=segments/'test_plugin_turchet_centers_edits/originals'
    for category,original in SOURCES.items():
        source=refs/(original+'__first_0-5s.wav')
        rate,x=measurements._pk_audio(source);x=x-x.mean(axis=0)
        estimated=measurements.estimate(source)
        candidates=[t for t in estimated['peak_times'] if .4<t<len(x)/rate-.4]
        if not candidates:raise ValueError('No complete event for '+category)
        event=min(candidates,key=lambda t:abs(t-2.5))
        # Same event and waveform for every H2H, PK, and excerpt in the category.
        start=round((event-.12)*rate);end=round((event+.28)*rate)
        template=x[start:end].copy()
        fade=max(1,round(.005*rate))
        template[:fade]*=np.linspace(0,1,fade)[:,None]
        template[-fade:]*=np.linspace(1,0,fade)[:,None]
        templates[category]=(rate,template)
        provenance[category]=dict(source='/'+source.relative_to(root).as_posix(),
            source_sha256=file_hash(source),event_time=event,extracted_start=start/rate,
            extracted_end=end/rate,fade_seconds=.005)
    calibration=json.loads((stimuli/'calibration/sources.json').read_text())['calibration_order'][:3]
    calibration_rms=[]
    for url in calibration:
        _,x=measurements._pk_audio(root/url.lstrip('/'));x=x-x.mean(axis=0)
        calibration_rms.append(float(np.sqrt(np.mean(x*x))))
    # Match existing calibration ceiling; never equalize individual grid WAVs.
    ceiling=min(calibration_rms)*10**(-8/20)
    patterns={};rows=[];max_pk=max(float(re.search(r'__PK_([\d.]+)dB',p.name)[1]) for p in files)
    for path in files:
        match=re.match(r'(dress|sneakers)_(gravel|metal|wood).*__H2H_([\d.]+)ms__PK_([\d.]+)dB__(first_0-5s|second_5-10s)',path.stem)
        category='_'.join(match.group(1,2));h2h=float(match[3]);pk=float(match[4]);half=match[5]
        key=(category,h2h,half)
        if key not in patterns:
            rate,template=templates[category]
            # Each 5 s listening excerpt contains only complete events.
            start=.08 if half.startswith('first') else .13
            onsets=np.arange(start,5.-len(template)/rate+1e-9,h2h/1000.)
            signal=np.zeros((round(5*rate),template.shape[1]))
            for onset in onsets:
                offset=round(onset*rate);signal[offset:offset+len(template)]+=template
            # Known schedule is used for synthesis calibration only.
            times=onsets+.12
            tmp=destination/'_calibration_float.wav';destination.mkdir(parents=True,exist_ok=True)
            wavfile.write(tmp,rate,signal.astype(np.float32))
            measured=measurements.turchet_pk(tmp,times)
            tmp.unlink()
            patterns[key]=dict(rate=rate,signal=signal,times=times,
                base_pk=measured['pk_turchet_paper_db'],rms=float(np.sqrt(np.mean(signal**2))),peak=float(np.abs(signal).max()))
        rows.append(dict(filename=path.name,category=category,h2h_ms=h2h,pk_nominal=pk,half=half,key=key))
    # Choose one offset shared by all sources/cadences/levels. This preserves
    # every nominal PK difference on the paper scale, with slope exactly one.
    offsets=[]
    for row in rows:
        pattern=patterns[row['key']]
        allowed=min(10**(-1/20)/pattern['peak'],ceiling/pattern['rms'])
        offsets.append(pattern['base_pk']+40*np.log10(allowed)-row['pk_nominal'])
    digital_offset=float(min(offsets))-.1  # guard against PCM quantization
    records=[];worst_pk=0.;worst_h2h=0.
    for row in rows:
        pattern=patterns[row['key']];target=row['pk_nominal']+digital_offset
        gain=10**((target-pattern['base_pk'])/40.)
        signal=pattern['signal']*gain
        output=destination/row['filename']
        wavfile.write(output,pattern['rate'],np.round(signal*32768).astype(np.int16))
        # Independent event detection on written PCM; do not pass schedule.
        estimate=measurements.estimate(output)
        pk=measurements.turchet_pk(output,estimate['peak_times'])
        error=pk['pk_turchet_paper_db']-target
        h2h_error=estimate['h2h_ms']-row['h2h_ms']
        worst_pk=max(worst_pk,abs(error));worst_h2h=max(worst_h2h,abs(h2h_error))
        if estimate['n_peaks']!=len(pattern['times']) or not np.isfinite(error) or abs(error)>PK_TOLERANCE or abs(h2h_error)>H2H_TOLERANCE_MS:
            raise ValueError(f'Validation failed: {row["filename"]}: n={estimate["n_peaks"]}/{len(pattern["times"])}, PK error={error:.4f}, H2H error={h2h_error:.4f}')
        if pk['wav_rms_dbfs']>20*np.log10(ceiling)+.02 or pk['wav_peak_dbfs']>-1+.02:
            raise ValueError('Calibration/headroom exceeded')
        records.append(dict(filename=row['filename'],source=row['category'],h2h_known=row['h2h_ms'],
            pk_known=row['pk_nominal'],segment=row['half'],pk_target_paper=target,
            h2h_error_ms=h2h_error,pk_error=error,sha256=file_hash(output),
            **estimate,**pk))
    manifest=dict(version=VERSION,n_files=len(records),validated=True,
        calibration_audio=calibration,calibration_sha256={url:file_hash(root/url.lstrip('/')) for url in calibration},calibration_rms_dbfs=(20*np.log10(calibration_rms)).tolist(),
        rms_ceiling_dbfs=float(20*np.log10(ceiling)),global_paper_offset=digital_offset,
        spacing_multiplier=1.,pk_scale='literal paper equation 20 log10(windowed power)',
        excerpt_policy='Two independently phased 5-second excerpts; complete events only.',
        pk_tolerance=PK_TOLERANCE,h2h_tolerance_ms=H2H_TOLERANCE_MS,
        max_abs_pk_error=worst_pk,max_abs_h2h_error_ms=worst_h2h,
        templates=provenance,files=records)
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['files','templates']},indent=2))
    return manifest

if __name__=='__main__':build()
