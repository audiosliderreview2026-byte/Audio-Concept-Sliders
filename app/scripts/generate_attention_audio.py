"""Generate private spoken-digit assets on macOS using its installed Samantha voice.
Run locally only; deployed PythonAnywhere uses the generated PCM WAVs.
"""
import json
import secrets
import subprocess
import tempfile
import wave
import array
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'private_assets/attention'
WORDS=['zero','one','two','three','four','five','six','seven','eight','nine']

def normalize(path):
    with wave.open(str(path),'rb') as audio:
        params=audio.getparams();samples=array.array('h',audio.readframes(audio.getnframes()))
    if not any(samples):raise RuntimeError('Speech synthesis produced silence; the system speech service must be accessible.')
    rms=math.sqrt(sum(value*value for value in samples)/len(samples))
    gain=min(32768*10**(-23/20)/rms,32767*10**(-3/20)/max(abs(value) for value in samples))
    normalized=array.array('h',(round(value*gain) for value in samples))
    # Rewriting removes ancillary tags, so filenames/metadata contain no spoken digit.
    with wave.open(str(path),'wb') as audio:
        audio.setparams(params);audio.writeframes(normalized.tobytes())

def generate():
    DEST.mkdir(parents=True,exist_ok=True)
    existing=None
    if (DEST/'manifest.json').exists():
        existing=json.loads((DEST/'manifest.json').read_text())['clips']
        for clip in existing:
            with wave.open(str(DEST/clip['file']),'rb') as audio:
                if any(audio.readframes(audio.getnframes())):
                    raise SystemExit('Assets already exist. Preserve their private mapping for active sessions.')
    clips=[]
    with tempfile.TemporaryDirectory() as tmp:
        for digit,word in enumerate(WORDS):
            name=existing[digit]['file'] if existing else secrets.token_hex(16)+'.wav'
            aiff=Path(tmp)/(secrets.token_hex(16)+'.aiff')
            subprocess.run(['/usr/bin/say','-v','Samantha','-r','140','-o',str(aiff),word],check=True)
            subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-i',str(aiff),'-af',
                            'silenceremove=start_periods=1:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse,loudnorm=I=-20:TP=-3:LRA=7,adelay=200,apad=pad_dur=0.3',
                            '-ac','1','-ar','44100','-c:a','pcm_s16le','-map_metadata','-1',str(DEST/name)],check=True)
            with wave.open(str(DEST/name),'rb') as wav:
                if not any(wav.readframes(wav.getnframes())):
                    raise RuntimeError('Speech synthesis produced silence; run with permission to access the system speech service.')
            normalize(DEST/name)
            clips.append({'digit':digit,'file':name})
    (DEST/'manifest.json').write_text(json.dumps({'voice':'macOS Samantha (synthetic English speech)','clips':clips},indent=2)+'\n')
    print('Generated 10 spoken digits as private, opaque PCM WAV assets.')

if __name__=='__main__':generate()
