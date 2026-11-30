"""Fetch checksum-verified, identically encoded prompt-dataset listening previews."""
import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path)
    p.add_argument('--destination',type=Path,default=ROOT/'prompt-audio')
    args=p.parse_args()
    manifest=json.loads((ROOT/'prompt-assets.json').read_text())
    args.destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        path=args.archive or Path(temporary)/manifest['name']
        if not args.archive:
            print('Downloading matched prompt previews…',flush=True)
            urllib.request.urlretrieve(manifest['url'],path)
        h=hashlib.sha256()
        with path.open('rb') as source:
            for block in iter(lambda:source.read(8*1024**2),b''):h.update(block)
        if h.hexdigest()!=manifest['sha256']:raise ValueError('Prompt-audio checksum mismatch')
        count=0
        with tarfile.open(path,'r:gz') as archive:
            for member in archive:
                if not member.isfile() or Path(member.name).name!=member.name or not member.name.endswith('.webm'):
                    raise ValueError('Unexpected preview archive member')
                with archive.extractfile(member) as source,(args.destination/member.name).open('wb') as destination:
                    shutil.copyfileobj(source,destination)
                count+=1
        if count!=manifest['files']:raise ValueError('Preview file count mismatch')
        print('Prompt previews ready:',count,flush=True)

if __name__=='__main__':main()
