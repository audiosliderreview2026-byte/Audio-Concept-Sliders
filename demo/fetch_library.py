"""Fetch verified lossless audio for the public library (local preview / Pages build)."""
from pathlib import Path
import argparse,hashlib,json,shutil,tarfile,tempfile,urllib.request
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--destination',type=Path,default=ROOT/'library-audio');p.add_argument('--archive',type=Path);a=p.parse_args()
m=json.loads((ROOT/'library-assets.json').read_text());a.destination.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
 path=a.archive or Path(tmp)/m['name']
 if not a.archive:
  print('Downloading lossless library…',flush=True);urllib.request.urlretrieve(m['url'],path)
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
 if h.hexdigest()!=m['sha256']:raise ValueError('Library checksum mismatch')
 count=0
 with tarfile.open(path,'r:gz') as tar:
  for member in tar:
   if not member.isfile() or Path(member.name).name!=member.name or not member.name.endswith('.flac'):raise ValueError('Unexpected archive member')
   with tar.extractfile(member) as src,(a.destination/member.name).open('wb') as dst:shutil.copyfileobj(src,dst)
   count+=1
 assert count==m['files']
 print('Lossless library ready:',count,'clips',flush=True)
