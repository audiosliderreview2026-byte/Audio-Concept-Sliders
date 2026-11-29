"""Download selected release datasets and verify SHA-256 before extraction."""
import argparse,hashlib,json,os,tarfile,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for chunk in iter(lambda:stream.read(8*1024**2),b''):h.update(chunk)
 return h.hexdigest()

def main():
 manifest=json.loads((ROOT/'data/assets.json').read_text())
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--group',nargs='+',choices=list(manifest['groups']));p.add_argument('--all',action='store_true');p.add_argument('--list',action='store_true');p.add_argument('--keep-archives',action='store_true');a=p.parse_args()
 if a.list:
  for group,items in manifest['groups'].items():print(group,':',sum(x['files'] for x in items),'files;',round(sum(x['bytes'] for x in items)/1024**3,2),'GiB download')
  return
 groups=list(manifest['groups']) if a.all else (a.group or ['app_audio'])
 cache=ROOT/'.downloads';cache.mkdir(exist_ok=True)
 for group in groups:
  for item in manifest['groups'][group]:
   archive=cache/item['name']
   if not archive.exists() or digest(archive)!=item['sha256']:
    url=f"https://github.com/{manifest['repository']}/releases/download/{manifest['release']}/{item['name']}"
    temporary=archive.with_suffix('.partial');print('Downloading',item['name'],flush=True)
    urllib.request.urlretrieve(url,temporary)
    if digest(temporary)!=item['sha256']:raise ValueError('Checksum mismatch: '+item['name'])
    os.replace(temporary,archive)
   print('Extracting',item['name'],flush=True)
   with tarfile.open(archive,'r:gz') as tar:
    for member in tar:
     target=ROOT/member.name
     if not target.resolve().is_relative_to(ROOT.resolve()) or not member.isfile():raise ValueError('Unsafe archive member')
     target.parent.mkdir(parents=True,exist_ok=True)
     with tar.extractfile(member) as source,target.open('wb') as destination:
      import shutil
      shutil.copyfileobj(source,destination)
   if not a.keep_archives:archive.unlink()
 print('Assets ready.')
if __name__=='__main__':main()
