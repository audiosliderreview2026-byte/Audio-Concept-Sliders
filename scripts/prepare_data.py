"""Uncompress the de-identified research snapshot locally."""
from pathlib import Path
import gzip,shutil
ROOT=Path(__file__).resolve().parents[1]
def prepare():
 target=ROOT/'data/subjective/results_anonymized.sqlite'
 if not target.exists():
  source=target.with_suffix('.sqlite.gz')
  if not source.exists():raise FileNotFoundError(source)
  with gzip.open(source,'rb') as src,target.open('wb') as dst:shutil.copyfileobj(src,dst)
 return target
if __name__=='__main__':print(prepare())
