"""Run the local study: python scripts/run_app.py [--port 5000]."""
import argparse,os,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=5000);a=p.parse_args()
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'app'));os.chdir(root/'app')
from flask_app import app
app.run(host='127.0.0.1',port=a.port,debug=False)
