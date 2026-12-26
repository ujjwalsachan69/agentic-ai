"""Compatibility CLI: enforce causal grouped split, then run the supervised trainer."""
import argparse, subprocess, sys, tempfile
from pathlib import Path
from g1.training import split_labeled

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',required=True); p.add_argument('--labels',required=True)
    p.add_argument('--output',required=True); p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--embargo-ms',type=int,required=True); p.add_argument('--seed',type=int,default=7)
    a=p.parse_args(argv)
    with tempfile.TemporaryDirectory() as td:
        split_labeled(a.features,a.labels,td,a.embargo_ms)
        subprocess.run([sys.executable,str(Path(__file__).with_name('train_v13.py')),'--dataset',td,'--output',a.output,'--epochs',str(a.epochs),'--seed',str(a.seed)],check=True)

if __name__=='__main__': main()
