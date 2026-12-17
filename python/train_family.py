"""Train/refit all 100 models, or resume a verified subset of a family run."""
import argparse
import json
import os
from pathlib import Path

# Each process uses one numerical-library thread; avoid BLAS oversubscription.
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name] = '1'

from family_training import FamilySettings, run_family


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=root/'data/generated/hover_exp1_v1')
    parser.add_argument('--output',type=Path,default=root/'output/training/hover_family_v2')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--steps',type=int,nargs='+',help='Optional subset; default is all 100')
    args = parser.parse_args()
    decision = json.loads((root/'configs/hover_surrogate_family.json').read_text())
    settings = FamilySettings(**decision['settings'])
    result = run_family(args.dataset.resolve(),args.output.resolve(),settings,args.steps,args.workers)
    print(f"Family status: {result['status']}; {result['completed_segments']}/100 models committed.",flush=True)


if __name__=='__main__':
    main()
