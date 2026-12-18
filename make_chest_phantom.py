"""Store the FEM topology and material fractions used by the builder."""
import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("benchmark_mesh", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
with np.load(args.benchmark_mesh) as source:
    keys = ('rest','tets','tissue_mix','skin','attachment','fibers')
    data = {key: source[key].astype('f4' if source[key].dtype.kind == 'f' else 'i4') for key in keys}
    np.savez_compressed(args.destination,**data)
