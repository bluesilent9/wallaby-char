"""Convert a FDA VICTRE MetaImage into a bounded, labelled sample grid."""
import argparse
import gzip
from pathlib import Path

import numpy as np


def sample(header, destination, step):
    fields = dict(line.strip().split(" = ", 1) for line in header.read_text().splitlines() if " = " in line)
    if fields["ElementType"] != "MET_UCHAR" or fields["NDims"] != "3" or step < 1:
        raise ValueError("Expected a 3D unsigned-byte image and a positive stride")
    nx, ny, nz = map(int, fields["DimSize"].split())
    spacing = np.fromstring(fields["ElementSpacing"], sep=" ")
    origin = np.fromstring(fields["Offset"], sep=" ")
    source = header.with_name(fields["ElementDataFile"] + ".gz")
    labels = np.empty((len(range(0, nz, step)), len(range(0, ny, step)), len(range(0, nx, step))), dtype=np.uint8)
    with gzip.open(source, "rb") as data:
        for z in range(nz):
            plane = data.read(nx * ny)
            if len(plane) != nx * ny:
                raise ValueError(f"Truncated voxel plane {z}")
            if z % step == 0:
                labels[z // step] = np.frombuffer(plane, dtype=np.uint8).reshape(ny, nx)[::step, ::step]
        if data.read(1):
            raise ValueError("Trailing data beyond the declared image size")
    np.savez_compressed(destination, labels=labels, spacing_mm=spacing*step, origin_mm=origin, stride=step)
    unique, counts = np.unique(labels, return_counts=True)
    print(dict(zip(unique.tolist(), counts.tolist())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("header", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()
    sample(args.header, args.destination, args.stride)
