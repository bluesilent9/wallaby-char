"""Check the released configuration limits and watertight study meshes."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from engine import ASSETS, Config, feasible, frame, masses, skin_bulk, skin_coordinates


def verify_limits():
    base = Config(height=163)
    valid = [cup for cup in range(26) if feasible(replace(base,cup=cup))]
    assert valid == list(range(14))
    z = replace(base,cup=25)
    assert all(not feasible(replace(z,bmi=bmi)) for bmi in range(25,30))
    assert feasible(replace(z,bmi=30))
    assert not feasible(replace(z,bmi=16))
    assert not feasible(replace(base,cup=12,fullness=180))
    assert masses(replace(base,cup=12))[5] < masses(replace(base,cup=0))[5]


def edge_counts(faces):
    edges = np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    return np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)


def edge_coordinates(points, edges):
    return {tuple(sorted((tuple(points[start]),tuple(points[end])))) for start,end in edges}


def verify_source_detail(points, faces, config):
    with np.load(ASSETS/'female.npz') as source:
        original=source['vertices']
        floor=original[:,2].min()
        stature=np.ptp(original[:,2])
        base=skin_coordinates(config,original,floor,stature)
        landmarks=skin_coordinates(config,source['landmarks'],floor,stature)
        joints=frame(config,dict(zip(source['landmark_names'],landmarks)))
        source_faces=source['faces']
        shape=skin_bulk(config,base,joints,source_faces).astype('f4')
    h=config.height/100
    terminal=(abs(shape[:,0])>.38*h)|(shape[:,2]<.075*h)|(shape[:,2]>.86*h)
    current=set(map(tuple,points))
    assert all(tuple(point) in current for point in shape[terminal]), 'The head or digit surface changed during chest extraction'
    source_edges,source_shares=edge_counts(source_faces)
    head_edges=source_edges[(source_shares==1)&(shape[source_edges,2]>.86*h).all(axis=1)]
    edges,shares=edge_counts(faces)
    assert (shares<=2).all(), 'The generated surface has nonmanifold edges'
    assert edge_coordinates(points,edges[shares==1])==edge_coordinates(shape,head_edges), (
        'Generated open edges differ from the source head openings'
    )


def verify_wrist_bridge(triangles, normals, height):
    for side in (-1, 1):
        plane = side*.346*height
        x = triangles[:,:,0]
        bridge = (x.min(axis=1)<plane) & (x.max(axis=1)>plane)
        section = triangles[bridge,:,1:]
        assert len(section), 'The wrist transition has no connecting faces'
        centre = section.mean(axis=(0,1))
        radial = section.mean(axis=1)-centre
        assert np.all(np.einsum('ij,ij->i',normals[bridge,1:],radial)>0), (
            'The wrist transition folds back through the arm or hand'
        )


def inspect_study(directory):
    rear_extensions = {}
    for name,bmi in zip("AFMZ",(25,25,25,30)):
        with np.load(directory/f"{name}.npz") as data:
            assert data["bmi"] == bmi
            points, faces = data["vertices"], data["faces"]
        verify_source_detail(points,faces,Config(height=163,cup=ord(name)-65,bmi=bmi))
        triangles = points[faces]
        area = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        assert np.isfinite(points).all() and np.linalg.norm(area,axis=1).min()>0
        verify_wrist_bridge(triangles,area,1.63)
        x,y,z = points.T
        region = (z>1.03)&(z<1.17)&(x>0)&(x<.32)
        slices = np.linspace(1.04,1.16,10)
        extensions = []
        for height in slices:
            local = region & (abs(z-height)<.012)
            front = x[local & (y<-.045)]
            back = x[local & (y>.015)]
            if len(front) and len(back):
                extensions.append(front.max()-back.max())
        rear_extensions[name] = max(extensions)
    assert rear_extensions["Z"] > rear_extensions["M"] > rear_extensions["A"]
    print("163 cm study passed surface integrity, wrist continuity, head and digit retention, size eligibility and lateral extension.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    args = parser.parse_args()
    verify_limits()
    inspect_study(args.study)
