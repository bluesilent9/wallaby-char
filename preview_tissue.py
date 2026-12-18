"""Regenerate the editor's low-poly standing previews from anatomy builds."""
from dataclasses import replace

import numpy as np

from distribution import FAT_DEFAULT, MUSCLE_DEFAULT, breast_region, regions
from engine import ASSETS, Config, generate
from motion import MotionRig


def labels_for(model,kind,female):
    vertices,faces,_,joints,_=model
    field=regions(vertices,joints,kind)
    labels=np.argmax(field[faces].mean(axis=1),axis=1)
    if kind=='fat' and female:
        contact=model.underside_contact
        breast=breast_region(vertices,joints,contact[1] if contact is not None else None)
        labels[breast[faces].mean(axis=1)>.59]=len(FAT_DEFAULT)
    return labels


def metrics(triangles,labels,count):
    result=np.zeros((count,3))
    for index in range(count):
        patch=triangles[labels==index].reshape(-1,3)
        if len(patch):
            result[index]=np.subtract(*np.percentile(patch,[92,8],axis=0))
    return np.maximum(result,.008)


def simplify(triangles,labels):
    # A vertex cluster never crosses a region seam. Left/right members
    # get their own centre so the gap remains visible at the hips.
    points=[]
    faces=[]
    groups=[]
    centres=[]
    for label in np.unique(labels):
        patch=triangles[labels==label]
        if label>=4:
            pieces=[patch[patch[:,:,0].mean(axis=1)<0],patch[patch[:,:,0].mean(axis=1)>=0]]
        else:
            pieces=[patch]
        for item in pieces:
            if not len(item):
                continue
            flat=item.reshape(-1,3)
            grid=np.floor(flat/.021).astype('i4')
            _,key=np.unique(grid,axis=0,return_inverse=True)
            count=np.bincount(key)
            vertices=np.column_stack([np.bincount(key,axis)/count for axis in flat.T])
            polys=np.unique(key.reshape(-1,3),axis=0)
            polys=polys[(polys[:,0]!=polys[:,1])&(polys[:,1]!=polys[:,2])&(polys[:,2]!=polys[:,0])]
            centre=np.median(flat,axis=0)
            vertices=centre+(vertices-centre)*np.array((.95,.97,.945))
            polys+=sum(len(v) for v in points)
            faces.append(polys)
            points.append(vertices)
            centres.append(np.broadcast_to(centre,vertices.shape))
            groups.append(np.full(len(vertices),label))
    return np.concatenate(points),np.concatenate(faces),np.concatenate(groups),np.concatenate(centres)


def build(config):
    print(config,flush=True)
    model=generate(config,lambda *_:None)
    return model, MotionRig(model,config).solve('stand')[model[1]]


def build_sex(sex):
    female=sex=='female'
    config=Config(sex=sex,height=163)
    model,triangles=build(config)
    result={}
    for kind,base in (('fat',FAT_DEFAULT),('muscle',MUSCLE_DEFAULT)):
        attribute=f'{kind}_distribution'
        labels=labels_for(model,kind,female)
        count=len(base)+(kind=='fat' and female)
        neutral=metrics(triangles,labels,count)
        amplitude=np.asarray([min(value//3,45) for value in base])
        signed=amplitude*np.where(np.arange(len(base))%2,1,-1)
        signed[2]-=signed.sum()
        ratios=[]
        for sign in (-1,1):
            target=tuple(int(x) for x in np.asarray(base)+sign*signed)
            changed,posed=build(replace(config,**{attribute:target}))
            ratios.append(metrics(posed,labels_for(changed,kind,female),count))
        gain=np.zeros((count,3))
        gain[:len(base)]=np.clip((ratios[1][:len(base)]-ratios[0][:len(base)])/
                                 (neutral[:len(base)]*2*signed[:,None]),0.,.009)
        result.update({f'{kind}_{key}':value.astype(dtype) for key,value,dtype in
                       zip(('vertices','faces','regions','centres','gain'),
                           (*simplify(triangles,labels),gain),('f4','i4','i4','f4','f4'))})
        if kind=='fat' and female:
            cups=[]
            for cup in (0,2,7,13,25):
                if cup==2:
                    cups.append(neutral[-1])
                    continue
                sample,posed=build(replace(config,cup=cup,bmi=30 if cup==25 else 25))
                cups.append(metrics(posed,labels_for(sample,kind,female),count)[-1])
            ratios=np.asarray(cups)/neutral[-1]
            result['cup_scale']=np.column_stack(((0,2,7,13,25),ratios)).astype('f4')
    np.savez_compressed(ASSETS/f'distribution-{sex}.npz',**result)


if __name__=='__main__':
    for sex in ('male','female'):
        build_sex(sex)
