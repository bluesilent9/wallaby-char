import bpy, numpy as np, sys
from pathlib import Path
sex, target = sys.argv[-2:]
obj = bpy.data.objects['mb_'+sex]
me = obj.data
me.calc_loop_triangles()
v=np.array([tuple(x.co) for x in me.vertices],dtype='f4')
print(v.min(0),v.max(0))
print([(m.name if m else None, sum(p.material_index==i for p in me.polygons)) for i,m in enumerate(me.materials)])
print(v[np.argmax(v[:,2])])
faces=np.array([t.vertices[:] for t in me.loop_triangles],dtype='i4')
material_regions=np.array([me.polygons[t.polygon_index].material_index for t in me.loop_triangles],dtype='u1')
uv_layer=me.uv_layers.active
uv=np.array([[tuple(uv_layer.data[i].uv) for i in t.loops] for t in me.loop_triangles],dtype='f4')
# Remove unused vertices while preserving per-corner UV seams.
used, indices = np.unique(faces,return_inverse=True)
catalog=Path(bpy.data.filepath).parent
joint_path=catalog/'joints'/('original.npz' if sex=='female' else 'regular.npz')
def unpack(path):
    with np.load(path) as data:
        names=bytes(data['names']).decode().split('\0')
        offset=0
        for name,count in zip(names,data['cnt']):
            count=int(count)
            yield name,data['idx'][offset:offset+count],data['weights'][offset:offset+count]
            offset+=count
landmarks={key:np.average(v[idx],axis=0,weights=weights) for key,idx,weights in unpack(joint_path) if abs(weights.sum())>1e-8}
weight_names=[]; weight_maps=[]
for name,ids,values in unpack(catalog/'weights'/'gaming.npz'):
    weight_names.append(name)
    row=np.zeros(len(v),dtype='f4')
    row[ids]=values
    weight_maps.append(row[used])
np.savez_compressed(Path(target).resolve(),vertices=v[used],faces=indices.reshape(-1,3).astype('i4'),uv=uv,
                    landmarks=np.stack(list(landmarks.values())),landmark_names=np.array(list(landmarks)),
                    weights=np.stack(weight_maps,axis=1),weight_names=np.array(weight_names),material_regions=material_regions)
