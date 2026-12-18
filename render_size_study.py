import sys
import json
from pathlib import Path
from math import cos,sin,pi
import numpy as np
import bpy
from mathutils import Vector

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.engine='BLENDER_WORKBENCH'
scene.render.threads_mode='FIXED'
scene.render.threads=2
scene.render.resolution_x=600
scene.render.resolution_y=570
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.film_transparent=True
shading=scene.display.shading
shading.light='STUDIO'
shading.studiolight_rotate_z=.20
shading.color_type='SINGLE'
shading.single_color=(.53,.62,.71)
shading.show_cavity=False
shading.show_shadows=False
shading.show_specular_highlight=True
scene.view_settings.view_transform='Standard'
cam=bpy.data.objects.new('Orthographic study camera',bpy.data.cameras.new('Orthographic'))
scene.collection.objects.link(cam)
scene.camera=cam
cam.data.type='ORTHO'
cam.data.ortho_scale=.69
target=Vector((0,-.100,1.171))
output = Path(sys.argv[-1]) if '--' in sys.argv else root/'size-renders'
output.mkdir(parents=True, exist_ok=True)
results = {}
for size in "AFMZ":
    with np.load(output/f'{size}.npz') as data:
        vertices, faces = data['vertices'], data['faces']
        results[size] = int(data['bmi'])
    a,b,c=np.moveaxis(vertices[faces],1,0)
    if np.einsum('ij,ij->',a,np.cross(b,c)) < 0:
        faces=faces[:,[0,2,1]]
    mesh=bpy.data.meshes.new('Character')
    mesh.from_pydata(vertices.tolist(),[],faces.tolist())
    mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype=bool))
    body=bpy.data.objects.new('Character',mesh)
    scene.collection.objects.link(body)
    for name,azimuth in (('front',0.),('45',pi/4),('side',pi/2),('rear',pi)):
        cam.location=target+Vector((3*sin(azimuth),-3*cos(azimuth),0.))
        cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
        out=output/f'{size}-{name}.png'
        scene.render.filepath=str(out)
        bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(body,do_unlink=True)
    bpy.data.meshes.remove(mesh)
(output/'bmi.json').write_text(json.dumps(results,indent=2)+'\n')
