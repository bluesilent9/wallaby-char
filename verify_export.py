import bpy
from mathutils import Vector
meshes=[bpy.data.objects['Wallaby Char']]
rigs=[o for o in bpy.context.scene.objects if o.type=='ARMATURE']
assert len(meshes)==len(rigs)==1
for name in ('Hair strands','Hair accessory preview'):
    item=bpy.data.objects[name]
    assert item.parent==rigs[0] and item.modifiers[0].object==rigs[0]
    assert item.vertex_groups.get('spine.006') and len(item.data.polygons)>0
hair=bpy.data.objects['Hair strands']
assert hair.data.uv_layers.get('Strand atlas')
bake=bpy.data.images['Baked strand pigment, roughness and coverage']
assert bake.packed_file and bake.size[0]>0 and bake.size[1]>0
assert len(rigs[0].data.bones)==55
assert meshes[0].modifiers[0].object==rigs[0]
assert all(v.groups for v in meshes[0].data.vertices)
assert meshes[0].data.uv_layers.active
skin=meshes[0].data.color_attributes['Skin texture']
assert skin.domain=='POINT' and len(skin.data)==len(meshes[0].data.vertices)
assert meshes[0].data.attributes.get('Skin rest coordinates')
assert meshes[0].data.attributes.get('Scalp look coordinates')
assert bpy.data.images['Baked scalp roots and skin'].packed_file
assert bpy.data.images['Baked skin microstructure'].packed_file
assert bpy.data.images['Wallaby eye material'].packed_file
assert meshes[0].data.attributes.get('Eye projection')
assert {p.material_index for p in meshes[0].data.polygons}=={0,1,2}
assert meshes[0].data.materials[0].node_tree.nodes.get('Bump')
assert bpy.context.scene.world.node_tree.nodes.get('Environment Texture').image.packed_file
assert bpy.context.scene.render.engine=='CYCLES'
dg=bpy.context.evaluated_depsgraph_get()
def vertex_location(i):
    return meshes[0].evaluated_get(dg).data.vertices[i].co.copy()
left=max(meshes[0].data.vertices,key=lambda v:v.co.x).index
right=min(meshes[0].data.vertices,key=lambda v:v.co.x).index
before_l,before_r=vertex_location(left),vertex_location(right)
bone=rigs[0].pose.bones['upper_arm.L']
bone.rotation_mode='XYZ'
bone.rotation_euler.x=.35
bpy.context.view_layer.update()
assert max((vertex_location(left)-before_l).length,(vertex_location(right)-before_r).length)>.02
assert min((vertex_location(left)-before_l).length,(vertex_location(right)-before_r).length)<.002
print('Native scene, packed HDRI, one skinned mesh, and arm deformation verified.')
