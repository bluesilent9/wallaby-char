"""Run in Blender background mode for native scenes and Cycles preview."""
import json, sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector

mode, job_path = sys.argv[sys.argv.index('--')+1:]
job=json.loads(Path(job_path).read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.unit_settings.system='METRIC'
with np.load(job['mesh']) as data:
    vertices=data['vertices']
    faces=data['faces']
    hair=[(data[f'hair_vertices_{i}'],data[f'hair_faces_{i}'],colour,alpha)
          for i,(colour,alpha) in enumerate(job.get('hair',()))]
    hair_bake=(data['hair_atlas'],data['hair_uv']) if 'hair_atlas' in data else None
    scalp=(data['scalp_atlas'],data['scalp_coordinates']) if 'scalp_atlas' in data else None
    skin=data['skin'] if 'skin' in data else None
    skin_rest=data['skin_rest'] if 'skin_rest' in data else None
    skin_detail=data['skin_detail'] if 'skin_detail' in data else None
    skin_mask=data['skin_mask'] if 'skin_mask' in data else None
    preview_freckles=data['preview_freckles'] if 'preview_freckles' in data else None
    material_coords=data['material_coordinates'] if 'material_coordinates' in data else None
    material_regions=data['material_regions'] if 'material_regions' in data else None
    eye_atlas=data['eye_atlas'] if 'eye_atlas' in data else None
    if mode=='export':
        uv=data['uv']
        weights=data['weights']
mesh=bpy.data.meshes.new('Character surface')
mesh.from_pydata(vertices.tolist(),[],faces.tolist())
mesh.update()
if mode=='export':
    layer=mesh.uv_layers.new(name='UV Map')
    layer.uv.foreach_set('vector',uv.reshape(-1))
mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype=bool))
body=bpy.data.objects.new('Wallaby Char',mesh)
scene.collection.objects.link(body)
scene['builder_configuration']=json.dumps(job['config'])
mat=bpy.data.materials.new('Neutral clay')
mat.diffuse_color=(.54,.62,.70,1.)
mat.use_nodes=True
shader=mat.node_tree.nodes.get('Principled BSDF')
shader.inputs['Base Color'].default_value=(.36,.43,.52,1.)
shader.inputs['Roughness'].default_value=.48
if skin is not None:
    mat.name='Skin · Wallaby Char'
    mat.diffuse_color=(*skin[:,:3].mean(axis=0),1.)
    attribute=mesh.color_attributes.new(name='Skin texture',type='FLOAT_COLOR',domain='POINT')
    attribute.data.foreach_set('color',skin.ravel())
    rest=mesh.attributes.new(name='Skin rest coordinates',type='FLOAT_VECTOR',domain='POINT')
    rest.data.foreach_set('vector',skin_rest.ravel())
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    pigment=nodes.new('ShaderNodeVertexColor')
    pigment.layer_name=attribute.name
    links.new(pigment.outputs['Color'],shader.inputs['Base Color'])
    links.new(pigment.outputs['Alpha'],shader.inputs['Roughness'])
    reference=nodes.new('ShaderNodeAttribute')
    reference.attribute_name=rest.name
    base_socket=pigment.outputs['Color']
    rough_socket=pigment.outputs['Alpha']
    if skin_detail is not None:
        tile=bpy.data.images.new('Baked skin microstructure',skin_detail.shape[1],skin_detail.shape[0],alpha=True)
        tile.colorspace_settings.name='Non-Color'
        tile.alpha_mode='CHANNEL_PACKED'
        tile.pixels.foreach_set(skin_detail.ravel().astype('f4')/255)
        tile.pack()
        scale=nodes.new('ShaderNodeVectorMath')
        scale.operation='SCALE'
        scale.inputs['Scale'].default_value=34.
        links.new(reference.outputs['Vector'],scale.inputs[0])
        detail=nodes.new('ShaderNodeTexImage')
        detail.image=tile
        detail.projection='BOX'
        detail.projection_blend=.3
        links.new(scale.outputs['Vector'],detail.inputs['Vector'])
        channels=nodes.new('ShaderNodeSeparateColor')
        links.new(detail.outputs['Color'],channels.inputs[0])
        pigment_variation=nodes.new('ShaderNodeMapRange')
        pigment_variation.inputs['To Min'].default_value=.96
        pigment_variation.inputs['To Max'].default_value=1.04
        links.new(channels.outputs['Red'],pigment_variation.inputs[0])
        mixed=nodes.new('ShaderNodeMixRGB')
        mixed.blend_type='MULTIPLY'
        mixed.inputs[0].default_value=1.
        links.new(base_socket,mixed.inputs[1])
        links.new(pigment_variation.outputs[0],mixed.inputs[2])
        base_socket=mixed.outputs[0]
        links.new(base_socket,shader.inputs['Base Color'])
        variation=nodes.new('ShaderNodeMapRange')
        variation.inputs['To Min'].default_value=-.06
        variation.inputs['To Max'].default_value=.06
        links.new(channels.outputs['Green'],variation.inputs[0])
        rough=nodes.new('ShaderNodeMath')
        rough.operation='ADD'
        links.new(rough_socket,rough.inputs[0])
        links.new(variation.outputs[0],rough.inputs[1])
        rough_socket=rough.outputs[0]
        links.new(rough_socket,shader.inputs['Roughness'])
        bump=nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value=.16
        bump.inputs['Distance'].default_value=.00018
        links.new(channels.outputs['Blue'],bump.inputs['Height'])
        links.new(bump.outputs['Normal'],shader.inputs['Normal'])
        shader.inputs['Subsurface Weight'].default_value=.075
    else:
        bump=None
    if preview_freckles is not None:
        tile=bpy.data.images.new('Preview freckle pattern',preview_freckles.shape[1],preview_freckles.shape[0],alpha=True)
        tile.colorspace_settings.name='Non-Color'
        tile.alpha_mode='CHANNEL_PACKED'
        tile.pixels.foreach_set(preview_freckles.ravel().astype('f4')/255)
        tile.pack()
    if skin_mask is not None and (skin_detail is not None or preview_freckles is not None):
        mask=mesh.attributes.new(name='Skin freckle coverage',type='FLOAT',domain='POINT')
        mask.data.foreach_set('value',skin_mask)
        field=nodes.new('ShaderNodeAttribute')
        field.attribute_name=mask.name
        freckle_scale=nodes.new('ShaderNodeVectorMath')
        freckle_scale.operation='SCALE'
        freckle_scale.inputs['Scale'].default_value=4.
        links.new(reference.outputs['Vector'],freckle_scale.inputs[0])
        dots=nodes.new('ShaderNodeTexImage')
        dots.image=tile
        dots.projection='BOX'
        dots.projection_blend=.2
        links.new(freckle_scale.outputs['Vector'],dots.inputs['Vector'])
        threshold=nodes.new('ShaderNodeMath')
        threshold.operation='MULTIPLY_ADD'
        links.new(field.outputs['Fac'],threshold.inputs[0])
        threshold.inputs[1].default_value=-.92
        threshold.inputs[2].default_value=1.
        intensity=nodes.new('ShaderNodeMapRange')
        intensity.interpolation_type='SMOOTHSTEP'
        links.new(dots.outputs['Alpha'],intensity.inputs['Value'])
        links.new(threshold.outputs[0],intensity.inputs['From Min'])
        intensity.inputs['From Max'].default_value=1.
        coverage=nodes.new('ShaderNodeMath')
        coverage.operation='MULTIPLY'
        links.new(field.outputs['Fac'],coverage.inputs[0])
        links.new(intensity.outputs[0],coverage.inputs[1])
        freckles=nodes.new('ShaderNodeMixRGB')
        freckles.blend_type='MULTIPLY'
        freckles.inputs[2].default_value=(.57,.40,.31,1.)
        links.new(coverage.outputs[0],freckles.inputs[0])
        links.new(base_socket,freckles.inputs[1])
        base_socket=freckles.outputs[0]
        links.new(base_socket,shader.inputs['Base Color'])
    if scalp is not None:
        atlas,coordinates=scalp
        roots=mesh.attributes.new(name='Scalp look coordinates',type='FLOAT_VECTOR',domain='POINT')
        roots.data.foreach_set('vector',coordinates.ravel())
        image=bpy.data.images.new('Baked scalp roots and skin',atlas.shape[1],atlas.shape[0],alpha=True)
        image.colorspace_settings.name='Non-Color'
        image.alpha_mode='CHANNEL_PACKED'
        image.pixels.foreach_set(atlas.ravel().astype('f4')/255)
        image.pack()
        mapping=nodes.new('ShaderNodeAttribute')
        mapping.attribute_name=roots.name
        texture=nodes.new('ShaderNodeTexImage')
        texture.image=image
        texture.extension='EXTEND'
        links.new(mapping.outputs['Vector'],texture.inputs['Vector'])
        channels=nodes.new('ShaderNodeSeparateColor')
        links.new(texture.outputs['Color'],channels.inputs[0])
        mask=nodes.new('ShaderNodeSeparateXYZ')
        links.new(mapping.outputs['Vector'],mask.inputs[0])
        coverage=nodes.new('ShaderNodeMath')
        coverage.operation='MULTIPLY'
        links.new(mask.outputs['Z'],coverage.inputs[0])
        links.new(texture.outputs['Alpha'],coverage.inputs[1])

        body_pores=nodes.new('ShaderNodeMapRange')
        body_pores.inputs['To Min'].default_value=.18
        body_pores.inputs['To Max'].default_value=0.
        links.new(mask.outputs['Z'],body_pores.inputs['Value'])
        if bump is not None:
            links.new(body_pores.outputs[0],bump.inputs['Strength'])

        bare_variation=nodes.new('ShaderNodeMapRange')
        bare_variation.inputs['To Min'].default_value=.94
        bare_variation.inputs['To Max'].default_value=1.06
        links.new(channels.outputs['Blue'],bare_variation.inputs['Value'])
        bare_color=nodes.new('ShaderNodeMixRGB')
        bare_color.blend_type='MULTIPLY'
        links.new(mask.outputs['Z'],bare_color.inputs[0])
        links.new(base_socket,bare_color.inputs[1])
        links.new(bare_variation.outputs[0],bare_color.inputs[2])

        tint=nodes.new('ShaderNodeMixRGB')
        tint.blend_type='MULTIPLY'
        tint.inputs[0].default_value=1.
        tint.inputs[1].default_value=(*job['scalp_colour'],1.)
        links.new(channels.outputs['Red'],tint.inputs[2])
        base=nodes.new('ShaderNodeMixRGB')
        links.new(coverage.outputs[0],base.inputs[0])
        links.new(bare_color.outputs[0],base.inputs[1])
        links.new(tint.outputs[0],base.inputs[2])
        links.new(base.outputs[0],shader.inputs['Base Color'])
        scalp_roughness=nodes.new('ShaderNodeMapRange')
        scalp_roughness.inputs['To Min'].default_value=.43
        scalp_roughness.inputs['To Max'].default_value=.55
        links.new(channels.outputs['Blue'],scalp_roughness.inputs['Value'])
        bare_roughness=nodes.new('ShaderNodeMixRGB')
        links.new(mask.outputs['Z'],bare_roughness.inputs[0])
        links.new(rough_socket,bare_roughness.inputs[1])
        links.new(scalp_roughness.outputs[0],bare_roughness.inputs[2])
        roughness=nodes.new('ShaderNodeMixRGB')
        links.new(coverage.outputs[0],roughness.inputs[0])
        links.new(bare_roughness.outputs[0],roughness.inputs[1])
        links.new(channels.outputs['Green'],roughness.inputs[2])
        links.new(roughness.outputs[0],shader.inputs['Roughness'])
mesh.materials.append(mat)
if material_coords is not None and material_regions is not None:
    coordinate=mesh.attributes.new(name='Eye projection',type='FLOAT_VECTOR',domain='POINT')
    coordinate.data.foreach_set('vector',material_coords.ravel())
    solid=bpy.data.materials.new('Inverted complexion · mouth and nails')
    solid.use_nodes=True
    nodes,links=solid.node_tree.nodes,solid.node_tree.links
    surface=nodes.get('Principled BSDF')
    pigment=nodes.new('ShaderNodeVertexColor')
    pigment.layer_name='Skin texture'
    links.new(pigment.outputs['Color'],surface.inputs['Base Color'])
    surface.inputs['Roughness'].default_value=.48
    mesh.materials.append(solid)
    eye=solid.copy()
    eye.name='Eyes · unset' if eye_atlas is None else 'Eyes · procedural'
    mesh.materials.append(eye)
    if eye_atlas is not None:
        image=bpy.data.images.new('Wallaby eye material',eye_atlas.shape[1],eye_atlas.shape[0],alpha=True)
        image.pixels.foreach_set(eye_atlas.ravel().astype('f4')/255)
        image.pack()
        nodes,links=eye.node_tree.nodes,eye.node_tree.links
        uv=nodes.new('ShaderNodeAttribute')
        uv.attribute_name=coordinate.name
        texture=nodes.new('ShaderNodeTexImage')
        texture.image=image
        texture.extension='EXTEND'
        links.new(uv.outputs['Vector'],texture.inputs['Vector'])
        surface=nodes.get('Principled BSDF')
        links.new(texture.outputs['Color'],surface.inputs['Base Color'])
        surface.inputs['Roughness'].default_value=.20
    indices=np.zeros(len(faces),dtype='i4')
    indices[np.isin(material_regions,(7,8,9,10))]=1
    indices[np.isin(material_regions,(3,4,5,6))]=2
    mesh.polygons.foreach_set('material_index',indices)
if mode=='export':
    skeleton=bpy.data.armatures.new('Wallaby rig')
    rig=bpy.data.objects.new('Wallaby rig',skeleton)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active=rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    joints=job['joints']
    for name,(parent,a,b,radius) in joints.items():
        bone=skeleton.edit_bones.new(name)
        bone.head=a
        bone.tail=b
        if parent:
            bone.parent=skeleton.edit_bones[parent]
            bone.use_connect=(bone.parent.tail-bone.head).length<1e-6
    bpy.ops.object.mode_set(mode='OBJECT')
    groups=[body.vertex_groups.new(name=name) for name in joints]
    for i,j in zip(*np.where(weights>.0001)):
        groups[j].add([int(i)],float(weights[i,j]),'REPLACE')
    body.parent=rig
    modifier=body.modifiers.new('Wallaby deformation','ARMATURE')
    modifier.object=rig
    modifier.use_deform_preserve_volume=True

for index,(points,triangles,colour,alpha) in enumerate(hair):
    name='Hair strands' if index==0 else 'Hair accessory preview'
    strand_mesh=bpy.data.meshes.new(name)
    strand_mesh.from_pydata(points.tolist(),[],triangles.tolist())
    strand_mesh.polygons.foreach_set('use_smooth',np.ones(len(triangles),bool))
    strands=bpy.data.objects.new(name,strand_mesh)
    scene.collection.objects.link(strands)
    material=bpy.data.materials.new(name)
    material.diffuse_color=(*colour,alpha)
    material.use_nodes=True
    surface=material.node_tree.nodes.get('Principled BSDF')
    surface.inputs['Base Color'].default_value=(*colour,1.)
    surface.inputs['Alpha'].default_value=alpha
    surface.inputs['Roughness'].default_value=.42
    if index==0 and hair_bake is not None:
        atlas,coords=hair_bake
        rows,columns,_=atlas.shape
        image=bpy.data.images.new('Baked strand pigment, roughness and coverage',columns,rows,alpha=True)
        image.colorspace_settings.name='Non-Color'
        image.alpha_mode='CHANNEL_PACKED'
        image.pixels.foreach_set(atlas.reshape(-1).astype('f4')/255)
        image.pack()
        uv_layer=strand_mesh.uv_layers.new(name='Strand atlas')
        corners=np.empty(len(strand_mesh.loops),dtype='i4')
        strand_mesh.loops.foreach_get('vertex_index',corners)
        uv_layer.uv.foreach_set('vector',coords[corners].reshape(-1))
        nodes=material.node_tree.nodes
        links=material.node_tree.links
        texture=nodes.new('ShaderNodeTexImage')
        texture.image=image
        texture.extension='EXTEND'
        data_channels=nodes.new('ShaderNodeSeparateColor')
        links.new(texture.outputs['Color'],data_channels.inputs[0])
        tint=nodes.new('ShaderNodeMixRGB')
        tint.blend_type='MULTIPLY'
        tint.inputs[0].default_value=1.
        tint.inputs[1].default_value=(*colour,1.)
        links.new(data_channels.outputs[0],tint.inputs[2])
        links.new(tint.outputs[0],surface.inputs['Base Color'])
        links.new(data_channels.outputs[1],surface.inputs['Roughness'])
        links.new(texture.outputs['Alpha'],surface.inputs['Alpha'])
        if 'Anisotropic IOR Level' in surface.inputs:
            surface.inputs['Anisotropic IOR Level'].default_value=.48
    strand_mesh.materials.append(material)
    if mode=='export':
        strands.parent=rig
        group=strands.vertex_groups.new(name='spine.006')
        group.add(list(range(len(points))),1.,'REPLACE')
        deformation=strands.modifiers.new('Scalp attachment','ARMATURE')
        deformation.object=rig

world=bpy.data.worlds.new('Indoor studio')
world.use_nodes=True
bg=world.node_tree.nodes.get('Background')
texture=world.node_tree.nodes.new('ShaderNodeTexEnvironment')
texture.image=bpy.data.images.load(job['hdri'])
if mode=='export':
    texture.image.pack()
world.node_tree.links.new(texture.outputs['Color'],bg.inputs['Color'])
bg.inputs['Strength'].default_value=.85
scene.world=world
camera=bpy.data.objects.new('Study Camera',bpy.data.cameras.new('Study Camera'))
scene.collection.objects.link(camera)
scene.camera=camera
camera.data.sensor_fit='VERTICAL'
camera.data.sensor_height=24.
camera.data.lens=24./(2*np.tan(np.radians(36.)/2))
camera.location=job['eye']
camera.rotation_euler=(Vector(job['target'])-camera.location).to_track_quat('-Z','Y').to_euler()
scene.render.engine='CYCLES'
scene.cycles.device='CPU'
scene.cycles.samples=16
scene.cycles.use_denoising=True
scene.cycles.max_bounces=5
scene.render.threads_mode='FIXED'
scene.render.threads=2
scene.render.resolution_x,scene.render.resolution_y=job['resolution']
scene.render.resolution_percentage=100
scene.render.film_transparent=True
if mode=='render':
    scene.render.image_settings.file_format='PNG'
    output=Path(job['output'])
    scene.render.use_persistent_data=True
    for samples,resolution,bounces in ((1,16,2),(4,65,4),(16,100,5)):
        scene.cycles.samples=samples
        scene.cycles.max_bounces=bounces
        scene.cycles.use_denoising=samples>1
        scene.render.resolution_percentage=resolution
        staging=output.with_name(f'working-{samples}.png')
        scene.render.filepath=str(staging)
        bpy.ops.render.render(write_still=True)
        staging.replace(output if samples==16 else output.with_name(f'preview-{samples}.png'))
else:
    bpy.context.view_layer.objects.active=body
    bpy.ops.object.select_all(action='DESELECT')
    body.select_set(True)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                region=area.spaces.active.region_3d
                region.view_rotation=camera.rotation_euler.to_quaternion()
                region.view_location=job['target']
                region.view_distance=(camera.location-Vector(job['target'])).length
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=job['output'],compress=True)
print('WALLABY_SUCCESS',flush=True)
