# Blender Cycles reference for S12: a unit sphere under a uniform white world, one scattering vertex per path (max bounces 1 for the sphere: no other geometry), pixel = directional albedo.
import bpy, sys, struct, math, os
case = sys.argv[sys.argv.index('--') + 1]
out = sys.argv[sys.argv.index('--') + 2]
SIZE = 96
CASES = {
  'eon-s1':   dict(base=(0.8, 0.5, 0.2), metallic=0.0, rough=0.5, specular_level=0.0, diffuse_rough=1.0),
  'eon-s0.4': dict(base=(0.9, 0.9, 0.9), metallic=0.0, rough=0.5, specular_level=0.0, diffuse_rough=0.4),
  'eon-white': dict(base=(1.0, 1.0, 1.0), metallic=0.0, rough=0.5, specular_level=0.0, diffuse_rough=1.0),
  'lambert-ref': dict(base=(0.8, 0.5, 0.2), metallic=0.0, rough=0.5, specular_level=0.0, diffuse_rough=0.0),
  'coat-colour': dict(base=(0.8, 0.8, 0.8), metallic=0.0, rough=0.5, specular_level=0.0, coat=1.0, coat_rough=0.4, coat_tint=(0.9, 0.3, 0.1)),
  'coat-clear': dict(base=(0.8, 0.8, 0.8), metallic=0.0, rough=0.5, specular_level=0.0, coat=1.0, coat_rough=0.4, coat_tint=(1.0, 1.0, 1.0)),
  'f82-copper': dict(base=(0.95, 0.64, 0.54), metallic=1.0, rough=0.55, specular_level=0.5, spec_tint=(0.95, 0.75, 0.7)),
  'f82-neutral': dict(base=(0.95, 0.64, 0.54), metallic=1.0, rough=0.55, specular_level=0.5, spec_tint=(1.0, 1.0, 1.0)),
}
c = CASES[case]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = 512
sc.cycles.use_denoising = False
sc.cycles.max_bounces = 1
sc.cycles.diffuse_bounces = 1
sc.cycles.glossy_bounces = 1
sc.cycles.transmission_bounces = 0
sc.cycles.transparent_max_bounces = 0
sc.cycles.volume_bounces = 0
sc.cycles.sample_clamp_direct = 0
sc.cycles.sample_clamp_indirect = 0
sc.cycles.filter_width = 0.01
sc.render.resolution_x = SIZE
sc.render.resolution_y = SIZE
sc.render.resolution_percentage = 100
sc.view_settings.view_transform = 'Standard'
sc.view_settings.look = 'None'
sc.display_settings.display_device = 'sRGB'
sc.render.film_transparent = False
# world: uniform 1
w = bpy.data.worlds.new('w'); w.use_nodes = True
bg = w.node_tree.nodes['Background']; bg.inputs['Color'].default_value = (1, 1, 1, 1); bg.inputs['Strength'].default_value = 1.0
sc.world = w
bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=256, ring_count=128, location=(0, 0, 0))
ob = bpy.context.active_object
bpy.ops.object.shade_smooth()
mat = bpy.data.materials.new('m'); mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes['Principled BSDF']
bsdf.distribution = 'GGX'  # single-scatter GGX (the default 'Multiscatter GGX' adds energy our lobes do not model)
def setin(name, v):
    bsdf.inputs[name].default_value = v
setin('Base Color', (*c['base'], 1.0))
setin('Metallic', c['metallic'])
setin('Roughness', c['rough'])
setin('IOR', 1.5)
setin('Specular IOR Level', c['specular_level'])
if 'diffuse_rough' in c: setin('Diffuse Roughness', c['diffuse_rough'])
if 'spec_tint' in c: setin('Specular Tint', (*c['spec_tint'], 1.0))
if 'coat' in c:
    setin('Coat Weight', c['coat']); setin('Coat Roughness', c['coat_rough']); setin('Coat IOR', 1.5); setin('Coat Tint', (*c['coat_tint'], 1.0))
ob.data.materials.append(mat)
# camera at (0,0,4) looking at the origin, y fov 30 degrees
cam = bpy.data.cameras.new('cam'); cam.sensor_fit = 'VERTICAL'; cam.angle_y = math.radians(30); cam.sensor_height = 24
co = bpy.data.objects.new('cam', cam); sc.collection.objects.link(co); sc.camera = co
co.location = (0, 0, 4); co.rotation_euler = (0, 0, 0)
bpy.context.view_layer.update()
sc.render.image_settings.file_format = 'OPEN_EXR'
sc.render.filepath = out + '.exr'
bpy.ops.render.render(write_still=True)
img = bpy.data.images.load(out + '.exr')
px = list(img.pixels)  # RGBA, bottom row first
W, H = img.size
with open(out + '.pfm', 'wb') as f:
    f.write(b'PF\n%d %d\n-1.0\n' % (W, H))
    # PFM rows are bottom-to-top, like Blender's
    f.write(struct.pack('<%df' % (W * H * 3), *[px[(y * W + x) * 4 + ch] for y in range(H) for x in range(W) for ch in range(3)]))
print('wrote', out + '.pfm', W, H)
