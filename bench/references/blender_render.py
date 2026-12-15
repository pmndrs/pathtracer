"""Render a `blender.json` scene (bench/exporters/blender.ts) with Blender Cycles (CPU) to a PFM.

usage (headless; the thread count goes BEFORE -P):
  Blender -b -noaudio -t 8 -P bench/references/blender_render.py -- <blender.json> <out.pfm> <spp> [seed] [key=value ...]
keys: vb=<volume_bounces> mb=<max_bounces> minb=<min_bounces> sun=<multiplier on the strength, default 1> calibrate=1 (ignore the scene: diffuse plane under a unit sun)
Prints one line starting with `BLENDER_RESULT ` followed by JSON (version, seconds, settings, mean). Cycles is run as a reference renderer only (GPL; no Blender
source is read). Our frame (right-handed, +Y up) maps into Blender's Z-up world by the proper rotation (x, y, z) -> (x, -z, y).
"""
import json
import math
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

# Cycles sun strength S is an irradiance in W/m^2 as ours: `calibrate=1` (a white Diffuse BSDF plane under strength pi / ... ) reads radiance 0.31831 = 1 / pi for strength 1,
# so strength = our irradiance E exactly (a white plane then has radiance E / pi in both).
argv = sys.argv[sys.argv.index('--') + 1:]
scene_path, out_path, spp = argv[0], argv[1], int(argv[2])
seed = int(argv[3]) if len(argv) > 3 and '=' not in argv[3] else 0
kv = dict(a.split('=', 1) for a in argv if '=' in a)


def P(v):
    return Vector((v[0], -v[2], v[1]))


def write_pfm(path, img):
    img = np.asarray(img, dtype='<f4')
    h, w, c = img.shape
    assert c == 3
    with open(path, 'wb') as f:
        f.write(f'PF\n{w} {h}\n-1.0\n'.encode('latin1'))
        f.write(np.ascontiguousarray(img).tobytes())  # rows are already bottom-to-top (Blender's buffer order)


def look_matrix(pos, target, up):
    f = (target - pos).normalized()
    r = f.cross(up).normalized()
    u = r.cross(f)
    m = Matrix(((r.x, u.x, -f.x, pos.x), (r.y, u.y, -f.y, pos.y), (r.z, u.z, -f.z, pos.z), (0, 0, 0, 1)))
    return m


def new_node(nt, kind, **props):
    n = nt.nodes.new(kind)
    for k, v in props.items():
        setattr(n, k, v)
    return n


def volume_material(name, medium):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.target = 'CYCLES'
    sigma_a, sigma_s = medium['sigmaA'][0], medium['sigmaS'][0]
    shaders = []
    if sigma_a > 0:
        ab = nt.nodes.new('ShaderNodeVolumeAbsorption')
        ab.inputs['Color'].default_value = (0, 0, 0, 1)  # sigma_a = (1 - Color) * Density
        ab.inputs['Density'].default_value = sigma_a
        shaders.append(ab)
    lobes = medium['phase']['lobes']
    scat = []
    for lobe in lobes:
        n = nt.nodes.new('ShaderNodeVolumeScatter')
        n.phase = lobe['phase']
        n.inputs['Color'].default_value = (1, 1, 1, 1)
        n.inputs['Density'].default_value = sigma_s
        if lobe['phase'] == 'HENYEY_GREENSTEIN':
            n.inputs['Anisotropy'].default_value = lobe['g']
        elif lobe['phase'] == 'DRAINE':
            n.inputs['Anisotropy'].default_value = lobe['g']
            n.inputs['Alpha'].default_value = lobe['alpha']
        elif lobe['phase'] == 'MIE':
            n.inputs['Diameter'].default_value = lobe['diameter']
        scat.append((n, lobe['weight']))
    if sigma_s > 0:
        cur, cur_w = scat[0]
        for n, w in scat[1:]:  # a chain of Mix Shaders: Fac is the weight of the SECOND input
            mix = nt.nodes.new('ShaderNodeMixShader')
            mix.inputs['Fac'].default_value = w / (cur_w + w)
            nt.links.new(cur.outputs[0] if cur.outputs else cur.outputs['Volume'], mix.inputs[1])
            nt.links.new(n.outputs[0], mix.inputs[2])
            cur, cur_w = mix, cur_w + w
        shaders.append(cur)
    tip = shaders[0]
    for s in shaders[1:]:
        add = nt.nodes.new('ShaderNodeAddShader')
        nt.links.new(tip.outputs[0], add.inputs[0])
        nt.links.new(s.outputs[0], add.inputs[1])
        tip = add
    nt.links.new(tip.outputs[0], out.inputs['Volume'])
    mat.cycles.volume_sampling = 'DISTANCE'  # unbiased free-flight (distance) sampling; no ray marching for a homogeneous volume
    return mat


def build(desc, calibrate):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    cy = sc.cycles
    cy.device = 'CPU'
    film = desc['film']
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = film['width'], film['height'], 100
    sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1.0
    sc.render.film_transparent = False
    cy.pixel_filter_type = 'BOX'
    cy.filter_width = 1.0
    cy.samples = spp
    cy.seed = seed
    cy.use_animated_seed = False
    cy.use_adaptive_sampling = False
    cy.use_denoising = False
    cy.sample_clamp_direct = 0.0
    cy.sample_clamp_indirect = 0.0
    cy.light_sampling_threshold = 0.0
    cy.use_light_tree = False
    cy.film_exposure = 1.0
    sc.view_settings.view_transform = 'Standard'
    sc.view_settings.look = 'None'
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    max_depth = desc['maxDepth']
    # Cycles' bounce counters: `volume_bounces` counts scattering events AFTER the first one (0 = single scattering with NEE); max_bounces caps the whole path.
    vb = int(kv.get('vb', max(max_depth - 1, 0)))
    mb = int(kv.get('mb', max_depth))
    cy.max_bounces = mb
    cy.volume_bounces = vb
    cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = mb
    cy.transparent_max_bounces = 1024
    cy.min_light_bounces = int(kv.get('minb', 0))
    cy.volume_max_steps = 1024
    # world
    world = bpy.data.worlds.new('world')
    world.use_nodes = True
    sc.world = world
    bg = world.node_tree.nodes['Background']
    env = desc['environment']
    if env['type'] == 'uniform':
        bg.inputs['Color'].default_value = (*env['radiance'], 1.0)
        bg.inputs['Strength'].default_value = 1.0
    else:
        bg.inputs['Color'].default_value = (0, 0, 0, 1)
    # camera
    cam = desc['camera']
    cd = bpy.data.cameras.new('cam')
    cd.type = 'PERSP'
    cd.sensor_fit = 'VERTICAL'
    cd.sensor_height = 24.0
    cd.lens = 12.0 / math.tan(math.radians(cam['yFovDeg']) / 2)
    cd.clip_start, cd.clip_end = 1e-4, 1e5
    co = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(co)
    co.matrix_world = look_matrix(P(cam['position']), P(cam['target']), P(cam['up']))
    sc.camera = co
    # lights
    for i, l in enumerate(desc['lights']):
        ld = bpy.data.lights.new(f'sun{i}', 'SUN')
        ld.angle = 0.0
        ld.color = (1, 1, 1)
        ld.energy = float(kv.get('sun', 1.0)) * l['irradiance'][0]
        lo = bpy.data.objects.new(f'sun{i}', ld)
        sc.collection.objects.link(lo)
        lo.rotation_euler = P(l['direction']).to_track_quat('-Z', 'Y').to_euler()
    # media + boundary meshes
    mats = {name: volume_material(name, m) for name, m in desc['media'].items()}
    for m in desc['meshes']:
        me = bpy.data.meshes.new(m['name'])
        pos = [P(m['positions'][i:i + 3]) for i in range(0, len(m['positions']), 3)]
        idx = m['indices']
        me.from_pydata([tuple(p) for p in pos], [], [tuple(idx[i:i + 3]) for i in range(0, len(idx), 3)])
        me.update()
        ob = bpy.data.objects.new(m['name'], me)
        sc.collection.objects.link(ob)
        ob.data.materials.append(mats[m['medium']])
    return sc


def calibration_scene():
    return {'film': {'width': 8, 'height': 8}, 'maxDepth': 1, 'environment': {'type': 'none'}, 'camera': {'position': [0, 5, 0], 'target': [0, 0, 0], 'up': [0, 0, -1], 'yFovDeg': 1},
            'lights': [{'direction': [0, -1, 0], 'irradiance': [1.0, 1.0, 1.0]}], 'media': {}, 'meshes': []}


def main():
    calibrate = kv.get('calibrate') == '1'
    desc = calibration_scene() if calibrate else json.load(open(scene_path))
    sc = build(desc, calibrate)
    if calibrate:  # a white diffuse plane facing the sun
        me = bpy.data.meshes.new('plane')
        me.from_pydata([(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)], [], [(0, 1, 2, 3)])
        ob = bpy.data.objects.new('plane', me)
        sc.collection.objects.link(ob)
        mat = bpy.data.materials.new('white')
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        d = nt.nodes.new('ShaderNodeBsdfDiffuse')
        d.inputs['Color'].default_value = (1, 1, 1, 1)
        o = nt.nodes.new('ShaderNodeOutputMaterial')
        nt.links.new(d.outputs[0], o.inputs['Surface'])
        ob.data.materials.append(mat)
    exr = out_path + '.exr'
    sc.render.filepath = exr
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '32'
    sc.render.image_settings.color_mode = 'RGB'
    sc.render.image_settings.exr_codec = 'NONE'
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    seconds = time.time() - t0
    img = bpy.data.images.load(exr)
    img.colorspace_settings.name = 'Non-Color'
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, img.channels)[..., :3]
    write_pfm(out_path, px)
    import os
    os.remove(exr)
    mean = [float(x) for x in px.reshape(-1, 3).mean(axis=0)]
    print('BLENDER_RESULT ' + json.dumps({'blender': bpy.app.version_string, 'seconds': seconds, 'spp': spp, 'seed': seed, 'mean': mean, 'nonFinite': int((~np.isfinite(px)).sum()),
                                           'settings': {'max_bounces': sc.cycles.max_bounces, 'volume_bounces': sc.cycles.volume_bounces, 'min_bounces': sc.cycles.min_light_bounces, 'threads': sc.render.threads}}))


main()
