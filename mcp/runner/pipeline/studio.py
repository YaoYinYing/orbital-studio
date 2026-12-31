"""Build a self-contained Blender Cycles scene from display meshes.

Ported from the verified OrbitalStudio ``studio.py`` (studio v3 of this project).
All material, light, world and colour-node decisions are unchanged. Ported
changes, all parameter-driven:

* ``--camera fixed|turntable|rock`` replaces the fixed/turntable flag.
  ``rock`` is a PyMOL-style wobble about the vertical screen axis.
* display samples are spread evenly over ``--duration`` x ``--fps`` render frames.
  The reference keyed 76 samples at frames 1..76, so a 20 s animation played the
  path in its first 2.5 s and mirrored afterwards.
* lobe visibility windows partition the timeline instead of switching on single
  frames, so stretched timing cannot show two lobe sets at once or none at all.
* ``--mode stills|preview|production`` selects the automatic orthographic frame:
  a still is framed around the molecule radius (4.1 r) even when it renders the
  first frame of a long display sequence, an animation keeps the 15.4 A frame.

Run in background mode through Blender:
    blender -b --factory-startup --python studio.py -- MESHES OUTPUT [options]
"""
import argparse
import sys
from pathlib import Path
from math import radians, tau

import numpy as np
import bpy
from mathutils import Vector


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('meshes', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--tilt', type=float, default=-43, help='Y-axis staging angle in degrees')
    p.add_argument('--pitch', type=float, default=21)
    p.add_argument('--azimuth', type=float, default=-14)
    p.add_argument('--samples', type=int, default=192)
    p.add_argument('--preview', type=int, default=0, help='Render the specified frame to a sibling PNG')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--opacity', type=float, default=.32)
    p.add_argument('--scale', type=float, default=0, help='Override the orthographic width in angstroms')
    p.add_argument('--style', choices=['studio', 'glass', 'opaque'], default='studio')
    p.add_argument('--mode', choices=['stills', 'preview', 'production'], default='preview',
                   help='Render mode; decides the automatic orthographic frame when --scale is 0')
    p.add_argument('--camera', choices=['fixed', 'turntable', 'rock'], default='fixed')
    p.add_argument('--rock-angle', type=float, default=12.0, help='Rock amplitude in degrees')
    p.add_argument('--duration', type=float, default=10.0)
    p.add_argument('--fps', type=int, default=30)
    return p.parse_args(sys.argv[sys.argv.index('--') + 1:])


args = parse_args()
if not bpy.app.background:
    raise RuntimeError('Run in background mode using --factory-startup.')
paths = sorted(args.meshes.glob('view_*.npz'))
if not paths:
    raise ValueError('Supply a meshes directory containing view_*.npz display samples.')
with np.load(paths[0]) as metadata:
    demo = bool(metadata.get('is_demo', False))
args.output = args.output.resolve()
args.output.parent.mkdir(exist_ok=True, parents=True)
bpy.ops.wm.read_factory_settings(use_empty=True)

N = len(paths)
MOVING = N > 1
S = bpy.context.scene
S.name = 'Orbital studio'
S.render.engine = 'CYCLES'
S.cycles.samples = args.samples
S.cycles.use_denoising = False
S.cycles.use_adaptive_sampling = False
S.cycles.max_bounces = 5
S.cycles.transparent_max_bounces = 16
S.cycles.use_animated_seed = False
S.render.resolution_x = args.width
S.render.resolution_y = round(args.width * 9 / 16)
S.render.resolution_percentage = 100
S.render.image_settings.file_format = 'PNG'
S.render.image_settings.color_mode = 'RGB'
S.render.fps = args.fps
S.render.filepath = '//frames/shot_'
S.frame_start = 1
S.frame_end = max(1, int(round(args.fps * args.duration)))
S.view_settings.view_transform = 'Standard'
S.view_settings.look = 'None'
S.render.use_motion_blur = False
S['Data note'] = (
    'Interpolated display fields of tracked signed orbitals | no physical time'
    if MOVING else 'One signed-field snapshot'
)
S['Color code'] = 'One colour family per orbital. Tones mark signs after phase matching.'
S['Render mode'] = args.mode

FRAME_END = S.frame_end


def key_frame(tick):
    """Render frame of display sample `tick` (1-based); samples span the whole duration."""
    if not MOVING or N == 1:
        return 1
    return 1 + int(round((tick - 1) * (FRAME_END - 1) / (N - 1)))


def visibility_bounds():
    """Each display sample owns the render frames from its own key to the next one's.

    The windows tile [1, FRAME_END] contiguously, so exactly one sample's lobe set is
    visible on any frame. When the animation has fewer render frames than display
    samples, several samples share a start frame; the last one wins and nothing is
    ever left uncovered.
    """
    if not MOVING:
        return [1, FRAME_END + 1]
    return [key_frame(k) for k in range(1, N + 1)] + [FRAME_END + 1]


BOUNDS = visibility_bounds()


def color(h):
    """Convert an sRGB hex colour to scene-linear RGBA."""
    def lin(t):
        x = int(t, 16) / 255.
        return x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4
    return tuple(lin(h[i:i + 2]) for i in (0, 2, 4)) + (1.,)


def make_node(tree, kind, x, y, **values):
    node = tree.nodes.new('ShaderNode' + kind)
    node.location = (x, y)
    for name, value in values.items():
        node.inputs[name].default_value = value
    return node


def connect(tree, first, out, second, inp):
    tree.links.new(first.outputs[out], second.inputs[inp])


def collection(name):
    c = bpy.data.collections.new(name)
    S.collection.children.link(c)
    return c


def add(name, data, coll, parent=None):
    obj = bpy.data.objects.new(name, data)
    coll.objects.link(obj)
    obj.parent = parent
    return obj


rig = collection('01   Camera and lights')
atoms = collection('02   Atom centers')
sticks = collection('03   Bonds')
lobes = collection('04   Signed isosurfaces')
root = add('Camera frame', None, rig)
mount = add('Molecule orientation', None, rig, root)
root.empty_display_size = .15
mount.empty_display_size = .1
mount.rotation_euler = (radians(args.pitch), radians(args.tilt), radians(args.azimuth))


def curves(obj):
    """Access the active action on Blender 4.3 and on versions with layered actions."""
    a = obj.animation_data.action
    if hasattr(a, 'fcurves'):
        return a.fcurves
    return a.layers[0].strips[0].channelbag(obj.animation_data.action_slot).fcurves


if MOVING and args.camera == 'turntable':
    root.keyframe_insert(data_path='rotation_euler', index=2, frame=1)
    root.rotation_euler.z = tau
    root.keyframe_insert(data_path='rotation_euler', index=2, frame=FRAME_END)
    for key in curves(root)[0].keyframe_points:
        key.interpolation = 'LINEAR'
elif MOVING and args.camera == 'rock':
    amp = radians(args.rock_angle)
    for index, value in enumerate((0.0, amp, 0.0, -amp, 0.0)):
        root.rotation_euler.z = value
        root.keyframe_insert(data_path='rotation_euler', index=2,
                             frame=1 + int(round(index * (FRAME_END - 1) / 4)))
    for key in curves(root)[0].keyframe_points:
        key.interpolation = 'BEZIER'
        key.handle_left_type = key.handle_right_type = 'AUTO_CLAMPED'
S.frame_set(1)

world = S.world = bpy.data.worlds.new('Independent background and fill')
world.use_nodes = True
t = world.node_tree
t.nodes.clear()
ray = make_node(t, 'LightPath', -700, 330)
mix = make_node(t, 'MixShader', -180, 100)
bg1 = make_node(t, 'Background', -450, 70, Color=(.42, .44, .48, 1))
bg2 = make_node(t, 'Background', -450, -100, Color=color('EEEEEE'))
out = make_node(t, 'OutputWorld', 70, 100)
connect(t, ray, 'Is Camera Ray', mix, 0)
connect(t, bg1, 0, mix, 1)
connect(t, bg2, 0, mix, 2)
connect(t, mix, 0, out, 0)


def material(name, rgb, rough=.185, shell=False):
    m = bpy.data.materials.new(name)
    m.diffuse_color = color(rgb)
    m.use_nodes = True
    tree = m.node_tree
    tree.nodes.clear()
    out = make_node(tree, 'OutputMaterial', 530, 170)
    p = make_node(tree, 'BsdfPrincipled', -120, 30)
    p.inputs['Base Color'].default_value = color(rgb)
    p.inputs['Roughness'].default_value = rough
    p.inputs['IOR'].default_value = 1.49
    p.inputs['Coat Weight'].default_value = .32 if not shell else .65
    p.inputs['Coat Roughness'].default_value = .14
    if shell and args.style == 'studio':
        clear = make_node(tree, 'BsdfTransparent', -110, 230)
        m1 = make_node(tree, 'MixShader', 270, 180)
        geo = make_node(tree, 'NewGeometry', -1020, 330)
        path = make_node(tree, 'LightPath', -1020, 0)
        front = make_node(tree, 'Math', -770, 320)
        front.operation = 'SUBTRACT'
        front.inputs[0].default_value = 1
        connect(tree, geo, 'Backfacing', front, 1)
        mask = make_node(tree, 'Math', -560, 280)
        mask.operation = 'MULTIPLY'
        connect(tree, front, 0, mask, 0)
        connect(tree, path, 'Is Camera Ray', mask, 1)
        amount = make_node(tree, 'Math', -320, 360)
        amount.operation = 'MULTIPLY'
        amount.label = 'Front faces only'
        amount.use_clamp = True
        fresnel = make_node(tree, 'Fresnel', -1020, 620)
        fresnel.inputs['IOR'].default_value = 1.32
        trim = make_node(tree, 'Math', -770, 605)
        trim.operation = 'MULTIPLY_ADD'
        trim.inputs[1].default_value = .6
        trim.inputs[2].default_value = args.opacity
        trim.label = 'Rim gain and face opacity'
        connect(tree, fresnel, 0, trim, 0)
        connect(tree, trim, 0, amount, 1)
        connect(tree, mask, 0, amount, 0)
        tint = make_node(tree, 'MixRGB', -105, 565)
        tint.inputs[1].default_value = (1, 1, 1, 1)
        tint.inputs[2].default_value = color(rgb)
        connect(tree, amount, 0, tint, 0)
        connect(tree, tint, 0, clear, 0)
        connect(tree, amount, 0, m1, 0)
        connect(tree, clear, 0, m1, 1)
        connect(tree, p, 0, m1, 2)
        connect(tree, m1, 0, out, 0)
        m.diffuse_color = color(rgb)[:3] + (args.opacity,)
    else:
        if shell and args.style == 'glass':
            p.inputs['Transmission Weight'].default_value = 1.
            p.inputs['Roughness'].default_value = .04
        connect(tree, p, 0, out, 0)
    return m


palette = {'C': ('242D3D', .345), 'C2': ('594539', .345), 'H': ('C4C8CF', .216),
           'O': ('DE2525', .335), 'N': ('225CC2', .345), 'S': ('D89D13', .40),
           'Fe': ('B65318', .435), 'P': ('E88226', .38), 'Cl': ('57AF58', .37),
           'F': ('9ECB65', .29), 'X': ('798484', .35)}
mats = {k: material('Atom | ' + k, v[0]) for k, v in palette.items()}
rodmats = [material('Bond | ' + str(j + 1), v) for j, v in enumerate(['394456', '715C50'])]
label = 'IBO' if demo else 'Field'
shells = [material(f'{label} {i // 2 + 1} | ' + ('positive' if i % 2 == 0 else 'negative'), h, .145, True)
          for i, h in enumerate(['0054FF', '00CBDF', '00C878', '64D185', 'FF1538', 'FF7B32', '00BCD8', '303CCC'])]


def prototype(kind):
    if kind == 'atom':
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32)
    else:
        bpy.ops.mesh.primitive_cylinder_add(vertices=40, depth=2)
    o = bpy.context.object
    mesh = o.data
    mesh.name = kind.title() + ' master'
    for face in mesh.polygons:
        face.use_smooth = len(face.vertices) <= 4
    mesh.materials.append(mats['C'])
    bpy.data.objects.remove(o, do_unlink=True)
    return mesh


ball = prototype('atom')
rod = prototype('bond')


def instance(name, mesh, coll, mat):
    o = add(name, mesh, coll, mount)
    o.material_slots[0].link = 'OBJECT'
    o.material_slots[0].material = mat
    return o


def linear(o):
    for fc in curves(o):
        for key in fc.keyframe_points:
            key.interpolation = 'CONSTANT' if 'hide' in fc.data_path else 'LINEAR'


def visible_between(o, tick):
    """Show only inside this display sample's window, so stretched timing stays 1-to-1."""
    if not MOVING:
        return
    start, stop = BOUNDS[tick - 1], BOUNDS[tick]
    if start == stop:
        # this sample is collapsed into the following one (fewer render frames than samples)
        o.hide_viewport = o.hide_render = True
        return
    keys = [(1, True)] if start > 1 else []
    keys += [(start, False), (stop, True)]
    for frame, hidden in keys:
        o.hide_viewport = o.hide_render = hidden
        for attr in ('hide_render', 'hide_viewport'):
            o.keyframe_insert(data_path=attr, frame=frame)
    linear(o)


balls, rods = [], []
with np.load(paths[0]) as a:
    center = .5 * (np.min(a['xyz'], axis=0) + np.max(a['xyz'], axis=0))
    S['Contour magnitude'] = float(a['iso'])
    for i, (el, group) in enumerate(zip(a['labels'], a['group'])):
        typ = 'C2' if el == 'C' and group else el if el in mats else 'X'
        o = instance(f'{i:03d} | {el}', ball, atoms, mats[typ])
        o.scale = (palette[typ][1],) * 3
        balls.append(o)
    for i, j, w in a['bonds']:
        q = instance(f'{int(i):03d} to {int(j):03d}', rod, sticks, rodmats[a['group'][int(i)]])
        q.rotation_mode = 'QUATERNION'
        rods.append(q)
radius = 0.
for tick, path in enumerate(paths, 1):
    frame = key_frame(tick)
    with np.load(path) as data:
        xyz = data['xyz'] - center
        radius = max(radius, np.linalg.norm(xyz, axis=1).max() + .36)
        for o, coord in zip(balls, xyz):
            o.location = coord
            if MOVING:
                o.keyframe_insert(data_path='location', frame=frame)
        for q, (i, j, w) in zip(rods, data['bonds']):
            a, b = Vector(xyz[int(i)]), Vector(xyz[int(j)])
            q.location = (a + b) * .5
            q.scale = (.088 * w, .088 * w, (a - b).length * .5)
            q.rotation_quaternion = (b - a).to_track_quat('Z', 'Y')
            if MOVING:
                for attr in ('location', 'scale', 'rotation_quaternion'):
                    q.keyframe_insert(data_path=attr, frame=frame)
        for j, mat in enumerate(shells):
            if 'v' + str(j) not in data:
                continue
            v = data['v' + str(j)] - center
            f = data['t' + str(j)]
            radius = max(radius, np.linalg.norm(v, axis=1).max())
            name = f'{tick:02d} | {mat.name}'
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(v.tolist(), [], f.tolist())
            mesh.polygons.foreach_set('use_smooth', np.ones(len(f), dtype=bool))
            mesh.update()
            mesh.materials.append(mat)
            o = add(name, mesh, lobes, mount)
            if MOVING:
                visible_between(o, tick)
if MOVING:
    for o in balls + rods:
        linear(o)
cam = S.camera = add('Orthographic | studio', bpy.data.cameras.new('Orthographic'), rig)
cam.data.type = 'ORTHO'
# The automatic frame follows the render mode, not the mesh count: a still of a 76-sample
# sequence must not inherit the 15.4 A animation frame (the molecule would fill 2% of the width).
STILL_ORTHO_FACTOR = 4.1
ANIMATION_ORTHO_SCALE = 15.4
still_frame = args.mode == 'stills' or not MOVING
cam.data.ortho_scale = args.scale or (radius * STILL_ORTHO_FACTOR if still_frame else ANIMATION_ORTHO_SCALE)
cam.location = (0, -7 * radius, 1.6 * radius)
cam.rotation_euler = (-cam.location).to_track_quat('-Z', 'Y').to_euler()
cam.data.clip_end = 50 * radius
cam.data.dof.use_dof = False


def panel(name, xyz, power, width, height):
    d = bpy.data.lights.new(name, 'AREA')
    d.shape = 'RECTANGLE'
    d.energy = power
    d.size, d.size_y = width, height
    o = add(name, d, rig)
    o.location = xyz
    o.rotation_euler = (-o.location).to_track_quat('-Z', 'Y').to_euler()


panel('Key | upper left', (-6, -8, 8), 700, 6, 4)
panel('Fill | right', (7, -5, 3.5), 340, 5, 4)
panel('Rim | overhead', (1, 4, 8), 840, 8, 1.8)
for area in bpy.context.screen.areas if bpy.context.screen else []:
    if area.type == 'VIEW_3D':
        space = area.spaces.active
        space.region_3d.view_perspective = 'CAMERA'
        space.region_3d.view_camera_zoom = 8
        space.overlay.show_overlays = False
        space.shading.color_type = 'MATERIAL'
        space.shading.show_xray = False
S.frame_set(1)
bpy.context.view_layer.update()
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(args.output), compress=True)
if args.preview:
    S.frame_set(args.preview)
    S.render.filepath = str(args.output.with_suffix('.png'))
    bpy.ops.render.render(write_still=True)
