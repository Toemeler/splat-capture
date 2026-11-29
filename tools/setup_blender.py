"""Build a Blender 5.3 scene for a SplatCapture Gaussian splat.

blender -b --factory-startup --python setup_blender.py -- SPLAT.ply transforms.json OUT.blend

- imports the splat natively (Blender 5.3 PointCloud type 'Gaussian Splats'), ARKit Y-up -> Blender Z-up
- finds the object the phone orbited (least-squares meeting point of all camera view rays)
  and moves it to the world origin, standing upright on the floor plane
- adds the original capture cameras (hidden collection) and an orbiting turntable camera
- EEVEE, Standard view transform (splat colours are display-referred sRGB), 1920x1080, 240-frame turntable
"""
import sys, json, math
import bpy
import numpy as np
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
ply, transforms, out = argv[0], argv[1], argv[2]
# Optional: align.json with a COLMAP->ARKit similarity (splat trained on COLMAP poses).
align = np.array(json.load(open(argv[3]))["colmap_to_arkit"]) if len(argv) > 3 else None

bpy.ops.wm.read_factory_settings(use_empty=False)
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
scene = bpy.context.scene
bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'

# ARKit world (Y up, -Z forward) -> Blender (Z up): rotate +90 deg about X.
ARKIT_TO_BL = np.array(Matrix.Rotation(math.radians(90), 4, 'X'))

# ---------- cameras + orbit centre ----------
tj = json.load(open(transforms))
frames = tj["frames"]
mats = [ARKIT_TO_BL @ np.array(f["transform_matrix"]) for f in frames]
pos = np.array([m[:3, 3] for m in mats])
fwd = np.array([-m[:3, 2] for m in mats])   # camera looks down its -Z
fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
A = np.zeros((3, 3)); b = np.zeros(3)
for p, d in zip(pos, fwd):
    P = np.eye(3) - np.outer(d, d); A += P; b += P @ p
center = np.linalg.solve(A, b)
radius = float(np.median(np.linalg.norm(pos - center, axis=1)))
cam_height = float(np.median(pos[:, 2] - center[2]))
print("orbit centre", center, "radius", radius)

# ---------- import splat ----------
if align is None:
    bpy.ops.wm.ply_import(filepath=ply, forward_axis='NEGATIVE_Z', up_axis='Y')
else:
    bpy.ops.wm.ply_import(filepath=ply, forward_axis='Y', up_axis='Z')  # raw COLMAP coordinates
splat = bpy.context.selected_objects[0]
if align is not None:
    splat.matrix_world = Matrix((ARKIT_TO_BL @ align).tolist())
splat.name = "Splat"
print("imported", splat.type, getattr(splat.data, "type", None), len(splat.data.points) if hasattr(splat.data, "points") else "")

# Move the orbited object to the origin (parent everything to one root so cameras stay aligned).
root = bpy.data.objects.new("SplatRoot", None)
scene.collection.objects.link(root)
root.location = Vector(-center)
splat.parent = root

# Original capture cameras (handy for checking alignment / rendering from real views).
caps = bpy.data.collections.new("Capture cameras"); scene.collection.children.link(caps)
w, h, fx = tj.get("w", 4032), tj.get("h", 3024), tj.get("fl_x", 3000)
for i, (f, m) in enumerate(zip(frames, mats)):
    if i % 4: continue
    cd = bpy.data.cameras.new(f"cap_{i:03d}")
    cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36; cd.lens = f.get("fl_x", fx) / f.get("w", w) * 36
    cd.display_size = 0.03
    co = bpy.data.objects.new(f"cap_{i:03d}", cd)
    co.matrix_world = Matrix(m.tolist())
    caps.objects.link(co); co.parent = root
    co.matrix_parent_inverse = root.matrix_world.inverted()
caps.hide_render = True
bpy.context.view_layer.layer_collection.children["Capture cameras"].hide_viewport = True

# ---------- turntable camera ----------
target = bpy.data.objects.new("Target", None); scene.collection.objects.link(target)
pivot = bpy.data.objects.new("Turntable", None); scene.collection.objects.link(pivot)
camd = bpy.data.cameras.new("Turntable cam"); camd.lens = 35; camd.clip_start = 0.01; camd.clip_end = 100
cam = bpy.data.objects.new("Turntable cam", camd); scene.collection.objects.link(cam)
cam.parent = pivot
cam.location = (0, -radius * 1.05, max(cam_height, radius * 0.35))
tc = cam.constraints.new('TRACK_TO'); tc.target = target; tc.track_axis = 'TRACK_NEGATIVE_Z'; tc.up_axis = 'UP_Y'
scene.camera = cam
scene.frame_start, scene.frame_end = 1, 240
pivot.rotation_euler = (0, 0, 0); pivot.keyframe_insert("rotation_euler", frame=1)
pivot.rotation_euler = (0, 0, math.radians(360)); pivot.keyframe_insert("rotation_euler", frame=241)

# ---------- render settings ----------
scene.render.engine = 'BLENDER_EEVEE'
# Splats are semi-transparent: EEVEE resolves them stochastically, so it needs many samples
# or the image is grainy. 256 for final renders, 128 in the viewport (it keeps refining while still).
scene.eevee.taa_render_samples = 256
scene.eevee.taa_samples = 128
scene.eevee.use_taa_reprojection = True
scene.render.filter_size = 1.0
scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
scene.render.fps = 30
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
world = bpy.data.worlds.new("World"); scene.world = world
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.02, 0.02, 0.025, 1)
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = "//render/turntable_"

# Viewport: open in rendered mode, framed through the turntable camera.
for scr in bpy.data.screens:
    for area in scr.areas:
        if area.type == 'VIEW_3D':
            for sp in area.spaces:
                if sp.type == 'VIEW_3D':
                    sp.shading.type = 'RENDERED'
                    sp.overlay.show_floor = False
                    sp.region_3d.view_perspective = 'CAMERA'
                    sp.clip_start = 0.005
bpy.ops.wm.save_as_mainfile(filepath=out)
print("saved", out)
