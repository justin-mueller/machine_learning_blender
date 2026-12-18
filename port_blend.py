"""One-time scene migration; executed by Blender in background mode."""
from pathlib import Path
import bpy
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from experiment import Simulation

scene = bpy.context.scene
scene.frame_set(1)
anchor = scene.objects['Icosphere']
cube = scene.objects['Cube']
# Removing rigid bodies clears both pointers on the original hinge.
hinge = anchor.rigid_body_constraint
hinge.object1 = anchor
hinge.object2 = cube
hinge.enabled = True
if 'Idle effectors' not in bpy.data.collections:
    scene.collection.children.link(bpy.data.collections.new('Idle effectors'))
if 'Pendulum rod' not in scene.objects:
    curve = bpy.data.curves.new('Pendulum rod', 'CURVE')
    curve.dimensions = '3D'
    curve.bevel_depth = 0.013 / cube.scale.x
    line = curve.splines.new('POLY')
    line.points.add(1)
    line.points[0].co = (0, 0, 0, 1)
    line.points[1].co = (* (cube.matrix_world.inverted() @ anchor.location), 1)
    rod = bpy.data.objects.new('Pendulum rod', curve)
    scene.collection.objects.link(rod)
    rod.parent = cube
    mat = bpy.data.materials.new('Pendulum steel')
    mat.diffuse_color = (0.12, 0.16, 0.2, 1)
    curve.materials.append(mat)

# Only remove obsolete project handlers, leaving installed add-ons alone.
for handlers in (bpy.app.handlers.frame_change_pre, bpy.app.handlers.frame_change_post):
    for callback in list(handlers):
        if callback.__name__ in {'NN_Main', 'Capture_Position_Pre'}:
            handlers.remove(callback)

simulation = Simulation()
simulation.reset()
simulation.attach_fields()

bootstrap = '''from pathlib import Path
import bpy
import sys
root = Path(bpy.data.filepath).resolve().parent
if root.name == 'output':
    root = root.parent
sys.path.insert(0, str(root))
import importlib
import experiment
importlib.reload(experiment)
'''
scripts = {
    'Main': bootstrap + '\n# Run Script (Alt-P) trains and builds a replay.\nexperiment.train()\n',
    'Load': bootstrap + '\n# Load the saved winner and build timeline animation.\nexperiment.replay()\n',
    'Test': bootstrap + '\nexperiment.self_test()\n',
    'README': 'Blender 4.5.4 port. Main trains; Load replays output/winner-0.pickle.\n'
              'No pip install required. See README.md beside start.blend.\n'
              'Run launch.cmd for headless training. Open output/replay.blend and press Space.\n',
}
for name in ['Text', 'Text.001', 'unload scripts', 'Updater Log']:
    if name in bpy.data.texts:
        bpy.data.texts.remove(bpy.data.texts[name])
for name, source in scripts.items():
    text = bpy.data.texts.get(name) or bpy.data.texts.new(name)
    text.clear()
    text.write(source)

bpy.context.scene['project_version'] = 'Blender 4.5.4'
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(root / 'start.blend'))
print('PORT_OK')
