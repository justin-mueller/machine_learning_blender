"""Exercise both network outputs and the saved indicator geometry without training."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experiment as exp

config = exp.load_config()
node = SimpleNamespace(activation='clamped', aggregation='sum', bias=0, response=1)
# The extra input from a disconnected hidden node used to silence output 0.
genome = SimpleNamespace(
    nodes={0: node, 1: node, 2: node},
    connections={k: SimpleNamespace(key=k, enabled=True, weight=1)
                 for k in [(-1, 0), (2, 0), (-2, 1)]})
net = exp.neat.nn.FeedForwardNetwork.create(genome, config)
signals = [(0, 0), (1, 0), (0, 1), (0.25, 0.75)]
inputs = iter(signals)
sim = exp.Simulation(len(signals))
_, records = sim.run(lambda _: net.activate([*next(inputs), 0, 0]))
assert [tuple(values) for _, values in records] == signals

with tempfile.TemporaryDirectory() as folder:
    target = Path(folder) / 'replay.blend'
    target.write_bytes(b'old output')
    sim.scene.camera.location.x += 10
    expected_x = sim.scene.camera.location.x - 10
    exp.export_replay(records, sim.force, target)
    bpy.ops.wm.open_mainfile(filepath=str(target))
    scene = bpy.context.scene
    assert abs(scene.camera.location.x - expected_x) < 1e-5
    for frame, values in enumerate(signals, 1):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        inverse = scene.objects['Cube'].matrix_world.inverted()
        for side, field, visual, value in [(1, 'Field_R', 'Cube.002', values[0]),
                                           (-1, 'Field_L', 'Cube.001', values[1])]:
            assert abs(scene.objects[field].field.strength - value * 150) < 1e-5
            obj = scene.objects[visual].evaluated_get(graph)
            transform = inverse @ obj.matrix_world
            points = [side * (transform @ p.co).x for p in obj.data.vertices]
            assert min(points) > 0
            length = max(points) - min(points)
            if frame == 1:
                resting = length
            if value == 1:
                assert length > resting * 2
                full = length
            if frame == 4:
                assert abs(length - (resting + value * (full - resting))) < 1e-4
    print('FORCE_CHANNELS_OK')
