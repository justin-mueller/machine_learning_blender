"""Run via Blender on start.blend to exercise reproduction and checkpoint loading."""
from pathlib import Path
import json
import math
import sys
import tempfile

import bpy

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import experiment
import neat

experiment.self_test()
original_load = experiment.load_config

def config_for_test(population=None):
    config = original_load(population)
    config.no_fitness_termination = True
    return config

experiment.load_config = config_for_test
with tempfile.TemporaryDirectory(prefix='blender-neat-test-') as directory:
    result = experiment.train(generations=6, population=12, frames=80, output=directory)
    assert result['generations'] == 6
    assert result['fitness_metric'] == 'linear_angle'
    assert result['generation_best'][-1] >= result['generation_best'][0]
    checkpoint = Path(directory) / 'neat-checkpoint-4'
    restored = neat.Checkpointer.restore_checkpoint(str(checkpoint))
    # NEAT rounds offspring per species, so the actual count can vary.
    assert restored.config.pop_size == 12 and restored.generation == 4
    assert restored.population and restored.population.keys() == restored.species.genome_to_species.keys()
    # Test the saved animation after a full file reload, rather than only in memory.
    bpy.ops.wm.open_mainfile(filepath=str(Path(directory) / 'replay.blend'))
    scene = bpy.context.scene
    cube = scene.objects['Cube']
    anchor = scene.objects['Icosphere']
    baked_score = 0
    for frame in range(1, result['frames'] + 1):
        scene.frame_set(frame)
        position = cube.matrix_world.translation
        assert abs((position - anchor.location).length - 2) < 0.02
        offset = position - anchor.matrix_world.translation
        degrees = abs(math.degrees(math.atan2(offset.x, offset.z)))
        baked_score += (180 - degrees) / 45
        for name in ('Field_R', 'Field_L'):
            assert scene.objects[name].parent == cube
    assert abs(baked_score - result['fitness']) < 1e-4
    replay_score = experiment.replay(Path(directory) / 'winner-0.pickle')
    assert abs(replay_score - result['fitness']) < 1e-4
    print('INTEGRATION_OK', json.dumps(result), flush=True)
