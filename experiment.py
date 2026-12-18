"""NEAT-controlled Blender rigid-body experiment. Run with Blender's Python."""
from pathlib import Path
import argparse
import json
import math
import pickle
import random
import subprocess
import sys
import tempfile

import bpy
from mathutils import Matrix

ROOT = Path(__file__).resolve().parent
START = ROOT / 'start.blend'
DEFAULT_FRAMES = 350
MAX_GENERATIONS = 100
FITNESS_METRIC = 'linear_angle'
CHANNELS = (('Field_R', 'Cube.002'), ('Field_L', 'Cube.001'))
sys.path.insert(0, str(ROOT))
import neat
from fitness_chart import FitnessReporter, chart, enable_color


def load_config(population=None):
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation, str(ROOT / 'config'))
    if population is not None:
        config.pop_size = population
    return config


def frame_reward(position, pivot, metric=FITNESS_METRIC):
    """Score the XZ pendulum from 0 (hanging down) to 4 (upright)."""
    if metric == 'height':  # Saved runs from before angular scoring.
        return position.z
    if metric != 'linear_angle':
        raise ValueError(f'Unknown fitness metric: {metric}')
    angle = math.atan2(abs(position.x - pivot.x), position.z - pivot.z)
    return 4.0 * (1.0 - angle / math.pi)


class Simulation:
    """Explicit frame stepping avoids global networks and frame-handler ordering."""
    def __init__(self, frames=DEFAULT_FRAMES, force=150.0):
        self.scene = bpy.context.scene
        self.cube = bpy.data.objects['Cube']
        self.anchor = bpy.data.objects['Icosphere']
        hinge = self.anchor.rigid_body_constraint
        if not (hinge and hinge.enabled and hinge.type == 'HINGE' and
                {hinge.object1, hinge.object2} == {self.anchor, self.cube}):
            raise RuntimeError('Missing pendulum hinge between Icosphere and Cube')
        self.scene.frame_set(1)
        self.fields = [self.scene.objects[name] for name, _ in CHANNELS]
        self.visuals = [self.scene.objects[name] for _, name in CHANNELS]
        self.frames = frames
        self.force = force
        self.scene.frame_end = frames
        self.scene.rigidbody_world.point_cache.frame_end = frames
        # Field parentage creates a rigid-body dependency cycle in modern Blender.
        # Store each offset, then position effectors explicitly before every step.
        for field in self.fields:
            if field.parent:
                # Legacy parent inverses contain a stale vertical displacement;
                # use the authored local positions (two effectors below the body).
                offset = field.matrix_basis.copy()
                world = self.cube.matrix_world @ offset
                field.parent = None
                field.matrix_world = world
                field['body_offset'] = [v for row in offset for v in row]
        self.offsets = [Matrix([list(f['body_offset'])[i:i+4] for i in range(0, 16, 4)])
                        for f in self.fields]
        self.scene.rigidbody_world.effector_weights.collection = None

    def attach_fields(self):
        # Parent fields for editing and playback. Only the stepped simulation
        # can feed their forces back into Bullet without a dependency cycle.
        self.scene.rigidbody_world.effector_weights.collection = bpy.data.collections['Idle effectors']
        for field, offset in zip(self.fields, self.offsets):
            field.parent = self.cube
            field.matrix_parent_inverse = Matrix.Identity(4)
            field.matrix_basis = offset
        self.scene.frame_set(1)

    def reset(self):
        self.scene.frame_set(1)
        self.cube.animation_data_clear()
        self.cube.rigid_body.kinematic = False
        for field in self.fields:
            field.animation_data_clear()
            field.field.strength = 0
        for obj in self.visuals:
            obj.data.shape_keys.animation_data_clear()
            obj.data.shape_keys.key_blocks[1].value = 0
        self.scene.frame_set(1)
        # Invalidate the previous genome's Bullet cache, even if it ended at frame 1.
        self.cube.rigid_body.enabled = False
        self.cube.rigid_body.enabled = True
        bpy.context.view_layer.update()
        self.scene.frame_set(1)

    def matrix(self):
        return self.cube.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.copy()

    def run(self, controller, *, metric=FITNESS_METRIC):
        self.reset()
        pivot = self.anchor.matrix_world.translation.copy()
        matrix = self.matrix()
        previous = matrix.translation.copy()
        records = []
        fitness = 0.0
        for frame in range(1, self.frames + 1):
            position = matrix.translation
            delta = position - previous
            outputs = list(controller([position.x, position.z, delta.x, delta.z]))
            if len(outputs) != 2 or not all(math.isfinite(v) for v in outputs):
                raise ValueError('Controller must return two finite outputs')
            strengths = [min(1.0, abs(v)) for v in outputs]
            for field, offset, value in zip(self.fields, self.offsets, strengths):
                field.matrix_world = matrix @ offset
                field.field.strength = value * self.force
            for obj, value in zip(self.visuals, strengths):
                obj.data.shape_keys.key_blocks[1].value = value
            records.append((matrix.copy(), strengths))
            fitness += frame_reward(position, pivot, metric)
            previous = position.copy()
            if frame < self.frames:
                self.scene.frame_set(frame + 1)
                matrix = self.matrix()
                if not all(math.isfinite(v) for row in matrix for v in row):
                    raise RuntimeError('Physics produced a non-finite transform')
        return fitness, records

    def bake_replay(self, records):
        """Ordinary animation makes playback and timeline scrubbing reproducible."""
        self.reset()
        self.attach_fields()
        animate(records, self.force)


def animate(records, force):
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, len(records)
    scene.frame_set(1)
    cube = scene.objects['Cube']
    cube.rigid_body.kinematic = True
    cube.rotation_mode = 'QUATERNION'
    channels = [(scene.objects[f].field, scene.objects[v].data.shape_keys.key_blocks[1])
                for f, v in CHANNELS]
    for frame, (matrix, strengths) in enumerate(records, 1):
        cube.matrix_world = matrix
        cube.keyframe_insert('location', frame=frame)
        cube.keyframe_insert('rotation_quaternion', frame=frame)
        for (field, key), value in zip(channels, strengths):
            field.strength = value * force
            field.keyframe_insert('strength', frame=frame)
            key.value = value
            key.keyframe_insert('value', frame=frame)
    scene.frame_set(1)


def export_replay(records, force, destination):
    # Bake in a fresh Blender instance so training state cannot leak into the
    # template and running Main never reloads the user's open document.
    destination = Path(destination).resolve()
    if destination == START.resolve():
        raise ValueError('Replay cannot overwrite start.blend')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder) / 'frames.json'
        data.write_text(json.dumps([force, [([list(row) for row in m], v) for m, v in records]]))
        subprocess.run([bpy.app.binary_path, '--factory-startup', '--background',
                        '--disable-autoexec', str(START), '--python-exit-code', '1',
                        '--python', str(ROOT / 'experiment.py'), '--', 'bake',
                        '--records', str(data), '--output', str(destination)], check=True)


def bake_copy(data, destination):
    force, frames = json.loads(Path(data).read_text())
    destination = Path(destination).resolve()
    if destination == START.resolve() or Path(bpy.data.filepath).resolve() != START.resolve():
        raise ValueError('Bake requires start.blend and a separate output path')
    # Stage beside the destination so relative assets resolve after replacement.
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.blend', delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        bpy.context.preferences.filepaths.save_version = 0
        if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(staged), relative_remap=True):
            raise RuntimeError('Could not copy start.blend')
        animate([(Matrix(rows), values) for rows, values in frames], force)
        if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(staged)):
            raise RuntimeError('Could not save replay')
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def directional_frames(records):
    """Count steps where one field exceeds the other by 10% of full thrust."""
    right = left = 0
    # The final command has no following physics step.
    for _, (r, l) in records[:-1]:
        right += r - l >= 0.1
        left += l - r >= 0.1
    return right, left


def selection_score(score, records, both_fields):
    if both_fields:
        required = math.ceil((len(records) - 1) * 0.05)
        used = min(directional_frames(records))
        if used < required:
            # Give partial progress towards qualification, below the resting score.
            return used / required - 1.0
    return score


def train(generations=MAX_GENERATIONS, population=None, frames=DEFAULT_FRAMES, seed=7, output=None, both_fields=False):
    if not 1 <= generations <= MAX_GENERATIONS:
        raise ValueError(f'Generations must be between 1 and {MAX_GENERATIONS}')
    random.seed(seed)
    output = Path(output) if output else ROOT / 'output'
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(population)
    simulation = Simulation(frames)
    pop = neat.Population(config)
    progress = FitnessReporter(generations)
    pop.add_reporter(progress)
    stats = neat.StatisticsReporter()
    pop.add_reporter(stats)
    pop.add_reporter(neat.Checkpointer(5, filename_prefix=str(output / 'neat-checkpoint-')))

    def evaluate(genomes, config):
        for _, genome in genomes:
            network = neat.nn.FeedForwardNetwork.create(genome, config)
            score, records = simulation.run(network.activate)
            genome.fitness = selection_score(score, records, both_fields)

    winner = pop.run(evaluate, generations)
    if not progress.live:
        print(chart(progress.best, progress.means), flush=True)
    if both_fields and winner.fitness < 0:
        raise RuntimeError('No controller qualified in both directions. Previous winner and replay retained.')
    winners = stats.best_unique_genomes(3)
    for index, genome in enumerate(winners):
        if both_fields and genome.fitness < 0:
            continue
        with (output / ('winner-%d.pickle' % index)).open('wb') as stream:
            pickle.dump(genome, stream, protocol=pickle.HIGHEST_PROTOCOL)
    # Save the exact config with the genome for reliable future replays.
    config.save(str(output / 'config'))
    network = neat.nn.FeedForwardNetwork.create(winner, config)
    score, records = simulation.run(network.activate)
    if not math.isclose(score, winner.fitness, abs_tol=1e-4):
        raise AssertionError('Winner replay differs from its evaluated fitness')
    right, left = directional_frames(records)
    print(f'Winner dominant steps: Field_R {right}, Field_L {left} of {frames - 1}', flush=True)
    summary = {'blender': bpy.app.version_string, 'seed': seed, 'network_version': 2,
               'fitness_metric': FITNESS_METRIC,
               'require_both_fields': both_fields,
               'dominant_steps': {'Field_R': right, 'Field_L': left},
               'generations': len(stats.most_fit_genomes), 'population': config.pop_size,
               'frames': frames, 'fitness': score,
               'generation_best': [g.fitness for g in stats.most_fit_genomes],
               'generation_mean': progress.means,
               'final_position': list(records[-1][0].translation)}
    (output / 'training.json').write_text(json.dumps(summary, indent=2))
    export_replay(records, simulation.force, output / 'replay.blend')
    if not bpy.app.background:
        simulation.bake_replay(records)
    print(f'TRAINING_OK   Best {score:.2f} after {len(progress.best)} generations', flush=True)
    return summary


def replay(winner=None, frames=None, output=None):
    winner = Path(winner) if winner else ROOT / 'output' / 'winner-0.pickle'
    metadata = winner.parent / 'training.json'
    settings = json.loads(metadata.read_text()) if metadata.exists() else {}
    if frames is None:
        frames = settings.get('frames', DEFAULT_FRAMES)
    config_path = winner.parent / 'config'
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         str(config_path if config_path.exists() else ROOT / 'config'))
    with winner.open('rb') as stream:
        genome = pickle.load(stream)
    simulation = Simulation(frames)
    network = neat.nn.FeedForwardNetwork.create(genome, config,
                                                legacy=settings.get('network_version', 1) == 1)
    score, records = simulation.run(network.activate, metric=settings.get('fitness_metric', 'height'))
    if output:
        export_replay(records, simulation.force, output)
    else:
        simulation.bake_replay(records)
    print('REPLAY_OK fitness=', score, flush=True)
    return score


def self_test():
    simulation = Simulation(80)
    off, off_records = simulation.run(lambda inputs: [0, 0])
    on, on_records = simulation.run(lambda inputs: [1, 0])
    _, opposite = simulation.run(lambda inputs: [0, 1])
    off_again, repeated = simulation.run(lambda inputs: [0, 0])
    error = max(abs(a - b) for (ma, _), (mb, _) in zip(off_records, repeated)
                for ra, rb in zip(ma, mb) for a, b in zip(ra, rb))
    assert abs(off) < 1e-4, 'Unpowered pendulum must hang at rest'
    pivot = simulation.anchor.matrix_world.translation
    expected = sum(frame_reward(m.translation, pivot) for m, _ in on_records)
    assert math.isclose(selection_score(on, on_records, both_fields=False), expected,
                        abs_tol=1e-6), 'Default fitness must sum angular rewards over all frames'
    assert min(m.translation.x for m, _ in on_records) < -0.3
    assert max(m.translation.x for m, _ in opposite) > 0.3
    for matrix, _ in off_records + on_records + opposite:
        assert abs((matrix.translation - simulation.anchor.location).length - 2) < 0.01
    assert error < 1e-5, ('Simulation reset is not deterministic', error)
    simulation.bake_replay(on_records)
    for frame in (1, 17, 60, 80):
        simulation.scene.frame_set(frame)
        actual = simulation.matrix()
        expected = on_records[frame - 1][0]
        assert (actual.translation - expected.translation).length < 1e-4, 'Replay mismatch'
        for field, offset in zip(simulation.fields, simulation.offsets):
            assert (field.matrix_world.translation - (actual @ offset).translation).length < 1e-4
    print('SELF_TEST_OK', {'gravity_score': off, 'powered_score': on, 'reset_error': error}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'replay', 'test', 'bake', 'chart'])
    parser.add_argument('--records')
    parser.add_argument('--generations', type=int, default=MAX_GENERATIONS)
    parser.add_argument('--population', type=int)
    parser.add_argument('--frames', type=int)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--both-fields', action='store_true')
    parser.add_argument('--output')
    parser.add_argument('--winner')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    if args.frames is not None and args.frames < 2:
        parser.error('--frames must be at least 2')
    if not 1 <= args.generations <= MAX_GENERATIONS:
        parser.error(f'--generations must be between 1 and {MAX_GENERATIONS}')
    if args.population is not None and args.population < 4:
        parser.error('Use a population of at least four')
    if args.command == 'chart':
        history = json.loads((ROOT / 'output' / 'training.json').read_text())
        print(chart(history['generation_best'], history.get('generation_mean'), enable_color()))
    elif args.command == 'bake':
        bake_copy(args.records, args.output)
    elif args.command == 'train':
        train(args.generations, args.population, args.frames or DEFAULT_FRAMES, args.seed, args.output,
              both_fields=args.both_fields)
    elif args.command == 'replay':
        replay(args.winner, args.frames, args.output)
    else:
        self_test()


if __name__ == '__main__':
    main()
