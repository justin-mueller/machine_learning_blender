"""Terminal plot for live NEAT evaluations and stored generation histories."""
import math
import os
import shutil
import sys
import time

from neat.reporting import BaseReporter


def enable_color():
    if not sys.stdout.isatty() or os.environ.get('TERM') == 'dumb':
        return False
    if os.name != 'nt':
        return True
    import ctypes
    import msvcrt
    kernel = ctypes.windll.kernel32
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdout.fileno()))
    mode = ctypes.c_ulong()
    return bool(kernel.GetConsoleMode(handle, ctypes.byref(mode))
                and kernel.SetConsoleMode(handle, mode.value | 4))


def chart(best, means=None, color=False):
    cols, lines = shutil.get_terminal_size()
    width = max(12, min(cols - 12, 125))
    height = max(4, min(lines - 11, 17))
    last = len(best) - 1
    low = min(0, math.floor(min(means or best)))
    high = max(low + 1, math.ceil(max(best)))
    grid = [[' '] * width for _ in range(height + 1)]
    legend = []
    for series, symbol, label, tint in [(best, '*', 'Best', 92), (means, '.', 'Mean', 96)]:
        if not series:
            continue
        mark = f'\033[{tint}m{symbol}\033[0m' if color else symbol
        legend.append(f'{mark} {label} {series[-1]:.2f}')
        # Map every generation, retaining vertical jumps even in narrow windows.
        prev = None
        for i, value in enumerate(series):
            x = round(i * (width - 1) / max(1, last))
            y = round((value - low) * height / (high - low))
            if prev is None:
                prev = x, y
            dx, dy = x - prev[0], y - prev[1]
            steps = max(1, dx, abs(dy))
            for j in range(steps + 1):
                row = grid[prev[1] + round(dy * j / steps)]
                col = prev[0] + round(dx * j / steps)
                if row[col] == ' ':
                    row[col] = mark
            prev = x, y
    rows = ['Fitness   ' + '    '.join(legend)]
    for i in range(height, -1, -1):
        tick = f'{low + i * (high - low) / height:8.1f}' if i % 2 == 0 or i == height else ' ' * 8
        rows.append(tick + ' |' + ''.join(grid[i]))
    rows.append('         +' + '-' * width)
    labels = [' '] * width
    divisions = min(last, max(1, width // 10))
    for j in range(divisions + 1):
        generation = round(j * last / max(1, divisions))
        label = str(generation)
        pos = round(generation * (width - 1) / max(1, last))
        start = max(0, min(width - len(label), pos - len(label) // 2))
        labels[start:start + len(label)] = label
    rows.append('Gen.      ' + ''.join(labels))
    return '\n'.join(rows)


class FitnessReporter(BaseReporter):
    def __init__(self, limit):
        self.limit = limit
        self.best = []
        self.means = []
        self.live = enable_color()
        self.removed = 0

    def start_generation(self, generation):
        self.generation = generation
        self.started = time.monotonic()
        if generation == 0:
            print('Evaluating first generation...', flush=True)

    def species_stagnant(self, sid, species):
        self.removed += 1

    def post_evaluate(self, config, population, species, best_genome):
        self.best.append(best_genome.fitness)
        self.means.append(sum(g.fitness for g in population.values()) / len(population))
        status = (f'Generation {self.generation}   |   {len(self.best)}/{self.limit} evaluated'
                  f'   |   {time.monotonic() - self.started:.1f}s')
        if self.live:
            plot = chart(self.best, self.means, True)
            # Refresh only after a complete evaluation, including an early winner.
            display = (f'{status}\n\n{plot}\n\n'
                       f'Record {max(self.best):.2f}   Target {config.fitness_threshold:g}\n'
                       f'Population {len(population)}   Species {len(species.species)}'
                       f'   Removed {self.removed}')
            print('\033[H' + display.replace('\n', '\033[K\n') + '\033[J', flush=True)
        else:
            print(f'{status}   Best {self.best[-1]:.2f}   Mean {self.means[-1]:.2f}'
                  f'   Species {len(species.species)}', flush=True)

    def found_solution(self, config, generation, best):
        if not config.no_fitness_termination:
            print('Fitness target reached.', flush=True)
