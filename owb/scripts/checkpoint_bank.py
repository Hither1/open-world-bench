"""Collect, verify and index milestone checkpoint banks on the current simulator code.

    python -B -m owb.scripts.checkpoint_bank collect --world redpine --task a --seed 7
    python -B -m owb.scripts.checkpoint_bank index   --world rivetcliff_campaign --task b --seed 7

Rivetcliff campaign worlds use about 10 GB; collect them in a Slurm job
(tools/slurm/checkpoint_bank.slurm), never on the login node.
"""
import argparse
from pathlib import Path

from owb.bench import checkpoints


def collect(world, task, seed, directory):
    if world == 'redpine':
        from owb.scripts.redpine_reference import collect as run
        run(task, seed, directory)          # creates the directory, collects, verifies
    elif world == 'rivetcliff_campaign':
        from owb.scripts.rivetcliff_campaign import collect as run
        run(task, seed, directory)
    else:
        raise ValueError(world)
    return checkpoints.build_index(directory)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('operation', choices=('collect', 'index'))
    p.add_argument('--world', choices=('redpine', 'rivetcliff_campaign'), required=True)
    p.add_argument('--task', choices=('a', 'b'), required=True)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--directory', type=Path)
    a = p.parse_args()
    directory = a.directory or checkpoints.bank_dir(a.world, a.task, a.seed)
    index = (collect(a.world, a.task, a.seed, directory) if a.operation == 'collect'
             else checkpoints.build_index(directory))
    print(f'{a.world} {a.task}: {len(index["checkpoints"]) - 1} milestones, '
          f'{index["reference_actions"]} reference actions -> {directory}', flush=True)


if __name__ == '__main__':
    main()
