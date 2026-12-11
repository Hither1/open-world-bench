"""Checkpoint starts for the lemon tart's middle interface, from the verified middle-oracle traces.

    python -m owb.scripts.lemon_tart_middle_checkpoints index assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-*
    python -m owb.scripts.lemon_tart_middle_checkpoints build assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-1
    python -m owb.scripts.lemon_tart_middle_checkpoints check DIR --milestones 5 15 [--calls N] [--replay]

The commands and functions of `owb.scripts.middle_checkpoints` (shared with the guest dessert,
whose task they read from each trace's manifest); `make_env` without a bank builds the lemon tart.
See that module for the bank format, `build`, `check` and the make_env checkpoint start.
"""
from owb.scripts.middle_checkpoints import (INDEX, STATES, build_index, build_states, check, entry_of,  # noqa: F401
                                            is_middle_bank, load_index, load_state, main, make_env, milestones_of,
                                            replay_calls, state_path, step_row)
from owb.scripts.middle_checkpoints import LEMON as TASK_ID  # noqa: F401

if __name__ == "__main__":
    main(description=__doc__)
