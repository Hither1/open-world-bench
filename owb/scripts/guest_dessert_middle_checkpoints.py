"""Checkpoint starts for the guest dessert's middle interface (the default), from the verified
middle-oracle traces in assets/evaluation/guest-dessert-middle-v1/.

    python -m owb.scripts.guest_dessert_middle_checkpoints index assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-*
    python -m owb.scripts.guest_dessert_middle_checkpoints build assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1
    python -m owb.scripts.guest_dessert_middle_checkpoints check DIR --milestones 5 15 [--calls N] [--replay]

The commands and functions of `owb.scripts.middle_checkpoints` (shared with the lemon tart; the
task is read from each trace's manifest). Not the skill-oracle bank of
`owb.scripts.guest_dessert_checkpoints` (assets/evaluation/guest-dessert-v1/).
"""
import functools

from owb.scripts import middle_checkpoints as _mc
from owb.scripts.middle_checkpoints import (INDEX, STATES, build_index, build_states, check, entry_of,  # noqa: F401
                                            is_middle_bank, load_index, load_state, main, milestones_of,
                                            replay_calls, state_path, step_row)
from owb.scripts.middle_checkpoints import GUEST as TASK_ID

make_env = functools.partial(_mc.make_env, task=TASK_ID)

if __name__ == "__main__":
    main(description=__doc__)
