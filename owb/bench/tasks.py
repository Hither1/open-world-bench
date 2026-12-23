"""Discoverable task identities. Every task runs through the common interface:
make_task(id), make_env(id) and make_env(environment, task=name) build the same
BenchmarkEnv. The simulator behind it stays reachable as `env.native`.
"""
from dataclasses import asdict, dataclass

# Backends built by the environment's own make_env factory; the rest are
# authored-task backends registered in EnvironmentSpec.task_backends.
WORLD_BACKENDS = ("teyvat_campaign", "wildlands_world", "skylands_world")
# The guest dessert's middle-interface decisions: 2x its largest verified middle oracle
# (guest_dessert_interact.BUDGET). The native 12-D interface's decisions (0.2 s, 4 control steps)
# and the skills interface's primitives: 2x the verified seed-1 skill oracle's 52,789 (211,156
# control steps; guest_dessert_skills_full.BUDGET has its calls and control steps), as the lemon
# tart's skills budget (lemon_tart_skills.BUDGET).
GUEST_DESSERT_BUDGET = 11800
GUEST_DESSERT_NATIVE_BUDGET = 105578
PROVISIONAL_BUDGETS = ()
# Authored tasks render at the resolution their recorded runs used.
AUTHORED_IMAGE_SIZE, WORLD_IMAGE_SIZE = (320, 180), (160, 120)


@dataclass(frozen=True)
class TaskSpec:
    id: str
    environment: str
    backend: str
    task: str | None  # the simulator's own task argument
    description: str
    max_steps: int
    scope: str
    success_defined: bool = True
    memory_gb: int = 2

    @property
    def name(self):
        """The task name make_env takes: the id without environment and version."""
        return self.id.split("/", 1)[1].rsplit("-v", 1)[0]

    @property
    def public_id(self):
        world = PUBLIC_WORLDS.get(self.environment)
        if world is None:
            return self.id
        name = PUBLIC_SURVEYS.get(self.name, self.name) if world == "sparshoal" else self.name
        return f"{world}/{name}-v{self.id.rsplit('-v', 1)[1]}"

    @property
    def demo_supported(self):
        """The scripted demo policy only knows the open worlds and Sparshoal."""
        return self.backend in WORLD_BACKENDS

    def metadata(self):
        record = asdict(self)
        if self.environment in PUBLIC_WORLDS:
            record.update(public_id=self.public_id, world_revision=WORLD_REVISIONS[self.environment])
        return record

    def make(self, seed=7, native_config=None):
        from .framework import make_env
        size = WORLD_IMAGE_SIZE if self.backend in WORLD_BACKENDS else AUTHORED_IMAGE_SIZE
        return make_env(self.id, seed=seed, image_size=size, native_config=native_config)


TASKS = (
    TaskSpec("wildlands/survival-v1", "wildlands", "wildlands_world", None,
             "Redpine Patrol | Open-ended survival", 3000, "diagnostic", False),
    TaskSpec("skylands/bridge-v1", "skylands", "skylands_world", None,
             "Rivetcliff Freight | Build a crossing and activate the beacon", 3000, "diagnostic"),
    *(TaskSpec(f"teyvat/{task}-v1", "teyvat", "teyvat_campaign", task, description,
               40000, "branching task")
      for task, description in (("cleansing", "Sparshoal Survey | Sound the Gale (17 milestones)"),
                                ("desert", "Sparshoal Survey | Meridian Chart House (24 milestones)"))),
    *(TaskSpec(f"wildlands/task-{task}-v1", "wildlands", "wildlands_reference", task,
               f"Redpine Patrol | Rescue course {task.upper()}: active skill discovery, shuffled transfer, continual adaptation, and working-memory probes",
               14000, "compact course") for task in ("a", "b")),
    *(TaskSpec(f"skylands/task-{task}-v1", "skylands", "skylands_campaign", task,
               f"Rivetcliff Freight | Regional route {task.upper()}, with working-memory probes",
               80000, "full-scale task", memory_gb=12) for task in ("a", "b")),
    # Tier-2 memory probes (docs/memory-dimensions.md): default knobs; the seed is the instance.
    *(TaskSpec(f"wildlands/probe-{family}-v1", "wildlands", "wildlands_probe", family,
               f"Memory probe ({family}): {question}", 6000, "memory probe")
      for family, question in (
          ("working", "hold a fresh code over a short walk"),
          ("episodic", "recall what happened where on a guided tour"),
          ("spatial", "return to a cache seen once"),
          ("semantic", "apply a device rule learned from several instances"),
          ("procedural", "start a changed machine after a demonstration"))),
    # RoboCasa PandaOmron (docs/mobile-manipulation-tasks.md). At the default 0.2 s
    # decisions each action is held for 4 control steps; the skill oracle needs about
    # 58,000 control steps (14,500 decisions).
    TaskSpec("mobile_manipulation/lemon-tart-v1", "mobile_manipulation", "lemon_tart", "lemon-tart",
             "Make a lemon tart from a recipe card and put the kitchen back (21 milestones)",
             # middle-interface decisions: 2x its oracle (lemon_tart_interact.BUDGET); the native
             # interface sets its own 30,000 (LemonTartConfig(interface="native"))
             3276, "full-scale task", memory_gb=4),
    # The long task of the pair (docs/guest-dessert-task.md): four tarts, three rooms, a break.
    # middle-interface decisions: 2x its oracle (guest_dessert_interact.BUDGET; traces in
    # assets/evaluation/guest-dessert-middle-v1/); the native interface sets its own 105,578
    # (GuestDessertConfig(interface="native"), NATIVE_MAX_STEPS = GUEST_DESSERT_NATIVE_BUDGET)
    TaskSpec("mobile_manipulation/guest-dessert-v1", "mobile_manipulation", "guest_dessert", "guest-dessert",
             "Make four tarts for guests in another room, across a break (30 milestones)",
             GUEST_DESSERT_BUDGET, "full-scale task", memory_gb=6),
)

# Public names resolve to the same backend keys used by existing tools.
WORLD_KEYS = {"sparshoal": "teyvat", "redpine": "wildlands", "rivetcliff": "skylands"}
SURVEY_TASKS = {"gale": "cleansing", "meridian": "desert"}


PUBLIC_WORLDS = {v: k for k, v in WORLD_KEYS.items()}
PUBLIC_SURVEYS = {v: k for k, v in SURVEY_TASKS.items()}
WORLD_REVISIONS = {"teyvat": "sparshoal-survey-v4", "wildlands": "redpine-patrol-v1",
                   "skylands": "rivetcliff-freight-v1"}


def backend_key(environment):
    return WORLD_KEYS.get(environment, environment)


# Earlier IDs, kept so recorded configs and results still resolve.
ALIASES = {"skylands/campaign-a-v1": "skylands/task-a-v1",
           "skylands/campaign-b-v1": "skylands/task-b-v1"}

# Removed tasks: kept so old configs fail with a clear message.
REMOVED = {
    **{task_id: "the legacy survey worlds were removed; use sparshoal/gale-v1 "
                "or sparshoal/meridian-v1 on the shared island"
       for task_id in ("teyvat/exploration-v1", "teyvat/reference-a-v1", "teyvat/reference-b-v1")},
    "teyvat/summit-v1": "Frostfall Spire (teyvat/summit-v1) was removed from the benchmark; "
                        "use sparshoal/gale-v1 or sparshoal/meridian-v1 on the shared island",
}


# The task make_env builds when no task is named.
DEFAULT_TASKS = {"teyvat": "cleansing", "wildlands": "survival", "skylands": "bridge",
                 "mobile_manipulation": "lemon-tart"}


def task_specs():
    return TASKS


def resolve_task(environment, name=None):
    """The TaskSpec for a task name within an environment, or None for an
    environment that has no registered tasks."""
    environment = backend_key(environment)
    if environment == "teyvat":
        name = SURVEY_TASKS.get(name, name)
    specs = [spec for spec in TASKS if spec.environment == environment]
    if not specs:
        return None
    name = DEFAULT_TASKS[environment] if name is None else name
    for spec in specs:
        if spec.name == name:
            return spec
    raise ValueError(f"unknown {environment} task {name!r}; choose from {tuple(s.name for s in specs)}")


def get_task(task_id):
    world, sep, task = task_id.partition("/")
    if sep and world in WORLD_KEYS:
        if world == "sparshoal":
            task = {"gale-v1": "cleansing-v1", "meridian-v1": "desert-v1"}.get(task, task)
        task_id = f"{backend_key(world)}/{task}"
    task_id = ALIASES.get(task_id, task_id)
    if task_id in REMOVED:
        raise ValueError(f"Task {task_id!r} was removed: {REMOVED[task_id]}")
    for spec in TASKS:
        if spec.id == task_id:
            return spec
    raise ValueError(f"Unknown task {task_id!r}; use 'owb list' to see runnable tasks")


def make_task(task_id, *, seed=7):
    return get_task(task_id).make(seed)
