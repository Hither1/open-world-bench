"""A minimal agent: owb run --task rivetcliff/bridge-v1 --agent examples.random_agent:Agent --max-steps 8 --output runs/custom."""


class Agent:
    def __init__(self, action_space):
        self.action_space = action_space
        self.memory = []

    def reset(self, seed):
        """Start a new episode; memory never carries between evaluation seeds."""
        self.action_space.seed(seed)
        self.memory.clear()

    def __call__(self, observation):
        """Read RGB/sensors/text, then return one valid action. No evaluator info."""
        return self.action_space.sample()
