class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.step_dts = []
        self.state_values = []
        self.is_terminals = []
        self.mask = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.step_dts[:]
        del self.state_values[:]
        del self.is_terminals[:]
        del self.mask[:]
