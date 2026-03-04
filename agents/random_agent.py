import numpy as np


class BaseRandom(object):
    def __init__(self):
        self.name = "BaseRandom"

    @staticmethod
    def act(state, feasible_actions):
        return np.random.choice(feasible_actions)


class RandomP(BaseRandom):
    def __init__(self):
        super().__init__()
        self.name = "pickup-transfer"


class RandomD(BaseRandom):
    def __init__(self):
        super().__init__()
        self.name = 'delivery-transfer'


class RandomPD(BaseRandom):
    def __init__(self):
        super().__init__()
        self.name = 'pickup-delivery'
