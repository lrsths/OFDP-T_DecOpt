import numpy as np


class RandomPolicy(object):
    def __init__(self):
        pass

    @staticmethod
    def act():
        return np.random.randint(0, 3, size=1)[0]
