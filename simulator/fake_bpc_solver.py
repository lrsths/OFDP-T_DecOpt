import numpy as np


class FakeBPCSolver(object):
    def __init__(self):
        pass

    def solve(self, **kwargs):
        return np.random.rand()
