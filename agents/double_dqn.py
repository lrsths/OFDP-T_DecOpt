from torch import nn
import yaml
import os
import random
import torch
from torch import autograd
from collections import deque
import numpy as np

_CONF_PATH = os.path.join(os.path.dirname(__file__), '..', 'conf', 'conf.yaml')


class DQN(nn.Module):
    with open(_CONF_PATH, 'r') as stream:
        conf = yaml.safe_load(stream)

    def __init__(self, global_obs, local_obs, num_actions):
        super(DQN, self).__init__()

        use_cuda = torch.cuda.is_available()
        self.variable = lambda *args, **kwargs: autograd.Variable(*args,
                                                                  **kwargs).cuda() if use_cuda else autograd.Variable(
            *args, **kwargs)

        self.global_obs = global_obs
        self.local_obs = local_obs

        self.num_actions = num_actions

        self.num_atoms = int(self.conf['NUM_CELL'])

        self.global_info = nn.Sequential(
            nn.Linear(self.global_obs, self.num_atoms),
            nn.ReLU(),
            nn.Linear(self.num_atoms, self.num_atoms),
            nn.ReLU()
        )

        self.local_info = nn.Sequential(
            nn.Linear(self.local_obs, self.num_atoms),
            nn.ReLU(),
            nn.Linear(self.num_atoms, self.num_atoms),
            nn.ReLU()
        )
        self.combine = nn.Sequential(
            nn.Linear(self.num_atoms * 2, self.num_atoms),
            nn.ReLU(),
            nn.Linear(self.num_atoms, self.num_actions),
        )

    def forward(self, x):
        x_global, x_local = x[:, :self.global_obs], x[:, self.global_obs:]
        out1 = self.global_info(x_global)
        out2 = self.local_info(x_local)
        out = torch.cat([out1, out2], dim=1)
        return self.combine(out)

    def act(self, state, epsilon=None, fs=None, for_test=False):
        if for_test:
            state = self.variable(torch.FloatTensor(state).unsqueeze(0))
            q_value = self.forward(state)
            action = q_value.max(1)[1].data[0]
            return action

        if random.random() > epsilon:
            with torch.no_grad():
                state = self.variable(torch.FloatTensor(state).unsqueeze(0))
                q_value = self.forward(state)

                if fs:
                    q_value[0][1] = -1e5

                action = q_value.max(1)[1].data[0]
        else:
            if not fs:
                action = random.randrange(self.num_actions)
            else:
                action = np.random.choice([0, 2])
        return action


class ReplayBuffer(object):
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, delta_t=1.0):
        state = np.expand_dims(state, 0)
        next_state = np.expand_dims(next_state, 0)
        self.buffer.append([state, action, reward, next_state, done, delta_t])

    def sample(self, batch_size):
        state, action, reward, next_state, done, delta_t = zip(*random.sample(self.buffer, batch_size))
        return np.concatenate(state), action, reward, np.concatenate(next_state), done, delta_t

    def __len__(self):
        return len(self.buffer)
