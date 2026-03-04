from torch import nn
import torch.nn.functional as F
import torch
from RL_food_delivery.agents.rainbow_utils import NoisyLinear
from torch import autograd
import yaml


class RainbowDQN(nn.Module):
    try:
        with open(r'../conf/conf.yaml', 'r') as stream:
            conf = yaml.safe_load(stream)
    except FileNotFoundError:
        with open(r'./conf/conf.yaml', 'r') as stream:
            conf = yaml.safe_load(stream)

    def __init__(self, num_inputs, num_actions):
        super(RainbowDQN, self).__init__()

        use_cuda = torch.cuda.is_available()
        self.variable = lambda *args, **kwargs: autograd.Variable(
            *args, **kwargs).cuda() if use_cuda else autograd.Variable(*args, **kwargs)

        self.num_inputs = num_inputs
        self.num_actions = num_actions

        self.num_atoms = int(self.conf['NUM_ATOMS'])
        self.v_min = int(self.conf['VMIN'])
        self.v_max = int(self.conf['VMAX'])
        self.num_cell = int(self.conf['NUM_CELL'])

        self.linear1 = nn.Linear(num_inputs, 32)
        self.linear2 = nn.Linear(32, 64)

        self.noisy_value1 = NoisyLinear(64, 64, use_cuda=use_cuda)
        self.noisy_value2 = NoisyLinear(64, self.num_atoms, use_cuda=use_cuda)

        self.noisy_advantage1 = NoisyLinear(64, 64, use_cuda=use_cuda)
        self.noisy_advantage2 = NoisyLinear(64, self.num_atoms * self.num_actions, use_cuda=use_cuda)

    def forward(self, x):
        batch_size = x.size(0)

        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))

        value = F.relu(self.noisy_value1(x))
        value = self.noisy_value2(value)

        advantage = F.relu(self.noisy_advantage1(x))
        advantage = self.noisy_advantage2(advantage)

        value = value.view(batch_size, 1, self.num_atoms)
        advantage = advantage.view(batch_size, self.num_actions, self.num_atoms)

        x = value + advantage - advantage.mean(1, keepdim=True)
        x = F.softmax(x.view(-1, self.num_atoms), dim=-1).view(-1, self.num_actions, self.num_atoms)

        return x

    def reset_noise(self):
        self.noisy_value1.reset_noise()
        self.noisy_value2.reset_noise()
        self.noisy_advantage1.reset_noise()
        self.noisy_advantage2.reset_noise()

    def act(self, state):
        with torch.no_grad():
            state = self.variable(torch.FloatTensor(state).unsqueeze(0))
            dist = self.forward(state).data.cpu()

            dist = dist * torch.linspace(self.v_min, self.v_max, self.num_atoms)

            print("inner check: ", dist)

            action = dist.sum(2).max(1)[1].numpy()[0]
        return action
