from torch import nn
import numpy as np
import torch
from torch.distributions import Categorical
import yaml
import os

_CONF_PATH = os.path.join(os.path.dirname(__file__), '..', 'conf', 'conf.yaml')


class ActorCritic(nn.Module):
    with open(_CONF_PATH, 'r') as stream:
        conf = yaml.safe_load(stream)

    def __init__(self, global_obs, local_obs, action_dim, device):
        super(ActorCritic, self).__init__()
        self.device = device

        self.global_obs = global_obs
        self.local_obs = local_obs

        self.action_dim = action_dim

        self.cell_num = self.conf['NUM_CELL']
        # actor for discrete action space

        self.global_part_a = nn.Sequential(
            nn.Linear(self.global_obs, self.cell_num),
            nn.Tanh(),
            nn.Linear(self.cell_num, self.cell_num),
            nn.Tanh(),
        )
        self.local_part_a = nn.Sequential(
            nn.Linear(self.local_obs, self.cell_num),
            nn.Tanh(),
            nn.Linear(self.cell_num, self.cell_num),
            nn.Tanh(),
        )

        self.global_part_c = nn.Sequential(
            nn.Linear(self.global_obs, self.cell_num),
            nn.Tanh(),
            nn.Linear(self.cell_num, self.cell_num),
            nn.Tanh(),
        )
        self.local_part_c = nn.Sequential(
            nn.Linear(self.local_obs, self.cell_num),
            nn.Tanh(),
            nn.Linear(self.cell_num, self.cell_num),
            nn.Tanh(),
        )

        self.actor = nn.Sequential(
            nn.Linear(self.cell_num * 2, self.cell_num),
            nn.Tanh(),
            nn.Linear(self.cell_num, action_dim),
            nn.Softmax(dim=-1)
        )
        # critic

        self.critic = nn.Sequential(
            nn.Linear(self.cell_num * 2, self.cell_num),
            nn.Tanh(),
            nn.Linear(self.cell_num, 1)
        )

    def forward(self):
        raise NotImplementedError

    def act(self, state, mask):
        state = torch.unsqueeze(state, 0)
        state_global, state_local = state[:, :self.global_obs], state[:, self.global_obs:]

        global_out_a = self.global_part_a(state_global)
        local_out_a = self.local_part_a(state_local)
        out_a = torch.concat([global_out_a, local_out_a], dim=1)
        action_probs = self.actor(out_a)

        mask_tensor = torch.FloatTensor(mask).to(action_probs.device)
        masked_probs = action_probs * mask_tensor
        masked_probs = masked_probs / masked_probs.sum()
        dist = Categorical(masked_probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)

        global_out_c = self.global_part_c(state_global)
        local_out_c = self.local_part_c(state_local)
        out_c = torch.concat([global_out_c, local_out_c], dim=1)
        state_val = self.critic(out_c)

        return action.detach(), action_logprob.detach(), state_val.detach(), mask

    def evaluate(self, state, action, mask):
        state_global, state_local = state[:, :self.global_obs], state[:, self.global_obs:]

        global_out_a = self.global_part_a(state_global)
        local_out_a = self.local_part_a(state_local)
        out_a = torch.concat([global_out_a, local_out_a], dim=1)
        action_probs = self.actor(out_a)

        action_probs = torch.mul(action_probs, mask)
        action_probs = action_probs / action_probs.sum(dim=1, keepdim=True)

        dist = Categorical(action_probs)

        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        global_out_c = self.global_part_c(state_global)
        local_out_c = self.local_part_c(state_local)
        out_c = torch.concat([global_out_c, local_out_c], dim=1)
        state_values = self.critic(out_c)

        return action_logprobs, state_values, dist_entropy
