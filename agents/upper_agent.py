from RL_food_delivery.agents.double_dqn import DQN, ReplayBuffer
import math
import os
from torch import optim
from torch import autograd
import numpy as np
import yaml
import torch

_CONF_PATH = os.path.join(os.path.dirname(__file__), '..', 'conf', 'conf.yaml')

# this code comes from:
# https://github.com/higgsfield/RL-Adventure

class UpperAgent(object):
    with open(_CONF_PATH, 'r') as stream:
        conf = yaml.safe_load(stream)

    def __init__(self, env_spec, act_spec):

        use_cuda = torch.cuda.is_available()
        self.variable = lambda *args, **kwargs: autograd.Variable(
            *args, **kwargs).cuda() if use_cuda else autograd.Variable(*args, **kwargs)

        self.env_spec = env_spec
        self.act_spec = act_spec

        self.lr = float(self.conf['DQN_LR'])
        self.buffer_size = int(self.conf['DQN_BUFFER_SIZE'])
        self.k_epochs = int(self.conf['K_EPOCHS_UP'])

        self.tau = self.conf['SOFT_UPDATE']
        self.gamma = self.conf['GAMMA']

        self.eps_start = self.conf['EPS_START']
        self.eps_end = self.conf['EPS_END']
        self.eps_decay = self.conf['EPS_DECAY']

        self.train_count = 0

        self.epsilon_by_frame = lambda frame_idx: self.eps_end + (self.eps_start - self.eps_end) * math.exp(
            -1. * frame_idx / self.eps_decay)

        self.current_policy = DQN(self.env_spec['global_obs'], self.env_spec['local_obs'], self.act_spec['action_size'])
        self.target_policy = DQN(self.env_spec['global_obs'], self.env_spec['local_obs'], self.act_spec['action_size'])
        if use_cuda:
            self.current_policy = self.current_policy.cuda()
            self.target_policy = self.target_policy.cuda()

        self.optimizer = optim.Adam(self.current_policy.parameters(), self.lr)
        self.replay_buffer = ReplayBuffer(self.buffer_size)

        self.target_policy.load_state_dict(self.current_policy.state_dict())

        self.test = False

    def update_target(self):
        for target_param, current_param in zip(self.target_policy.parameters(), self.current_policy.parameters()):
            target_param.data.copy_(self.tau * current_param.data + (1.0 - self.tau) * target_param.data)

    def choose_action(self, observation, cfs):
        if not self.test:
            return self.current_policy.act(observation, self.epsilon_by_frame(self.train_count), cfs)
        else:
            return self.current_policy.act(observation, for_test=self.test)

    def train(self, batch_size, wandb_logger=None):
        loss_list = []
        for _ in range(self.k_epochs):
            state, action, reward, next_state, done, delta_t = self.replay_buffer.sample(batch_size)

            state = self.variable(torch.FloatTensor(np.float32(state)))
            next_state = self.variable(torch.FloatTensor(np.float32(next_state)))
            action = self.variable(torch.LongTensor(action))
            reward = self.variable(torch.FloatTensor(reward))
            done = self.variable(torch.FloatTensor(done))
            delta_t = self.variable(torch.FloatTensor(delta_t))

            q_values = self.current_policy(state)
            next_q_values = self.current_policy(next_state)
            next_q_state_values = self.target_policy(next_state)

            q_value = q_values.gather(1, action.unsqueeze(1)).squeeze(1)
            next_q_value = next_q_state_values.gather(1, torch.max(next_q_values, 1)[1].unsqueeze(1)).squeeze(1)
            discount = torch.pow(self.gamma * torch.ones_like(delta_t), delta_t)
            expected_q_value = reward + discount * next_q_value * (1 - done)
            loss = (q_value - self.variable(expected_q_value.data)).pow(2).mean()
            if wandb_logger is not None:
                wandb_logger.log({'upper_loss': loss.item()})
            loss_list.append(loss.item())
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # we use soft target policy update
            self.update_target()

        self.train_count += self.k_epochs

        return loss_list

    def get_q_values(self, observation):
        with torch.no_grad():
            state = self.variable(torch.FloatTensor(np.float32(observation)).unsqueeze(0))
            q_values = self.current_policy(state).squeeze(0).detach().cpu().numpy()
        return q_values
