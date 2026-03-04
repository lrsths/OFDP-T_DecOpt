import numpy as np
import torch
from torch import nn
import yaml
import os
from RL_food_delivery.agents.buffer import RolloutBuffer
from RL_food_delivery.agents.actor_critic import ActorCritic

_CONF_PATH = os.path.join(os.path.dirname(__file__), '..', 'conf', 'conf.yaml')


class LowerAgent(object):
    with open(_CONF_PATH, 'r') as stream:
        conf = yaml.safe_load(stream)

    def __init__(self, env_spec, act_spec):

        self.gamma = float(self.conf['GAMMA'])
        self.lambda_v = float(self.conf['LAM_V'])
        self.clip_epsilon = float(self.conf['CLIP_E'])
        self.k_epochs = int(self.conf['K_EPOCHS'])
        self.entropy_eps = float(self.conf['ENTROPY_E'])
        self.a_lr = float(self.conf['A_LR'])
        self.c_lr = float(self.conf['C_LR'])
        self.total_frames = int(self.conf['TOTAL_FRAMES'])
        self.batch_size = int(self.conf['BATCH_SIZE'])
        self.train_repeat = int(self.conf['TRAIN_REPEAT'])

        self.rtv_eps_init = float(self.conf['PPO_EPS'])
        self.rtv_eps_min = float(self.conf['PPO_EPS_MIN'])
        self.rtv_eps_decay = float(self.conf['PPO_EPS_DECAY'])

        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.env_spec = env_spec
        self.act_spec = act_spec
        self.name = None

        self.train_counter = 0

        self.buffer = RolloutBuffer()
        self.policy = ActorCritic(self.env_spec['global_obs'], self.env_spec['local_obs'], self.act_spec['action_size'],
                                  self.device).to(self.device)

        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': self.a_lr},
            {'params': self.policy.critic.parameters(), 'lr': self.c_lr},
        ])

        self.policy_old = ActorCritic(self.env_spec['global_obs'], self.env_spec['local_obs'],
                                      self.act_spec['action_size'],
                                      self.device).to(self.device)

        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MSELoss = nn.MSELoss()

        self.actor_loss = []
        self.critic_loss = []

        self.test = True

    def select_action(self, observation, feasible_acts):

        with torch.no_grad():
            state = torch.FloatTensor(observation).to(self.device)
            action, action_logprob, state_val, mask = self.policy_old.act(state, feasible_acts)

        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.logprobs.append(action_logprob)
        self.buffer.state_values.append(state_val)
        self.buffer.mask.append(mask)

        return action.item()

    def update(self, wandb_logger=None):

        # Monte Carlo estimate of returns
        rewards = []
        discounted_reward = 0
        for reward, step_dt, is_terminal in zip(
                reversed(self.buffer.rewards),
                reversed(self.buffer.step_dts),
                reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + ((self.gamma ** step_dt) * discounted_reward)
            rewards.insert(0, discounted_reward)

        # Normalizing the rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        # convert list to tensor
        old_states = torch.squeeze(torch.stack(self.buffer.states, dim=0)).detach().to(self.device)
        old_actions = torch.squeeze(torch.stack(self.buffer.actions, dim=0)).detach().to(self.device)
        old_logprobs = torch.squeeze(torch.stack(self.buffer.logprobs, dim=0)).detach().to(self.device)
        old_state_values = torch.squeeze(torch.stack(self.buffer.state_values, dim=0)).detach().to(self.device)
        old_mask = torch.squeeze(torch.from_numpy(np.array(self.buffer.mask))).detach().to(self.device)

        # calculate advantages
        advantages = rewards.detach() - old_state_values.detach()

        # Optimize policy for K epochs
        for _ in range(self.k_epochs):
            # Evaluating old actions and values (this is for the new policy)
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions, old_mask)

            # match state_values tensor dimensions with rewards tensor
            state_values = torch.squeeze(state_values)

            # Finding the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Finding Surrogate Loss
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages

            # final loss of clipped objective PPO
            loss = -torch.min(surr1, surr2) + 0.5 * self.MSELoss(state_values,
                                                                 rewards) - self.entropy_eps * dist_entropy

            # if wandb_logger is not None:
            #     wandb_logger.log({rf"{self.name}_loss":loss.detach().cpu().numpy()})

            # self.actor_loss.append(-torch.min(surr1, surr2).item() - self.entropy_eps * dist_entropy.item())
            # self.critic_loss.append(torch.mean(torch.square(rewards - state_values.detach())))

            # take gradient step
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()

        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # clear buffer
        self.buffer.clear()

        # update rtv eps
        self.update_rtv_eps()

    def update_rtv_eps(self):
        self.rtv_eps_init = np.max([self.rtv_eps_min, self.rtv_eps_init * self.rtv_eps_decay])


class PTAgent(LowerAgent):
    def __init__(self, env_spec, act_spec):
        super().__init__(env_spec, act_spec)
        self.name = "pickup-transfer"


class TDAgent(LowerAgent):
    def __init__(self, env_spec, act_spec):
        super().__init__(env_spec, act_spec)
        self.name = "transfer-delivery"


class PDAgent(LowerAgent):
    def __init__(self, env_spec, act_spec):
        super().__init__(env_spec, act_spec)
        self.name = "pickup-delivery"
