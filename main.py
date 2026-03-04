import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from RL_food_delivery.agents.lower_agent import (PTAgent, TDAgent, PDAgent)
from RL_food_delivery.agents.upper_agent import UpperAgent
from RL_food_delivery.simulator.bpc_solver import Solver
from RL_food_delivery.simulator.rtv_solver import RTVSolver
from RL_food_delivery.utils.rtv import RTVSolverGraph, RTVGraph
from RL_food_delivery.simulator.env import Env
from RL_food_delivery.utils.ogap_lp import OGapLP

import logging
import os
from tqdm import tqdm
import numpy as np
import torch
import random
import yaml
from datetime import datetime

import wandb

use_wandb_logger = False
use_bpc_solver = False

if use_bpc_solver:
    from julia.api import Julia

    jl = Julia(compiled_modules=False)
    from julia import Main
    from RL_food_delivery.simulator.tools.jl_utils import JlPathGenerator

    Main.include("./pricing.jl/port.jl")
    milp_solver = JlPathGenerator(Main)

# random seed
random_seed = 1011
np.random.seed(random_seed)
torch.manual_seed(random_seed)
random.seed(random_seed)

_CONF_PATH = os.path.join(os.path.dirname(__file__), 'conf', 'conf.yaml')
with open(_CONF_PATH, 'r') as stream:
    conf = yaml.safe_load(stream)

for_test = conf['FOR_TEST']
mu_param = float(conf.get('MU', 1.0))
lambda_start = float(conf.get('LAMBDA_START', 1.0))
lambda_min = float(conf.get('LAMBDA_MIN', 0.0))
lambda_decay = float(conf.get('LAMBDA_DECAY', 0.995))
deploy_fleet_size = int(conf.get('DEPLOY_FLEET_SIZE', 5))

if use_wandb_logger:
    wandb.init(project="food_delivery_with_transfer",
               name=rf"experi_{datetime.now().strftime('%Y-%m%d-%H%M')}",
               config=conf)
else:
    wandb = None

env_paras = {"rl_courier_num": 5, "or_courier_num": 10, "order_num": 200, "transfer_num": 5}
deploy_fleet_size = min(deploy_fleet_size, env_paras["rl_courier_num"])

outer_rtv = RTVGraph()
outer_ogap_lp = OGapLP(env_paras['order_num'], env_paras['rl_courier_num'])
env_paras['rtv_guide'] = outer_rtv
env_paras['ogap_lp'] = outer_ogap_lp
env = Env(**env_paras)

upper_spec = {'env_spec': env.upper_env_spec, 'act_spec': env.upper_action_spec}
upper_agent = UpperAgent(**upper_spec)
lower_spec = {'env_spec': env.lower_env_spec, 'act_spec': env.lower_action_spec}
lower_options = [PTAgent(**lower_spec), TDAgent(**lower_spec), PDAgent(**lower_spec)]
agent_list = list(range(env_paras["rl_courier_num"]))

_res_dir = os.path.join(os.path.dirname(__file__), 'res')
if for_test:
    upper_agent.target_policy.load_state_dict(torch.load(os.path.join(_res_dir, "upper_policy.pth")))
    upper_agent.current_policy.load_state_dict(torch.load(os.path.join(_res_dir, "upper_policy.pth")))
    upper_agent.test = True
    for o in lower_options:
        o.policy.load_state_dict(torch.load(os.path.join(_res_dir, f"{o.name}.pth")))
        o.policy_old.load_state_dict(torch.load(os.path.join(_res_dir, f"{o.name}.pth")))
        o.test = True

# logger
g_reward = []
upper_loss = []
rl_half_order_num = []
lp_served_half_order_num = []

rl_finish_order = [np.zeros(shape=int(conf['GAME_EPOCH'])) for _ in range(len(lower_options))]

for g_i in tqdm(range(int(conf['GAME_EPOCH']))):
    env.reset()
    lambda_weight = max(lambda_min, lambda_start * (lambda_decay ** g_i))

    trans_buffer = []    # list of {state, action, R_lo, next_state, option_key}
    agent_routes = {}    # {agent_idx: [order_ids]} for OGAP
    pre_state = None
    pre_action = None
    pre_R_lo = None
    pre_delta_t = 1.0
    pre_option_key = None   # (f_agent_idx, option_within_agent_idx)

    g_reward.append(0)

    g_epoch_act_logger = []
    g_epoch_half_logger = []

    pt_transfer_logger = dict(zip(range(env.transfer_num), [[] for _ in range(env.transfer_num)]))
    td_transfer_logger = dict(zip(range(env.transfer_num), [[] for _ in range(env.transfer_num)]))
    stop_half_order = False

    if for_test:
        deploy_n = min(deploy_fleet_size, len(agent_list))
        scored_agents = []
        for a_idx in agent_list:
            upper_state = env.get_upper_obs(courier_idx=a_idx)
            q_values = upper_agent.get_q_values(upper_state)
            scored_agents.append((a_idx, float(np.mean(q_values))))
        scored_agents = sorted(scored_agents, key=lambda x: x[1], reverse=True)
        active_agents = [a_idx for a_idx, _ in scored_agents[:deploy_n]]
    else:
        sampled_n = random.randint(1, len(agent_list))
        active_agents = random.sample(agent_list, k=sampled_n)

    for f_agent_idx in active_agents:
        s_agent_fully_used = False
        s_first_assign = True
        pre_t = 0
        s_agent_work = []

        while True:
            # upper action takes action
            if s_first_assign:
                upper_state = env.get_upper_obs(courier_idx=f_agent_idx)
            else:
                upper_state = env.get_upper_obs()
            upper_action = upper_agent.choose_action(upper_state, s_first_assign)

            # Complete pending transition (next_state = current upper_state)
            if pre_state is not None:
                trans_buffer.append({
                    'state': pre_state,
                    'action': pre_action,
                    'R_lo': pre_R_lo,
                    'next_state': upper_state,
                    'delta_t': pre_delta_t,
                    'option_key': pre_option_key,
                })

            if env.rl_t is None:
                pre_t = 0
            else:
                pre_t = env.rl_t
            s_agent_fully_used = env.step(f_agent_idx, option=lower_options[upper_action],
                                          first_assign=s_first_assign, wandb_logger=wandb)

            option_time = max((env.rl_t - pre_t) / 10, 1e-6)

            if not s_agent_fully_used:
                # use accumulated low-level pseudo-reward as upper reward term R_lo
                pre_R_lo = env.epoch_rl_option_reward[-1][-1]
                g_epoch_half_logger.append(env.rl_path)
                pre_option_key = (f_agent_idx, len(env.epoch_rl_options[-1]) - 1)
            else:
                pre_R_lo = 0.0
                pre_option_key = None   # terminal / wasted transition

            pre_state = upper_state
            pre_action = upper_action
            pre_delta_t = option_time
            g_epoch_act_logger.append(pre_action)

            if use_wandb_logger:
                wandb.log({'upper_action': upper_action,
                           rf'option_{upper_action}': pre_R_lo})

            rl_finish_order[upper_action][g_i] += len(env.rl_path)

            s_agent_work.append(env.rl_path)

            s_first_assign = False
            if s_agent_fully_used:
                s_agent_served_order = []
                for s_slice in s_agent_work:
                    if len(s_slice) > 0:
                        s_agent_served_order.extend(s_slice)
                s_agent_served_order = list(set(s_agent_served_order))

                if use_wandb_logger:
                    wandb.log({'rl_agent_served_order': len(s_agent_served_order)})

                agent_routes[f_agent_idx] = s_agent_served_order   # store for OGAP

                env.rl_grid = None  # reset the agent
                env.rl_t = None
                env.current_agent_idx = None
                env.epoch_used_agent.append(f_agent_idx)
                break  # switch to the next agent

    # at this stage, we finish assigning all rl couriers, then solve the second-step LAP/RSP on residual PD orders

    """RTV part"""
    s_info_config = env.create_left_pdp_config()

    if use_bpc_solver:
        solver = Solver(sp_solver=milp_solver,
                        problem_type='max_revenue',
                        set_darp_paths=None,
                        inputConfig=s_info_config,
                        logger=logging)
        terminal_reward, served_half_orders = solver.solve()
        unserved_half_order = [0]

    else:

        rtv_solver_graph = RTVSolverGraph()
        solver = RTVSolver(rtv_solver_graph)
        solver.receive_input_config(s_info_config)
        terminal_reward, served_half_orders, unserved_half_order = solver.solve()

        if use_wandb_logger:
            wandb.log({'milp_served_order': terminal_reward,
                       'served_half_order': len(served_half_orders),
                       'unserved_half_order': len(unserved_half_order),
                       'total_half_order': len(served_half_orders) + len(unserved_half_order), })

    # ILP guidance: Lambda = Jaccard(R_{v,omega}, R_v^{ILP})
    lambda_values = {}  # {(agent_idx, option_idx): float}
    ilp_route_by_agent = {}
    for f_agent_idx, served_orders in agent_routes.items():
        env.ogap_lp.add_column(f_agent_idx, served_orders)

    for f_agent_idx, served_orders in agent_routes.items():
        ilp_res = env.ogap_lp.check_courier_solution(f_agent_idx, served_orders)
        ilp_route_by_agent[f_agent_idx] = set(ilp_res['ilp_route'])

    for seq_i, agent_id in enumerate(env.epoch_rl_agent_ids):
        for option_i, option_path in enumerate(env.epoch_rl_orders[seq_i]):
            option_orders = {o_id for o_id in option_path if o_id < env.order_num}
            ilp_orders = ilp_route_by_agent.get(agent_id, set())
            union_set = option_orders | ilp_orders
            if len(union_set) == 0:
                lambda_values[(agent_id, option_i)] = 1.0
            else:
                lambda_values[(agent_id, option_i)] = len(option_orders & ilp_orders) / len(union_set)

    # mu_omega attribution for each (agent, option) pair
    left_order_id = [i for i in range(env.order_num) if i not in env.epoch_full_order]
    global_to_local = {gid: lid for lid, gid in enumerate(left_order_id)}

    mu_omega_dict = {}  # {(a_i, o_i): float}
    option_transfer_local = {}
    for seq_i, agent_id in enumerate(env.epoch_rl_agent_ids):
        for o_i, option_name in enumerate(env.epoch_rl_options[seq_i]):
            key = (agent_id, o_i)
            path = env.epoch_rl_orders[seq_i][o_i]

            if option_name == "pickup-transfer":
                transferred_global = [oid for oid in path[:-1] if oid < env.order_num]
            elif option_name == "transfer-delivery":
                transferred_global = [oid for oid in path[1:] if oid < env.order_num]
            else:
                mu_omega_dict[key] = 0.0
                option_transfer_local[key] = set()
                continue

            transferred_local = {
                global_to_local[gid] for gid in transferred_global
                if gid in global_to_local
            }
            if not transferred_local:
                mu_omega_dict[key] = 0.0
                option_transfer_local[key] = set()
                continue
            option_transfer_local[key] = transferred_local

    # Selected second-step routes: y_{rv}^* = 1 if courier v has a non-empty chosen route.
    selected_second_step_routes = []
    for _, courier_path in solver.courier_res.items():
        route_orders = set(courier_path)
        if len(route_orders) > 0:
            selected_second_step_routes.append(route_orders)

    for key, transferred_local in option_transfer_local.items():
        if len(transferred_local) == 0:
            mu_omega_dict[key] = 0.0
            continue
        mu_omega = 0.0
        for route_orders in selected_second_step_routes:
            # Eq. (19): mu_omega = sum_{r,v} y_{rv}^* * (|R_{v,omega} \cap r| / |r|) * mu
            overlap = len(transferred_local & route_orders)
            if overlap > 0:
                mu_omega += overlap / len(route_orders) * mu_param
        mu_omega_dict[key] = mu_omega

    # Push buffered transitions with R_hi = R_lo - mu_omega + lambda_weight * Lambda
    for trans in trans_buffer:
        opt_key = trans['option_key']
        R_lo = trans['R_lo']
        if opt_key is not None:
            mu_omega = mu_omega_dict.get(opt_key, 0.0)
            lambda_val = lambda_values.get(opt_key, 0.0)
            R_hi = R_lo - mu_omega + lambda_weight * lambda_val
        else:
            R_hi = R_lo  # wasted/terminal transition
        g_reward[-1] += R_hi
        upper_agent.replay_buffer.push(
            trans['state'], trans['action'], R_hi, trans['next_state'], 0, trans['delta_t'])

    # Terminal reward: mu_T = \hat Z - sum_omega mu_omega
    hat_z = terminal_reward
    terminal_R = hat_z - sum(mu_omega_dict.values())
    terminal_state = np.zeros_like(pre_state)
    upper_agent.replay_buffer.push(pre_state, pre_action, terminal_R, terminal_state, 1, 1.0)
    g_reward[-1] += terminal_R

    # print(terminal_reward, served_half_orders, unserved_half_order)
    # raise SystemError
    """ PPO-RTV part"""

    lp_served_half_order_num.append(len(served_half_orders))

    # print("terminal_reward:", terminal_reward, "\ttotal_half_order: ",
    #       len(served_half_orders) + len(unserved_half_order), "\tunserved_half_order: ", len(unserved_half_order))

    # raise SystemError
    # upper-level training
    if not for_test:
        if len(upper_agent.replay_buffer) >= upper_agent.buffer_size:
            upper_loss.extend(upper_agent.train(64, wandb))

        # lower-level training
        for o in lower_options:
            if len(o.buffer.is_terminals) >= 30:  # PPO training threshold
                o.update(wandb)

# save results:
_temp_dir = os.path.join(os.path.dirname(__file__), 'temp')
os.makedirs(_temp_dir, exist_ok=True)
np.save(os.path.join(_temp_dir, "ppo_served_orders.npy"), rl_finish_order)
np.save(os.path.join(_temp_dir, "served_orders.npy"), g_reward)
np.save(os.path.join(_temp_dir, "dqn_loss.npy"), upper_loss)
np.save(os.path.join(_temp_dir, "rl_half_order.npy"), rl_half_order_num)
np.save(os.path.join(_temp_dir, "lp_served_half_order.npy"), lp_served_half_order_num)

if not for_test:
    # save model
    torch.save(upper_agent.target_policy.state_dict(), os.path.join(_temp_dir, "upper_policy.pth"))
    for o in lower_options:
        torch.save(o.policy.state_dict(), os.path.join(_temp_dir, f"{o.name}.pth"))

if use_wandb_logger:
    wandb.finish()
