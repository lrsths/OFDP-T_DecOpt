import numpy as np
import pandas as pd
from collections import Counter
import math

from RL_food_delivery.agents.lower_agent import LowerAgent
from RL_food_delivery.utils.util_funs import haversine, is_point_in_polygon
import os
from RL_food_delivery.utils.order_pre import DataPre
import yaml
from copy import deepcopy
import torch


class Env(object):
    project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(project_folder, 'conf', 'conf.yaml'), 'r') as stream:
        conf = yaml.safe_load(stream)

    def __init__(self, **env_config):
        _data_path = os.path.join(self.project_folder, 'simulator', 'tsl_data', 'all_waybill_info_meituan_0322.csv')
        if not os.path.exists(_data_path):
            raise FileNotFoundError(
                f"Dataset not found at {_data_path}.\n"
                "Please download it from: https://github.com/meituan/Meituan-INFORMS-TSL-Research-Challenge\n"
                "and place all_waybill_info_meituan_0322.csv in RL_food_delivery/simulator/tsl_data/"
            )
        order_courier_pd = pd.read_csv(_data_path)
        self.rl_courier_num = env_config['rl_courier_num']
        self.or_courier_num = env_config['or_courier_num']
        self.order_num = env_config['order_num']
        self.transfer_num = env_config['transfer_num']

        self.rtv_guide = env_config['rtv_guide']
        self.ogap_lp = env_config['ogap_lp']

        self.vehicle_capacity = self.conf['MAX_GROUP_SIZE']
        self.order_rev = self.conf['ORDER_REV']
        self.transfer_buffer = self.conf['TRANSFER_BUFFER']
        self.instance_repeat = int(self.conf['INSTANCE_REPEAT'])
        self.mu_param = float(self.conf.get('MU', 1.0))
        self.tau_m = float(self.conf.get('TAU_M', 0.0))

        self.order_datasets = DataPre(order_courier_pd, self.rl_courier_num, self.or_courier_num, self.order_num,
                                      self.transfer_num)
        self.rl_location = None
        self.rl_t = None
        self.rl_grid = None
        self.current_agent_idx = None
        self.rl_reward = None
        self.reward_lp = None

        self._create_env_act_spec()

        self.fixed_epoch_info = self.order_datasets.pre_process()
        self.rtv_guide.put_instance(self.fixed_epoch_info)

        # logger
        self.epoch_reward = []
        self.single_instance_count = 0

        # for IDE
        self.epoch_rl_location = np.zeros(1)
        self.epoch_t_location = np.zeros(1)
        self.epoch_p_location = np.zeros(1)
        self.epoch_p_grid = np.zeros(1)
        self.epoch_t_grid = np.zeros(1)
        self.epoch_d_location = np.zeros(1)
        self.epoch_d_grid = np.zeros(1)
        self.epoch_p_t = np.zeros(1)
        self.epoch_d_t = np.zeros(1)
        self.epoch_rl_location = np.zeros(1)
        self.epoch_rl_t = np.zeros(1)
        self.epoch_rl_grid = np.zeros(1)
        self.epoch_grid = np.zeros(1)
        self.epoch_or_location = np.zeros(1)
        self.epoch_or_grid = np.zeros(1)
        self.epoch_or_t = np.zeros(1)

    def reset(self):

        self._flash_scene()
        self.epoch_reward.append(0)
        if self.single_instance_count > 0 and self.single_instance_count % self.instance_repeat == 0:
            self.fixed_epoch_info = self.order_datasets.pre_process()
            self.rtv_guide.put_instance(self.fixed_epoch_info)
            self.ogap_lp.renew_buffer()

        else:
            self.rtv_guide.renew_instance()

        self.single_instance_count += 1

    def _create_env_act_spec(self):

        self.upper_env_spec = {'global_obs': self.order_datasets.total_grid * 5,
                               'local_obs': self.order_datasets.total_grid + 1}
        self.upper_action_spec = {'action_size': 3}

        self.lower_env_spec = {'global_obs': self.order_datasets.total_grid * 5,
                               'local_obs': self.order_datasets.total_grid * 2 + 1}
        self.lower_action_spec = {'action_size': self.order_datasets.total_grid + self.transfer_num}

    def _travel_time(self, loc1, loc2):
        dis = haversine(loc1[1], loc1[0], loc2[1], loc2[0])
        return dis / self.conf['COURIER_SPD']

    def _flash_scene(self):
        # we change instance in self.reset()

        self.epoch_info = deepcopy(self.fixed_epoch_info)

        attribute_mapping = {
            "rl_courier_location": "epoch_rl_location",
            "rl_courier_grid": "epoch_rl_grid",
            "or_courier_location": "epoch_or_location",
            "or_courier_grid": "epoch_or_grid",
            "order_pickup_location": "epoch_p_location",
            "order_pickup_grid": "epoch_p_grid",
            "order_delivery_location": "epoch_d_location",
            "order_delivery_grid": "epoch_d_grid",
            "transfer_location": "epoch_t_location",
            "transfer_grid": "epoch_t_grid",
            "order_pickup_time": "epoch_p_t",
            "order_delivery_time": "epoch_d_t",
            "rl_courier_available_time": "epoch_rl_t",
            "or_courier_available_time": "epoch_or_t",
            "total_grid": "epoch_grid",
        }

        for source_attr, target_attr in attribute_mapping.items():
            setattr(self, target_attr, getattr(self.epoch_info, source_attr))

        self.epoch_rl_options = []
        self.epoch_rl_max_delay = []
        self.epoch_rl_orders = []
        self.epoch_rl_agent_ids = []

        self.epoch_rl_option_reward = []

        self.epoch_full_order = []
        self.epoch_half_order = []
        self.half_pt_transfer = {}
        self.half_pt_t = {}
        self.half_td_transfer = {}
        self.half_td_t = {}

        self.epoch_served_order = []
        self.epoch_used_agent = []

        self.pt_action_epoch_logger = []
        self.td_action_epoch_logger = []
        self.order_id_convertor = {}
        self.current_agent_idx = None

    def _set_new_agent(self, agent_idx, first_assign=True):

        self.current_agent_idx = agent_idx
        if first_assign:
            self.rl_location = self.epoch_rl_location[agent_idx]
            self.rl_grid = np.zeros(shape=self.epoch_grid)
            self.rl_grid[self.epoch_rl_grid[agent_idx]] = 1
            self.rl_t = self.epoch_rl_t[agent_idx]
            self.epoch_rl_options.append([])
            self.epoch_rl_max_delay.append([])
            self.epoch_rl_orders.append([])
            self.epoch_rl_option_reward.append([])
            self.epoch_rl_agent_ids.append(agent_idx)

        self.rl_path = []
        self.rl_reward = None
        self.rl_travel_cost = 0

    def _get_lower_obs(self, feasible_actions, option_name):
        # local obs, the courier current info
        self.grid_order_pair = {}

        part_1 = self.rl_grid  # courier_location [n]
        part_2 = [self.rl_t]  # courier_time [n]

        part_25 = np.zeros(shape=self.order_datasets.total_grid)
        part_3 = np.zeros(shape=self.order_datasets.total_grid)
        part_4 = np.zeros(shape=self.order_datasets.total_grid)

        if option_name == "pickup-transfer":

            for alr_node in self.epoch_p_grid[self.rl_path]:
                part_25[alr_node] += 1

            carried_ds = self.epoch_d_location[self.rl_path]
            for grid_idx, grid_avi in enumerate(feasible_actions[:self.order_datasets.total_grid]):
                if grid_avi:
                    grid_order = np.where(self.epoch_p_grid == grid_idx)[0]

                    grid_order = [g_i for g_i in grid_order if g_i not in self.epoch_served_order]

                    feasible_orders = self.order_feasible_check(option_name, grid_order)

                    temp_t = []
                    temp_d = []
                    for f_o in feasible_orders:
                        f_o_travel_time = self._travel_time(self.rl_location, self.epoch_p_location[f_o])
                        temp_t.append(np.max([self.rl_t + f_o_travel_time, self.epoch_p_t[f_o]]))

                        if len(carried_ds) > 0:
                            temp_d.append(np.min([self._travel_time(
                                d, self.epoch_d_location[f_o]) for d in carried_ds]))
                        else:
                            temp_d.append(0)
                    temp_idx = [t - d for t, d in zip(temp_t, temp_d)]
                    g_o_i = np.argmin(temp_idx)
                    self.grid_order_pair[grid_idx] = feasible_orders[g_o_i]
                    part_3[grid_idx] = temp_t[g_o_i]
                    part_4[grid_idx] = temp_d[g_o_i]

        elif option_name == "transfer-delivery":
            carried_ps = self.epoch_p_location[self.rl_path[1:]]

            if len(self.rl_path) > 1:
                for alr_node in self.epoch_p_grid[self.rl_path[1:]]:
                    part_25[alr_node] += 1

            for grid_idx, grid_avi in enumerate(feasible_actions[:self.order_datasets.total_grid]):
                if grid_avi:
                    grid_order = np.where(self.epoch_d_grid == grid_idx)[0]
                    grid_order = [g_i for g_i in grid_order if g_i not in self.epoch_served_order]

                    feasible_orders = self.order_feasible_check(option_name, grid_order)
                    temp_t = []
                    temp_d = []
                    for f_o in feasible_orders:
                        f_o_travel_time = self._travel_time(self.rl_location, self.epoch_d_location[f_o])
                        temp_t.append(np.max(self.rl_t + f_o_travel_time))

                        if len(carried_ps) > 0:
                            temp_d.append(np.min([self._travel_time(
                                p, self.epoch_p_location[f_o]) for p in carried_ps]))
                        else:
                            temp_d.append(0)

                    temp_idx = [t - d for t, d in zip(temp_t, temp_d)]
                    g_o_i = np.argmin(temp_idx)
                    self.grid_order_pair[grid_idx] = feasible_orders[g_o_i]
                    part_3[grid_idx] = temp_t[g_o_i]
                    part_4[grid_idx] = temp_d[g_o_i]

        elif option_name == "pickup-delivery":
            open_order_set = [num for num, count in Counter(self.rl_path).items() if count == 1]
            close_order_set = [num for num, count in Counter(self.rl_path).items() if count == 2]

            open_order_gird = self.epoch_d_grid[open_order_set]
            open_order_d_loc = self.epoch_d_location[open_order_set]

            for d_node in self.epoch_d_grid[close_order_set]:
                part_25[d_node] += 1
            for p_node in self.epoch_p_grid[list(set(self.rl_path))]:
                part_25[p_node] += 1

            for grid_idx, grid_avi in enumerate(feasible_actions):
                if grid_avi:

                    if grid_idx in open_order_gird:  # this is drop off node
                        drop_nodes = np.array(open_order_set)[np.where(open_order_gird == grid_idx)]

                        temp_av_nodes = []
                        for av_drop_node in drop_nodes:
                            delivery_time = self.rl_t + self._travel_time(self.rl_location,
                                                                          self.epoch_d_location[av_drop_node])
                            if self.check_open_order_feasible(delivery_time, av_drop_node, open_order_set,
                                                              drop_node=True):
                                temp_av_nodes.append(av_drop_node)

                        if len(temp_av_nodes) > 0:
                            av_drop_node_t = self.epoch_d_t[temp_av_nodes]
                            drop_node = np.array(temp_av_nodes)[np.argmin(av_drop_node_t)]
                            self.grid_order_pair[grid_idx] = drop_node
                            f_o_travel_time = self._travel_time(self.rl_location, self.epoch_d_location[drop_node])
                            part_3[grid_idx] = f_o_travel_time + self.rl_t
                            part_4[grid_idx] = 0
                        else:
                            feasible_actions[grid_idx] = 0

                    else:  # this is pickup node
                        grid_order = np.where(self.epoch_p_grid == grid_idx)[0]
                        grid_order = [g_i for g_i in grid_order if g_i not in self.epoch_served_order]
                        feasible_orders = self.order_feasible_check(option_name, grid_order)
                        temp_t = []
                        temp_d = []
                        for f_o in feasible_orders:
                            f_o_travel_time = self._travel_time(self.rl_location, self.epoch_p_location[f_o])
                            temp_t.append(np.max([self.rl_t + f_o_travel_time, self.epoch_p_t[f_o]]))

                            if len(open_order_d_loc) > 0:
                                temp_d.append(np.min([self._travel_time(
                                    d, self.epoch_d_location[f_o]) for d in open_order_d_loc]))
                            else:
                                temp_d.append(0)

                        temp_idx = [t - d for t, d in zip(temp_t, temp_d)]
                        g_o_i = np.argmin(temp_idx)
                        self.grid_order_pair[grid_idx] = feasible_orders[g_o_i]
                        part_3[grid_idx] = temp_t[g_o_i]
                        part_4[grid_idx] = temp_d[g_o_i]
        else:
            raise SystemError('wrong option name')

        part_5 = np.zeros(shape=self.order_datasets.total_grid)
        for t_grid in self.epoch_t_grid:
            part_5[t_grid] += 1

        # normalize the part 3
        part_3 = part_3 - np.array([self.rl_t if i > 0 else 0 for i in part_3])

        part_6 = np.zeros(shape=self.order_datasets.total_grid)
        part_7 = np.zeros(shape=self.order_datasets.total_grid)

        for o_id, (p_g_idx, d_g_idx, p_t, d_t) in enumerate(
                zip(self.epoch_p_grid, self.epoch_d_grid, self.epoch_p_t, self.epoch_d_t)):
            if o_id not in self.epoch_served_order:
                part_6[p_g_idx] += 1
                part_7[d_g_idx] += 1

        concat_obs = np.concatenate((part_1, part_2, part_25, part_3, part_4, part_5, part_6, part_7))

        return concat_obs

    def get_upper_obs(self, courier_idx=None):
        # we will output 8 parts
        # Part 1: the location of left idle RL couriers and OR couriers
        part_1_1 = np.zeros(shape=self.order_datasets.total_grid)
        if courier_idx is None:
            for a_idx in range(self.rl_courier_num):
                if a_idx not in self.epoch_used_agent:
                    if self.current_agent_idx is not None and a_idx == self.current_agent_idx and self.rl_grid is not None:
                        part_1_1[np.where(self.rl_grid == 1)[0]] += 1
                    else:
                        part_1_1[self.epoch_rl_grid[a_idx]] += 1
        else:
            for a_idx in range(self.rl_courier_num):
                if a_idx in self.epoch_used_agent and a_idx != courier_idx:
                    continue
                part_1_1[self.epoch_rl_grid[a_idx]] += 1

        part_1_2 = np.zeros(shape=self.order_datasets.total_grid)
        for a_idx in range(self.or_courier_num):
            part_1_2[self.epoch_or_grid[a_idx]] += 1

        # part 2 & 3 left order pickup grid and delivery grid
        # part 4 & 5 pickup and delivery time at node
        part_2 = np.zeros(shape=self.order_datasets.total_grid)
        part_3 = np.zeros(shape=self.order_datasets.total_grid)

        # part_4 = np.zeros(shape=self.order_datasets.total_grid)
        # part_5 = np.zeros(shape=self.order_datasets.total_grid)

        for o_id, (p_g_idx, d_g_idx, p_t, d_t) in enumerate(
                zip(self.epoch_p_grid, self.epoch_d_grid, self.epoch_p_t, self.epoch_d_t)):
            if o_id not in self.epoch_served_order:
                part_2[p_g_idx] += 1
                part_3[d_g_idx] += 1
                # part_4[p_g_idx] += p_t
                # part_5[d_g_idx] += d_t

        # part_4 = part_4 / (part_2 + 1e-5)
        # part_5 = part_5 / (part_3 + 1e-5)

        # part 6 transfer grid
        part_6 = np.zeros(shape=self.order_datasets.total_grid)
        for t_grid in self.epoch_t_grid:
            part_6[t_grid] += 1
        # part 7
        part_7 = np.zeros(shape=self.order_datasets.total_grid)
        if courier_idx is not None:
            part_7[self.epoch_rl_grid[courier_idx]] += 1
            part_8 = [self.epoch_rl_t[courier_idx]]
        else:
            if self.rl_grid is not None:
                part_7 = self.rl_grid
                part_8 = [self.rl_t]
            else:
                unused_agents = [a_idx for a_idx in range(self.rl_courier_num) if a_idx not in self.epoch_used_agent]
                if len(unused_agents) > 0:
                    next_idx = unused_agents[0]
                    part_7[self.epoch_rl_grid[next_idx]] += 1
                    part_8 = [self.epoch_rl_t[next_idx]]
                else:
                    part_7[self.epoch_rl_grid[0]] += 1
                    part_8 = [self.epoch_rl_t[0]]

        concat_obs = np.concatenate((part_1_1, part_1_2, part_2, part_3, part_6, part_7, part_8))

        return concat_obs

    def _get_current_occ_grid(self):
        p_grid = []
        d_grid = []
        for o_i in range(self.order_num):
            if o_i not in self.epoch_served_order:
                p_grid.append(self.epoch_p_grid[o_i])
                d_grid.append(self.epoch_d_grid[o_i])

        return set(p_grid), set(d_grid)

    def cal_depart_t(self, c_l, c_o, c_t):
        temp_t = deepcopy(c_t)
        temp_l = deepcopy(c_l)

        for idx, car_id in enumerate(c_o[::-1]):
            if car_id >= self.order_num:
                car_l = self.epoch_t_location[car_id - self.order_num]
            else:
                car_l = self.epoch_d_location[car_id]

            temp_t -= self._travel_time(temp_l, car_l)
            temp_l = car_l
        return temp_t

    def get_feasible_acts(self, option_name):
        # according to the agent current state, and we calculate the feasible grid online

        if option_name == "pickup-transfer":

            if len(self.rl_path) == self.vehicle_capacity:
                # we will see which transfer node is feasible, and we will decide the transfer node choice
                transfer_feasible_indexes = np.zeros(shape=self.transfer_num)
                x_s = self.choose_pt_transfer()
                transfer_feasible_indexes[x_s] = 1
                return np.concatenate(
                    [np.zeros(shape=self.order_datasets.total_grid), transfer_feasible_indexes])

            occ_p_grid, _ = self._get_current_occ_grid()
            feasible_acts = np.zeros(shape=self.order_datasets.total_grid + self.transfer_num)

            for p_g_i in occ_p_grid:
                grid_order = np.where(self.epoch_p_grid == p_g_i)[0]
                available_grid_order = [int(f_i) for f_i in grid_order if f_i not in self.epoch_served_order]
                carried_min_delivery_time = np.min(self.epoch_d_t[self.rl_path]) if len(self.rl_path) > 0 else 1e4

                for ago_i in available_grid_order:
                    grid_feasible_flag = False
                    min_delivery_time = min([self.epoch_d_t[ago_i], carried_min_delivery_time])

                    for transfer_i in range(self.transfer_num):

                        earliest_arrive_transfer_time = np.max(
                            [self.rl_t + self._travel_time(self.rl_location, self.epoch_p_location[ago_i]),
                             self.epoch_p_t[ago_i]]) + self._travel_time(self.epoch_p_location[ago_i],
                                                                         self.epoch_t_location[transfer_i])

                        if earliest_arrive_transfer_time < min_delivery_time - self.transfer_buffer:
                            grid_feasible_flag = True
                            break

                    if grid_feasible_flag:
                        feasible_acts[p_g_i] = 1
                        break

            if np.sum(feasible_acts) == 0:

                if len(self.rl_path) > 0:
                    x_s = self.choose_pt_transfer()
                    feasible_acts[self.order_datasets.total_grid + x_s] = 1

        elif option_name == "transfer-delivery":

            if len(self.rl_path) == 0:
                # meaning this is the first node of TD policy,
                # and we should begin with one of transfer nodes
                return np.concatenate(
                    [np.zeros(shape=self.order_datasets.total_grid), np.ones(shape=self.transfer_num)])

            else:
                if len(self.rl_path) > self.vehicle_capacity:  # vehicle is full
                    return np.zeros(shape=self.order_datasets.total_grid + self.transfer_num)

                cdt = self.cal_depart_t(self.rl_location, self.rl_path, self.rl_t)

                _, occ_d_grid = self._get_current_occ_grid()
                feasible_acts = np.zeros(shape=self.order_datasets.total_grid + self.transfer_num)
                # of course, all transfer nodes at this stage should not be visited anymore

                for d_g_i in occ_d_grid:
                    grid_order = np.where(self.epoch_d_grid == d_g_i)[0]
                    available_grid_order = [int(f_i) for f_i in grid_order if f_i not in self.epoch_served_order]

                    for ago_i in available_grid_order:

                        all_carried_orders = list(self.rl_path[1:]) + [ago_i]

                        order_pickup_time = self.epoch_p_t[all_carried_orders]

                        order_shortest_travel_time = [
                            self._travel_time(self.epoch_p_location[f_i], self.epoch_t_location[
                                self.rl_path[0] - self.order_num]) for f_i in all_carried_orders]

                        order_earliest_departure_time = np.array(order_pickup_time) + np.array(
                            order_shortest_travel_time)

                        if len(self.rl_path) == 1:  # this is the first node, we can wait,
                            temp_cdt = np.max(order_earliest_departure_time) + 1
                        else:
                            temp_cdt = cdt

                        if temp_cdt > np.max(order_earliest_departure_time):
                            # which means courier wait all orders already
                            finish_delivery_time = self.rl_t + self._travel_time(self.rl_location,
                                                                                 self.epoch_d_location[ago_i])

                            if finish_delivery_time < self.epoch_d_t[ago_i]:
                                feasible_acts[d_g_i] = 1
                                break

        elif option_name == "pickup-delivery":

            occ_p_grid, _ = self._get_current_occ_grid()
            feasible_acts = np.zeros(shape=self.order_datasets.total_grid + self.transfer_num)
            open_order_set = [num for num, count in Counter(self.rl_path).items() if count == 1]

            if len(open_order_set) < self.vehicle_capacity:
                for p_g_i in occ_p_grid:
                    grid_order = np.where(self.epoch_p_grid == p_g_i)[0]
                    available_grid_order = [int(f_i) for f_i in grid_order if f_i not in self.epoch_served_order]

                    for ago_i in available_grid_order:

                        temp_order_set = open_order_set[:]
                        arr_time = np.max(
                            [self.rl_t + self._travel_time(self.rl_location, self.epoch_p_location[ago_i]),
                             self.epoch_p_t[ago_i]])
                        temp_order_set.append(ago_i)

                        if self.check_open_order_feasible(arr_time, ago_i, temp_order_set):
                            feasible_acts[p_g_i] = 1
                            break

            # drop-off always be feasible but must be done in some kind of sequence!
            for open_order in open_order_set:
                # we will check if we deliver open_order_i first, the left open orders can or can not be feasible
                delivery_time = self.rl_t + self._travel_time(self.rl_location, self.epoch_d_location[open_order])
                # if delivery_time > self.epoch_d_t[open_order]:
                #     raise SystemError('this should not happen')
                temp_order_set = [x for x in open_order_set if x != open_order]
                if self.check_open_order_feasible(delivery_time, open_order, temp_order_set, drop_node=True):
                    feasible_acts[self.epoch_d_grid[open_order]] = 1
        else:
            raise SystemError('wrong option')

        return np.array(feasible_acts)

    def choose_pt_transfer(self):
        min_delivery_time = np.min(self.epoch_d_t[self.rl_path])
        temp_transfer = []
        temp_to_transfer_dis = []
        for transfer_i in range(self.transfer_num):

            travel_time = self._travel_time(self.rl_location,
                                            self.epoch_t_location[transfer_i])
            arrive_transfer_time = travel_time + self.rl_t
            if arrive_transfer_time < min_delivery_time - self.transfer_buffer:
                temp_transfer.append(transfer_i)
                temp_to_transfer_dis.append(travel_time)

        if len(self.rl_path) == 1:
            # todo change PT to PD
            x_s = temp_transfer[np.argmin(temp_to_transfer_dis)]
        elif len(self.rl_path) == 2:
            center_ds = np.mean(self.epoch_d_location[self.rl_path], axis=-1)
            ds_to_transfer = [self._travel_time(self.epoch_t_location[t_i], center_ds) for t_i in temp_transfer]
            total_dis = [a_s + b_s for a_s, b_s in zip(temp_to_transfer_dis, ds_to_transfer)]
            x_s = temp_transfer[np.argmin(total_dis)]
        else:  # we do shape
            t_temp_transfer = []
            t_temp_transfer_dis = []
            for t_idx, t_i in enumerate(temp_transfer):
                if is_point_in_polygon(self.epoch_t_location[t_i], self.epoch_d_location[self.rl_path]):
                    t_temp_transfer.append(t_i)
                    t_temp_transfer_dis.append(temp_to_transfer_dis[t_idx])

            if len(t_temp_transfer) == 0:
                # means there are no transfer lie in the shape
                x_s = temp_transfer[np.argmin(temp_to_transfer_dis)]
            else:
                x_s = t_temp_transfer[np.argmin(t_temp_transfer_dis)]

        return x_s

    def check_open_order_feasible(self, c_t, c_n, open_set, drop_node=False):

        if not drop_node:
            temp_location = self.epoch_p_location[c_n]
        else:
            temp_location = self.epoch_d_location[c_n]

        sorted_nodes = np.array(open_set)[np.argsort(self.epoch_d_t[open_set])]

        for node in sorted_nodes:
            c_t += self._travel_time(temp_location, self.epoch_d_location[node])
            if c_t > self.epoch_d_t[node]:
                return False
            temp_location = self.epoch_d_location[node]
        return True

    def order_feasible_check(self, option, available_gird_order):
        updated_ag_o = []
        if option == "pickup-transfer":
            carried_min_delivery_time = np.min(self.epoch_d_t[self.rl_path]) if len(self.rl_path) > 0 else 1e4

            for ag_o in available_gird_order:
                min_delivery_time = min([self.epoch_d_t[ag_o], carried_min_delivery_time])
                rl_t = np.max([self.rl_t + self._travel_time(self.rl_location, self.epoch_p_location[ag_o]),
                               self.epoch_p_t[ag_o]]) + min(
                    [self._travel_time(self.epoch_p_location[ag_o], self.epoch_t_location[t_i]) for t_i in
                     range(self.transfer_num)])

                if rl_t < min_delivery_time - self.transfer_buffer:
                    updated_ag_o.append(ag_o)

        elif option == "transfer-delivery":

            cdt = self.cal_depart_t(self.rl_location, self.rl_path, self.rl_t)

            for ago_i in available_gird_order:
                all_carried_orders = list(self.rl_path[1:]) + [ago_i]
                order_pickup_time = self.epoch_p_t[all_carried_orders]
                order_shortest_travel_time = [
                    self._travel_time(self.epoch_p_location[f_i], self.epoch_t_location[
                        self.rl_path[0] - self.order_num]) for f_i in all_carried_orders]
                order_earliest_departure_time = np.array(order_pickup_time) + np.array(
                    order_shortest_travel_time)

                if len(self.rl_path) == 1:  # this is the first node, we can wait,
                    temp_cdt = np.max(order_earliest_departure_time) + 1
                else:
                    temp_cdt = cdt

                if temp_cdt > np.max(order_earliest_departure_time):
                    # which means courier wait all orders already

                    finish_delivery_time = self.rl_t + self._travel_time(self.rl_location, self.epoch_d_location[ago_i])
                    if finish_delivery_time < self.epoch_d_t[ago_i]:
                        updated_ag_o.append(ago_i)

        elif option == "pickup-delivery":

            open_order_set = [num for num, count in Counter(self.rl_path).items() if count == 1]
            for ag_o in available_gird_order:
                temp_order_set = open_order_set[:]
                arr_time = np.max([self.rl_t + self._travel_time(self.rl_location, self.epoch_p_location[ag_o]),
                                   self.epoch_p_t[ag_o]])
                temp_order_set.append(ag_o)
                if self.check_open_order_feasible(arr_time, ag_o, temp_order_set):
                    updated_ag_o.append(ag_o)

        else:
            raise SystemError("wrong option")
        return updated_ag_o

    def from_grid_to_order(self, selected_grid):
        if selected_grid >= self.order_datasets.total_grid:
            return self.order_num + selected_grid - self.order_datasets.total_grid
        else:
            return self.grid_order_pair[selected_grid]

    def _cal_latest_start_time(self, t_transfer_t=None):

        earliest_pickup_time = [self.epoch_p_t[i] + self._travel_time(self.epoch_p_location[i], self.epoch_t_location[
            self.rl_path[0] - self.order_num]) + self.transfer_buffer for i in self.rl_path[1:]]

        ## below is for testing
        c_t = np.max([t_transfer_t, np.max(earliest_pickup_time)])

        c_n = self.rl_path[0]
        for visit_node in self.rl_path[1:]:
            if c_n == self.rl_path[0]:
                c_t += self._travel_time(self.epoch_t_location[c_n - self.order_num], self.epoch_d_location[visit_node])
            else:
                c_t += self._travel_time(self.epoch_d_location[c_n], self.epoch_d_location[visit_node])

            # todo: do rollback check in TD path
            # if c_t >= self.epoch_d_t[visit_node]:
            #     print(t_transfer_t)
            #     print(earliest_pickup_time)
            #     print(self.rl_path)
            #     print("current_node: ", visit_node)
            #     print("current_time: ", c_t)
            #     print("time_limit: ", self.epoch_d_t[visit_node])
            #     raise SystemError("check TD path")

            c_n = visit_node
        return np.max(earliest_pickup_time)

    def step(self, agent_id, option: LowerAgent, first_assign=True, wandb_logger=None):
        """ for lower policy execution, upper policy execution in outer loop"""

        self._set_new_agent(agent_id, first_assign=first_assign)

        td_transfer_buffer = None
        td_transfer_t = None
        temp_option_reward = 0.0
        option_reward_start = len(option.buffer.rewards)
        option_step_actions = []
        option_step_dts = []

        while True:

            feasible_acts = self.get_feasible_acts(option.name)
            lower_obs = self._get_lower_obs(feasible_acts, option.name)

            if np.sum(feasible_acts) == 0:
                if option.name == "pickup-delivery":
                    open_order = [num for num, count in Counter(self.rl_path).items() if count == 1]
                    # if len(open_order) > 0:
                    #     raise SystemError("check PD policy")

                # courier has no more orders to serve
                if td_transfer_t is not None:
                    if len(self.rl_path) > 1:
                        # we calculate the latest start time from transfer and
                        # check the delivery time windows constraints here
                        latest_start_time = self._cal_latest_start_time(td_transfer_t)
                        for oi in self.rl_path[1:]:
                            self.half_td_transfer[oi] = td_transfer_buffer
                            self.half_td_t[oi] = latest_start_time
                    else:
                        # this is TD extra terminal state, we need remove the latest one
                        # del env.td_action_epoch_logger[-1]
                        del option.buffer.actions[-1]
                        del option.buffer.states[-1]
                        del option.buffer.rewards[-1]
                        del option.buffer.step_dts[-1]
                        del option.buffer.logprobs[-1]
                        del option.buffer.state_values[-1]
                        del option.buffer.is_terminals[-1]
                        del option.buffer.mask[-1]
                        if len(option_step_actions) > 0:
                            option_step_actions.pop()
                        if len(option_step_dts) > 0:
                            option_step_dts.pop()

                if len(option.buffer.is_terminals) > 0:
                    option.buffer.is_terminals[-1] = 1
                break

            sub_grid = option.select_action(lower_obs, feasible_acts)

            sub_action = self.from_grid_to_order(sub_grid)

            self.rl_path.append(sub_action)

            if option.name == "pickup-delivery":
                self.epoch_full_order.append(sub_action)
            else:
                if sub_action < self.order_num:  # meaning this is not a transfer
                    self.epoch_half_order.append(sub_action)
            self.epoch_served_order.append(sub_action)

            temp_rl_t = deepcopy(self.rl_t)

            t_flag = self.env_update(sub_action, option.name)
            step_dt = max(self.rl_t - temp_rl_t, 1e-6)
            option.buffer.rewards.append(0.0)  # filled after option termination using full trajectory
            option.buffer.step_dts.append(step_dt)
            option.buffer.is_terminals.append(0)
            option_step_actions.append(sub_action)
            option_step_dts.append(step_dt)

            if t_flag is True:
                break
            else:
                if t_flag is not False:
                    td_transfer_t, td_transfer_buffer = t_flag

        option_step_rewards = self._cal_option_step_rewards(option.name, option_step_actions, option_step_dts)
        temp_option_reward = float(np.sum(option_step_rewards)) if len(option_step_rewards) > 0 else 0.0
        self.rl_reward = option_step_rewards[-1] if len(option_step_rewards) > 0 else 0.0

        for r_i, reward_i in enumerate(option_step_rewards):
            option.buffer.rewards[option_reward_start + r_i] = reward_i

        if wandb_logger is not None:
            for reward_i in option_step_rewards:
                wandb_logger.log({rf'{option.name}_reward': reward_i})

        self.epoch_rl_options[-1].append(option.name)
        self.epoch_rl_orders[-1].append(self.rl_path)

        self.epoch_rl_max_delay[-1].append(0)

        self.epoch_rl_option_reward[-1].append(temp_option_reward)

        if option.name == "transfer-delivery":
            total_used = True if len(self.rl_path) == 1 else False
        else:
            total_used = True if len(self.rl_path) == 0 else False

        if first_assign and total_used:
            print(option.name)
            raise SystemError

        return total_used

    def _get_tau_m(self):
        if self.tau_m > 0:
            return self.tau_m
        latest_deadline = float(np.max(self.epoch_d_t)) if len(self.epoch_d_t) > 0 else 1.0
        earliest_start = float(np.min(self.epoch_rl_t)) if len(self.epoch_rl_t) > 0 else 0.0
        return max(1.0, latest_deadline - earliest_start)

    def _estimate_eta(self, order_ids):
        if len(order_ids) == 0:
            return 0
        return int(math.ceil(len(set(order_ids)) / max(1, self.vehicle_capacity)))

    def _estimate_pd_time(self, order_ids):
        if len(order_ids) == 0:
            return 0.0
        total_time = 0.0
        for o_id in set(order_ids):
            total_time += self._travel_time(self.epoch_p_location[o_id], self.epoch_d_location[o_id])
        return total_time

    def _tau_i_min(self, order_id):
        best_pickup_leg = min(
            [self._travel_time(self.epoch_p_location[order_id], self.epoch_t_location[t_i])
             for t_i in range(self.transfer_num)]
        )
        best_delivery_leg = min(
            [self._travel_time(self.epoch_t_location[t_i], self.epoch_d_location[order_id])
             for t_i in range(self.transfer_num)]
        )
        return min(best_pickup_leg, best_delivery_leg)

    def _cal_option_step_rewards(self, option_name, option_actions, step_dts):
        if len(option_actions) == 0 or len(step_dts) == 0:
            return []

        traj_len = min(len(option_actions), len(step_dts))
        option_actions = option_actions[:traj_len]
        step_dts = step_dts[:traj_len]

        mu = self.mu_param
        tau_m = self._get_tau_m()
        order_ids = [o_id for o_id in option_actions if o_id < self.order_num]

        if option_name in ['pickup-transfer', 'transfer-delivery']:
            c_s_pd = self._estimate_pd_time(order_ids) * mu / tau_m
            eta = self._estimate_eta(order_ids)
            base_reward = (c_s_pd - mu * eta) / traj_len
            return [base_reward - step_dt * mu / tau_m for step_dt in step_dts]

        if option_name == 'pickup-delivery':
            rewards = []
            action_counter = Counter()
            for sub_action, step_dt in zip(option_actions, step_dts):
                if sub_action >= self.order_num:
                    rewards.append(-step_dt * mu / tau_m - mu / traj_len)
                    continue

                action_counter[sub_action] += 1
                if action_counter[sub_action] == 1:  # pickup
                    tau_i_min = self._tau_i_min(sub_action)
                    rewards.append((tau_i_min - step_dt) * mu / tau_m - mu / traj_len)
                else:  # delivery
                    rewards.append(-step_dt * mu / tau_m - mu / traj_len)
            return rewards

        raise SystemError("invalid option for reward shaping")

    def env_update(self, sub_action, option_name):
        # update rl info and update env info

        transfer_flag = False

        if option_name == "pickup-delivery":
            # this is pickup
            if self.epoch_full_order.count(sub_action) == 1:
                order_loc = self.epoch_p_location[sub_action]
                order_grid = self.epoch_p_grid[sub_action]
            else:
                order_loc = self.epoch_d_location[sub_action]
                order_grid = self.epoch_d_grid[sub_action]

        elif option_name == "transfer-delivery":
            # this is drop-off
            self.td_action_epoch_logger.append(sub_action)
            if sub_action >= self.order_num:
                transfer_flag = True
                order_loc = self.epoch_t_location[sub_action - self.order_num]
                order_grid = self.epoch_t_grid[sub_action - self.order_num]
            else:
                order_loc = self.epoch_d_location[sub_action]
                order_grid = self.epoch_d_grid[sub_action]

        elif option_name == "pickup-transfer":
            self.pt_action_epoch_logger.append(sub_action)

            if sub_action >= self.order_num:
                transfer_flag = True
                order_loc = self.epoch_t_location[sub_action - self.order_num]
                order_grid = self.epoch_t_grid[sub_action - self.order_num]
            else:
                order_loc = self.epoch_p_location[sub_action]
                order_grid = self.epoch_p_grid[sub_action]
        else:
            raise SystemError('invalid option name')

        travel_time = self._travel_time(order_loc, self.rl_location)

        self.rl_travel_cost += travel_time

        # update rl info
        if sub_action < self.order_num:
            if option_name in ["pickup-transfer", "pickup-delivery"]:
                next_start_time = np.max([self.rl_t + travel_time, self.epoch_p_t[sub_action]])
            else:  # option_name == "transfer_delivery"
                earliest_pickup_time = self.epoch_p_t[sub_action] + self._travel_time(
                    self.epoch_p_location[sub_action],
                    self.epoch_t_location[self.rl_path[0] - self.order_num]) + self.transfer_buffer

                next_start_time = np.max([self.rl_t + travel_time,
                                          earliest_pickup_time + self.rl_travel_cost])

        else:
            next_start_time = self.rl_t + travel_time

        self.rl_t = next_start_time

        self.rl_location = order_loc
        self.rl_grid = np.zeros(shape=self.epoch_grid)
        self.rl_grid[order_grid] = 1

        if transfer_flag:
            if option_name == 'pickup-transfer':
                for oi in self.rl_path[:-1]:
                    self.half_pt_transfer[oi] = self.rl_path[-1]
                    self.half_pt_t[oi] = self.rl_t

                return True
            else:
                return self.rl_t, sub_action

        return False

    def create_left_pdp_config(self, exact_solution=False):

        left_order_id = [i for i in range(self.epoch_info.num_orders) if i not in self.epoch_full_order]

        # original pickup and delivery location/time for the left orders
        left_order_p_loc = self.epoch_p_location[left_order_id, :]
        left_order_d_loc = self.epoch_d_location[left_order_id, :]
        left_order_p_t = self.epoch_p_t[left_order_id]
        left_order_d_t = self.epoch_d_t[left_order_id]

        or_courier_loc = self.epoch_or_location
        or_courier_t = self.epoch_or_t

        half_reward_order = []

        for a_i, agent_options in enumerate(self.epoch_rl_options):
            if 'transfer-delivery' in agent_options[:-1]:
                for o_i, option in enumerate(agent_options[:-1]):
                    if option == 'transfer-delivery':
                        could_delay_orders = self.epoch_rl_orders[a_i][o_i]
                        could_delay_time = np.min(self.epoch_rl_max_delay[a_i])
                        for orders in could_delay_orders[1:]:  # the first element is transfer node
                            self.half_td_t[orders] = self.half_td_t[orders] + could_delay_time

        for order_id, transfer_id in self.half_td_transfer.items():
            left_order_d_loc[left_order_id.index(order_id)] = self.epoch_t_location[
                                                              transfer_id - self.epoch_info.num_orders, :]

            left_order_d_t[left_order_id.index(order_id)] = self.half_td_t[order_id]

            half_reward_order.append(left_order_id.index(order_id))
            self.order_id_convertor[left_order_id.index(order_id)] = order_id

        for order_id, transfer_id in self.half_pt_transfer.items():
            left_order_p_loc[left_order_id.index(order_id)] = self.epoch_t_location[
                                                              transfer_id - self.epoch_info.num_orders, :]
            left_order_p_t[left_order_id.index(order_id)] = self.half_pt_t[order_id]

            half_reward_order.append(left_order_id.index(order_id))
            self.order_id_convertor[left_order_id.index(order_id)] = order_id

        mat_len = len(or_courier_loc) + len(left_order_p_loc) * 2
        time_od = np.zeros(shape=(mat_len, mat_len))

        if exact_solution:
            for c_i in range(len(or_courier_loc)):  # couriers
                for j in range(len(or_courier_loc), mat_len):  # orders
                    if j < len(or_courier_loc) + len(left_order_p_loc):
                        time_od[c_i, j] = self._travel_time(or_courier_loc[c_i],
                                                            left_order_p_loc[j - len(or_courier_loc), :])
                    else:
                        time_od[c_i, j] = self._travel_time(
                            or_courier_loc[c_i], left_order_d_loc[j - len(or_courier_loc) - len(left_order_p_loc), :])

            for i in range(len(or_courier_loc), mat_len):
                for j in range(len(or_courier_loc), mat_len):
                    if i == j:
                        time_od[i, j] = 0

                    elif i < j:
                        continue

                    elif i < len(or_courier_loc) + len(left_order_p_loc):
                        if j < len(or_courier_loc) + len(left_order_p_loc):
                            time_od[i, j] = self._travel_time(left_order_p_loc[i - len(or_courier_loc), :],
                                                              left_order_p_loc[j - len(or_courier_loc), :])
                        else:
                            time_od[i, j] = self._travel_time(left_order_p_loc[i - len(or_courier_loc), :],
                                                              left_order_d_loc[
                                                              j - len(or_courier_loc) - len(left_order_p_loc), :])
                    else:
                        if j < len(or_courier_loc) + len(left_order_p_loc):
                            time_od[i, j] = self._travel_time(
                                left_order_d_loc[i - len(or_courier_loc) - len(left_order_p_loc), :],
                                left_order_p_loc[j - len(or_courier_loc), :])
                        else:
                            time_od[i, j] = self._travel_time(
                                left_order_d_loc[i - len(or_courier_loc) - len(left_order_p_loc), :],
                                left_order_d_loc[j - len(or_courier_loc) - len(left_order_p_loc), :])

                    time_od[j, i] = time_od[i, j]

        # refresh the data
        s_input_config = {}

        demand_info = {'num_courier': len(or_courier_loc), 'order_id': list(range(len(left_order_p_loc)))}

        s_input_config['order_p_loc'] = left_order_p_loc
        s_input_config['order_d_loc'] = left_order_d_loc

        # print(len(left_order_p_loc))
        # print(self.half_pt_transfer)
        # print(self.half_pt_t)
        # print(self.half_td_transfer)
        # print(self.half_td_t)
        #
        # print(half_reward_order)
        # print(self.epoch_rl_options)
        # print(self.epoch_rl_orders)
        #
        # print(left_order_p_t)
        # print(left_order_d_t)
        #
        # import matplotlib.pyplot as plt
        # plt.plot(left_order_d_t - left_order_p_t)
        # plt.scatter(half_reward_order, np.ones_like(half_reward_order) * 10)
        # plt.show()

        # plt.scatter(left_order_p_loc[:, 0], left_order_p_loc[:, 1], c='r')
        # plt.scatter(left_order_d_loc[:, 0], left_order_d_loc[:, 1], c='b')
        # plt.scatter(self.epoch_t_location[:, 0], self.epoch_t_location[:, 1], c='g')
        # plt.tight_layout()
        # plt.show()
        # raise SystemError
        # print(demand_info)
        # print(self.half_td_transfer)
        # print(self.half_pt_transfer)
        # print(self.epoch_full_order)
        # print(half_reward_order)

        s_input_config['demand_info'] = demand_info
        s_input_config['time_od'] = time_od
        s_input_config['order_revenue'] = self.order_rev
        s_input_config['vehicle_capacity'] = self.vehicle_capacity

        s_input_config['half_reward_order'] = half_reward_order
        s_input_config['courier_location'] = self.epoch_or_location

        s_input_config['courier_t'] = or_courier_t
        s_input_config['order_p_t'] = left_order_p_t
        s_input_config['order_d_t'] = left_order_d_t

        # np.save('./simulator/data_for_test_darp/large_instance.npy', s_input_config)
        # raise SystemError

        return s_input_config
