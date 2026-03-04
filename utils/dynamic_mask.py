from RL_food_delivery.utils.hyper_graph import HyperGraph
from copy import deepcopy
from collections import defaultdict
import numpy as np


class DynamicMask(object):
    def __init__(self, hyper_graph: HyperGraph):
        self.hyper_graph = hyper_graph
        self.rl_location = None
        self.rl_time = None
        self.rl_path = None

        self.after_valid_group = defaultdict(list)
        self.after_valid_time = defaultdict(list)

        self.finished_order = []

    def epoch_init(self, epoch_info):
        self.hyper_graph.create(epoch_info)
        self.finished_order = []

    def update(self, rl_location, rl_time, rl_path):
        self.rl_location = rl_location
        self.rl_time = rl_time
        self.rl_path = rl_path

    def epoch_update(self, epoch_full, epoch_half):
        finished_order = epoch_full + epoch_half
        self.finished_order = self.finished_order + list(set(finished_order))

    def mask_action(self, current_policy):
        assert current_policy in ['pickup-transfer', 'transfer-delivery', 'pickup-delivery']

        if len(self.rl_path) == 0:
            if current_policy == "pickup-transfer":
                mask_valid_group = deepcopy(self.hyper_graph.pt_group)
                mask_valid_group_latest_departure_time = deepcopy(self.hyper_graph.pt_group_latest_departure_time)
            elif current_policy == "transfer-delivery":
                mask_valid_group = deepcopy(self.hyper_graph.td_group)
                mask_valid_group_latest_departure_time = deepcopy(self.hyper_graph.td_group_latest_departure_time)
            elif current_policy == "pickup-delivery":
                mask_valid_group = deepcopy(self.hyper_graph.pd_group)
                mask_valid_group_latest_departure_time = deepcopy(self.hyper_graph.pd_group_latest_departure_time)
            else:
                raise SystemError('wrong policy')

            self.after_valid_group = defaultdict(list)
            self.after_valid_time = defaultdict(list)

            for group_num in mask_valid_group.keys():
                for group_order, group_time in zip(mask_valid_group[group_num],
                                                   mask_valid_group_latest_departure_time[group_num]):
                    add_flag = True
                    p_d_count_list = []
                    current_loc = self.rl_location
                    current_time = self.rl_time
                    for order in group_order:
                        if current_policy == 'transfer-delivery':
                            if order >= len(self.hyper_graph.order_ids):
                                order_loc = self.hyper_graph.transfer_location[order - len(self.hyper_graph.order_ids)]
                            else:
                                order_loc = self.hyper_graph.order_delivery_location[order]
                            travel_time = self.hyper_graph.computer_travel_time(current_loc, order_loc)
                            current_time += travel_time
                            current_loc = order_loc
                            if order < len(self.hyper_graph.order_ids):
                                if current_time > self.hyper_graph.order_delivery_time[order]:
                                    add_flag = False
                                    break
                        elif current_policy == 'pickup-delivery':

                            if order not in p_d_count_list:  # this is pickup location
                                order_loc = self.hyper_graph.order_pickup_location[order]
                                travel_time = self.hyper_graph.computer_travel_time(current_loc, order_loc)
                                current_time = np.max(
                                    [current_time + travel_time, self.hyper_graph.order_pre_time[order]])
                                p_d_count_list.append(order)

                            else:
                                order_loc = self.hyper_graph.order_delivery_location[order]
                                current_time = self.hyper_graph.computer_travel_time(current_loc,
                                                                                     order_loc) + current_time
                            current_loc = order_loc
                            if order in p_d_count_list:  # this is delivery node
                                if current_time > self.hyper_graph.order_delivery_time[order]:
                                    add_flag = False
                                    break
                        elif current_policy == 'pickup-transfer':
                            pass
                        else:
                            raise SystemError('wrong policy')
                    if add_flag:
                        self.after_valid_group[group_num].append(group_order)
                        self.after_valid_time[group_num].append(group_time)

        feasible_orders = []
        if current_policy == 'pickup-transfer':

            if len(self.rl_path) == 0:
                for size_2_o, size_2_t in zip(self.after_valid_group[2], self.after_valid_time[2]):
                    if set(size_2_o).intersection(set(self.finished_order)):
                        continue
                    order_location = self.hyper_graph.order_pickup_location[size_2_o[0]]
                    travel_time = self.hyper_graph.computer_travel_time(order_location, self.rl_location)
                    if self.rl_time + travel_time > size_2_t:
                        continue
                    else:
                        if size_2_o[0] not in feasible_orders:
                            feasible_orders.append(size_2_o[0])
            else:
                for k, v in self.after_valid_group.items():
                    if len(self.rl_path) >= len(v[0]):
                        continue
                    for v_i in v:
                        if set(v_i).intersection(set(self.finished_order)):
                            continue
                        if self.rl_path == v_i[0:len(self.rl_path)].tolist() and v_i[
                            len(self.rl_path)] not in feasible_orders:
                            feasible_orders.append(v_i[len(self.rl_path)])

        elif current_policy == 'transfer-delivery':
            if len(self.rl_path) == 0:

                for size_2_o, size_2_t in zip(self.after_valid_group[2], self.after_valid_time[2]):
                    if set(size_2_o).intersection(set(self.finished_order)):
                        continue
                    transfer_location = self.hyper_graph.transfer_location[
                        size_2_o[0] - len(self.hyper_graph.order_ids)]
                    travel_time = self.hyper_graph.computer_travel_time(transfer_location, self.rl_location)
                    if self.rl_time + travel_time > size_2_t:
                        continue
                    else:
                        if size_2_o[0] not in feasible_orders:
                            feasible_orders.append(size_2_o[0])
            else:
                for k, v in self.after_valid_group.items():
                    if len(self.rl_path) >= len(v[0]):
                        continue
                    for v_i in v:
                        if set(v_i).intersection(set(self.finished_order)):
                            continue
                        if self.rl_path == v_i[0:len(self.rl_path)].tolist() and v_i[
                            len(self.rl_path)] not in feasible_orders:
                            feasible_orders.append(v_i[len(self.rl_path)])

        else:  # this is for pickup-delivery policy

            if len(self.rl_path) == 0:
                # actually we only need check 1 size group
                # to the first order travel time
                for size_1_o, size_1_t in zip(self.after_valid_group[1], self.after_valid_time[1]):

                    if size_1_o[0] in self.finished_order:
                        continue

                    order_location = self.hyper_graph.order_pickup_location[size_1_o[0]]
                    travel_time = self.hyper_graph.computer_travel_time(order_location, self.rl_location)
                    if self.rl_time + travel_time > size_1_t:
                        continue
                    else:
                        feasible_orders.append(size_1_o[0])
            else:
                for k, v in self.after_valid_group.items():
                    if len(self.rl_path) >= len(v[0]):
                        continue

                    for v_i in v:
                        if set(v_i).intersection(set(self.finished_order)):
                            continue
                        if self.rl_path == v_i[0:len(self.rl_path)] and v_i[len(self.rl_path)] not in feasible_orders:
                            feasible_orders.append(v_i[len(self.rl_path)])

        return feasible_orders

    def _valid_pick_transfer(self, served_orders, on_boarding_orders, current_t):
        pass


if __name__ == '__main__':
    import os
    import pandas as pd
    from RL_food_delivery.utils.order_pre import DataPre
    from RL_food_delivery.utils.hyper_graph import HyperGraph
    import matplotlib.pyplot as plt

    project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    order_courier_pd = pd.read_csv(os.path.join(project_folder, 'simulator/tsl_data/all_waybill_info_meituan_0322.csv'))

    epoch_i = DataPre(order_courier_pd, num_couriers_rl=2, num_couriers_or=0, num_orders=50,
                      num_transfer=1).pre_process()
    hg = HyperGraph()
    dm = DynamicMask(hg)
    dm.epoch_init(epoch_i)
    # print(dm.hyper_graph.pd_group)
