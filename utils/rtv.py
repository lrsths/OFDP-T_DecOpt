from collections import defaultdict, Counter
from copy import deepcopy
import os
import yaml
from RL_food_delivery.utils.util_funs import haversine, christofides_open_tsp
from RL_food_delivery.utils.order_pre import OrderDelivery
import numpy as np
import time

_CONF_PATH = os.path.join(os.path.dirname(__file__), '..', 'conf', 'conf.yaml')


class RTVGraph(object):
    with open(_CONF_PATH, 'r') as stream:
        conf = yaml.safe_load(stream)

    def __init__(self):
        # RTV graph is built on a certain instance
        self.instance = None
        self.used_order = []
        self.vehicle_capacity = self.conf['MAX_GROUP_SIZE']
        self.vehicle_speed = self.conf['COURIER_SPD']
        self.transfer_buffer = self.conf['TRANSFER_BUFFER']
        self.cal_limit = float(self.conf['RTV_CT'])
        # for IDE
        self.order_ids = None
        self.transfer_ids = None
        self.n = None

    def put_instance(self, instance: OrderDelivery):
        self.instance = instance
        self.order_ids = np.arange(self.instance.num_orders)
        self.transfer_ids = np.arange(self.instance.num_transfer)
        self.n = len(self.order_ids)

        self._create_distance_mat()
        self.renew_instance()

    def renew_instance(self):
        self.used_order = []

    def _retrieve_type_location(self, i):
        if i < self.instance.num_orders:
            i_l = self.instance.order_pickup_location[i]
        elif i < self.instance.num_orders * 2:
            i_l = self.instance.order_delivery_location[i - self.instance.num_orders]
        else:
            i_l = self.instance.transfer_location[i - self.instance.num_orders * 2]
        return i_l

    def _create_distance_mat(self):
        mat_len = self.instance.num_orders * 2 + self.instance.num_transfer
        self.dis_mat = np.zeros(shape=(mat_len, mat_len))
        for i in range(mat_len):
            for j in range(mat_len):
                if i < j:
                    s_i = self._retrieve_type_location(i)
                    s_j = self._retrieve_type_location(j)
                    # symmetrical distance
                    self.dis_mat[i, j] = haversine(s_i[1], s_i[0], s_j[1], s_j[0]) / self.vehicle_speed
                    self.dis_mat[j, i] = self.dis_mat[i, j]

    def _create_graph(self, c_l, c_t, c_o, option):
        """
        :param c_l: courier current location
        :param c_t: courier current time
        :param c_o: courier current order
        :param option: one of lower level options [pt,td,pd]
        :return: set of feasible RTV cliques
        we use order_num + transfer_id to index a transfer node
        """
        start_t = time.time()
        res_group = defaultdict(list)

        if option == "pickup-transfer":
            # we should ensure that c_o and rtv can be sent to transfer, without violating the time constraints
            if len(c_o) < self.vehicle_capacity:
                # size_1
                for o_i in self.order_ids:
                    if o_i not in list(self.used_order) + list(c_o):
                        for t_i in self.transfer_ids:
                            if self.check_pt_feasible(c_l, c_t, c_o, [o_i, t_i + self.n]):
                                res_group[1].append([o_i, t_i + self.n])

                # now we do append based on size[1,2,3,...]
                for group_size in range(2, self.vehicle_capacity - len(c_o) + 1):
                    for need_extended in res_group[group_size - 1]:
                        for k in self.order_ids:
                            if k not in list(self.used_order) + list(c_o) + list(need_extended):
                                extend_path = np.insert(need_extended, group_size - 1, k)
                                if self.check_pt_feasible(c_l, c_t, c_o, extend_path):
                                    res_group[group_size].append(extend_path)
                                if time.time() - start_t > self.cal_limit:
                                    return res_group
            else:
                return None

        elif option == "transfer-delivery":

            if len(c_o) < self.vehicle_capacity + 1:  # in transfer-delivery we have the first node is transfer node
                courier_departure_time = self.cal_depart_t(c_l, c_o, c_t)
                # size_1
                if len(c_o) == 0:
                    return None

                for o_i in self.order_ids:
                    if o_i not in list(self.used_order) + list(c_o):

                        if self.check_td_feasible(c_l, c_t, c_o, [o_i], courier_departure_time):
                            res_group[1].append([o_i])

                # from size 2 to ...
                for group_size in range(2, self.vehicle_capacity - len(c_o) + 2):
                    for need_extended in res_group[group_size - 1]:
                        for k in self.order_ids:
                            if k not in list(self.used_order) + list(c_o) + list(need_extended):
                                extend_path = list(need_extended) + [k]
                                if self.check_td_feasible(c_l, c_t, c_o, extend_path, courier_departure_time):
                                    res_group[group_size].append(extend_path)
                                if time.time() - start_t > self.cal_limit:
                                    return res_group
            else:
                return None

        elif option == "pickup-delivery":
            open_order = [num for num, count in Counter(c_o).items() if count == 1]
            closed_order = [num for num, count in Counter(c_o).items() if count == 2]

            new_courier_l = defaultdict(list)
            new_courier_t = defaultdict(list)
            new_courier_o = defaultdict(list)
            new_courier_f = defaultdict(list)
            new_courier_p = defaultdict(list)

            if len(open_order) < self.vehicle_capacity:
                # size_1
                finish_order = []
                for o_i in self.order_ids:
                    if o_i not in list(self.used_order) + list(closed_order) or o_i in open_order:

                        f_f, n_l, n_t, n_op_o, n_fin_o, n_p = self.check_pd_feasible(c_l, c_t, open_order, o_i,
                                                                                     finish_order, c_o)
                        if f_f:
                            res_group[1].append([o_i])
                            new_courier_l[1].append(n_l)
                            new_courier_t[1].append(n_t)
                            new_courier_o[1].append(n_op_o)
                            new_courier_f[1].append(n_fin_o)
                            new_courier_p[1].append(n_p)
                start_step = 2

                while True:
                    if len(new_courier_l[start_step - 1]) == 0:
                        break

                    for log_idx in range(len(new_courier_l[start_step - 1])):

                        ncl = new_courier_l[start_step - 1][log_idx]
                        nct = new_courier_t[start_step - 1][log_idx]
                        nco = new_courier_o[start_step - 1][log_idx]
                        ncf = new_courier_f[start_step - 1][log_idx]
                        ncp = new_courier_p[start_step - 1][log_idx]

                        for o_i in self.order_ids:
                            if o_i not in list(self.used_order) + list(ncf):
                                f_f, n_l, n_t, n_op_o, n_fin_o, n_p = self.check_pd_feasible(ncl, nct, nco, o_i,
                                                                                             ncf, ncp)
                                if f_f:
                                    res_group[start_step].append(n_p[len(c_o):])
                                    new_courier_l[start_step].append(n_l)
                                    new_courier_t[start_step].append(n_t)
                                    new_courier_o[start_step].append(n_op_o)
                                    new_courier_f[start_step].append(n_fin_o)
                                    new_courier_p[start_step].append(n_p)
                                if time.time() - start_t > self.cal_limit:
                                    return res_group
                    start_step += 1
            else:
                return None

        else:
            raise SystemError("wrong option")

        return res_group

    def cal_depart_t(self, c_l, c_o, c_t):
        temp_t = deepcopy(c_t)

        for idx, car_id in enumerate(c_o[::-1]):

            n_l = self._retrieve_type_location(car_id + self.n)
            if idx == 0:
                temp_t -= haversine(c_l[1], c_l[0], n_l[1], n_l[0]) / self.vehicle_speed
            else:
                p_l = self._retrieve_type_location(c_o[::-1][idx - 1] + self.n)
                temp_t -= haversine(p_l[1], p_l[0], n_l[1], n_l[0]) / self.vehicle_speed

        return temp_t

    def check_pd_feasible(self, c_l, c_t, open_order, next_node, finished_order, c_p):
        temp_t = deepcopy(c_t)

        if next_node in open_order:  # this is a delivery node
            next_node_l = self._retrieve_type_location(next_node + self.n)
            temp_t += haversine(c_l[1], c_l[0], next_node_l[1], next_node_l[0]) / self.vehicle_speed
            if temp_t > self.instance.order_delivery_time[next_node]:
                return False, None, None, None, None, None
            new_open_order = [i for i in open_order if i != next_node]
            new_finished_order = finished_order + [next_node]
        else:

            next_node_l = self._retrieve_type_location(next_node)
            temp_t = np.max([temp_t + haversine(c_l[1], c_l[0], next_node_l[1], next_node_l[0]) / self.vehicle_speed,
                             self.instance.order_pickup_time[next_node]])
            new_open_order = list(open_order) + [next_node]
            new_finished_order = finished_order
            if len(new_open_order) > self.vehicle_capacity:
                return False, None, None, None, None, None

        temp_l = next_node_l
        next_courier_t = deepcopy(temp_t)
        # in the best situation, can we serve all the open order delivery?

        sorted_nodes = np.array(new_open_order)[np.argsort(self.instance.order_delivery_time[new_open_order])]

        for n_idx, node in enumerate(sorted_nodes):
            if n_idx == 0:
                next_drop_l = self._retrieve_type_location(node + self.n)
                temp_t += haversine(next_node_l[1], next_node_l[0], next_drop_l[1], next_node_l[0]) / self.vehicle_speed
            else:
                temp_t += self.dis_mat[sorted_nodes[n_idx - 1] + self.n, node + self.n]
            if temp_t > self.instance.order_delivery_time[node]:
                return False, None, None, None, None, None
        return True, temp_l, next_courier_t, new_open_order, new_finished_order, list(c_p) + [next_node]

    def check_pt_feasible(self, c_l, c_t, c_o, pt_path):

        temp_t = deepcopy(c_t)
        # we calculate the time at courier arriving transfer,
        # and to check whether that time satisfy transfer requirements

        for p_idx, p_n in enumerate(pt_path):
            if p_idx == 0:
                p_n_l = self._retrieve_type_location(p_n)
                temp_t = np.max([self.instance.order_pickup_time[p_n],
                                 temp_t + haversine(c_l[1], c_l[0], p_n_l[1], p_n_l[0]) / self.vehicle_speed])

            elif p_idx == len(pt_path) - 1:  # this is the transfer node
                temp_t += self.dis_mat[pt_path[-2], pt_path[-1] + self.n]

            else:
                temp_t += self.dis_mat[pt_path[p_idx - 1], pt_path[p_idx]]

        carried_orders = list(c_o) + list(pt_path[:-1])
        c_o_d_t_limit = self.instance.order_delivery_time[carried_orders]
        c_o_d_t = [self.dis_mat[pt_path[-1] + self.n, i + self.n] for i in carried_orders]
        latest_arr_tran = np.min(np.array(c_o_d_t_limit) - np.array(c_o_d_t))
        if latest_arr_tran - self.transfer_buffer > temp_t:
            return True
        else:
            return False

    def check_td_feasible(self, c_l, c_t, c_o, td_path, cdt):
        temp_t = deepcopy(c_t)

        all_carried_orders = list(c_o[1:]) + td_path
        order_pickup_time = self.instance.order_pickup_time[all_carried_orders]
        order_shortest_travel_time = [self.dis_mat[i, c_o[0] + self.n] for i in all_carried_orders]
        order_earliest_departure_time = np.array(order_pickup_time) + np.array(
            order_shortest_travel_time) + self.transfer_buffer

        if cdt < np.max(order_earliest_departure_time):
            # which means courier fail to wait all orders already
            return False

        for f_n_idx, f_n in enumerate(td_path):
            if f_n_idx == 0:
                f_l = self._retrieve_type_location(f_n + self.n)
                temp_t += haversine(c_l[1], c_l[0], f_l[1], f_l[0]) / self.vehicle_speed
            else:
                temp_t += self.dis_mat[td_path[f_n_idx - 1] + self.n, f_n + self.n]

            if temp_t > self.instance.order_delivery_time[f_n]:
                return False

        return True



class RTVSolverGraph(RTVGraph):
    def __init__(self):
        super(RTVSolverGraph, self).__init__()
        self.input_config = None

    def receive_input_config(self,input_config):
        self.input_config = input_config
        self.frm_input_to_instance()
        self._create_distance_mat()

    def generate_rtv_graph(self, limit_t, c_o_list=None, c_t_list=None, c_l_list=None):
        self.cal_limit = limit_t
        courier_paths = defaultdict(list)
        for courier_idx in range(self.instance.num_couriers_or):

            if c_o_list is None:
                c_l = self.instance.or_courier_location[courier_idx]
                c_t = self.instance.or_courier_available_time[courier_idx]
                c_o = []
            else:
                c_l = c_l_list[courier_idx]
                c_t = c_t_list[courier_idx]
                c_o = c_o_list[courier_idx]

            courier_paths[courier_idx].append(self._create_graph(c_l, c_t, c_o, option='pickup-delivery'))
        return courier_paths

    def frm_input_to_instance(self):
        self.order_ids = self.input_config['demand_info']['order_id']
        self.n = len(self.order_ids)
        num_couriers_rl = 0
        num_couriers_or = int(self.input_config['demand_info']['num_courier'])
        num_transfer = 0

        rl_courier_location = np.zeros(num_couriers_rl)
        or_courier_location = self.input_config['courier_location']
        # we don't need grid information
        rl_courier_grid = np.zeros(num_couriers_rl)
        or_courier_grid = np.zeros(num_couriers_or)

        order_pickup_location = self.input_config['order_p_loc']
        order_delivery_location = self.input_config['order_d_loc']
        order_pickup_grid = np.zeros(1)
        order_delivery_grid = np.zeros(1)

        transfer_location = np.zeros(num_transfer)
        transfer_grid = np.zeros(num_transfer)

        order_pickup_time = self.input_config['order_p_t']
        order_delivery_time = self.input_config['order_d_t']

        rl_courier_available_time = np.zeros(num_couriers_rl)
        or_courier_available_time = self.input_config['courier_t']

        total_grid = 0

        self.instance = OrderDelivery(num_orders=self.n,
                                      num_couriers_rl=num_couriers_rl,
                                      num_couriers_or=num_couriers_or,
                                      num_transfer=num_transfer,
                                      rl_courier_location=rl_courier_location,
                                      or_courier_location=or_courier_location,
                                      rl_courier_grid=rl_courier_grid,
                                      or_courier_grid=or_courier_grid,
                                      order_pickup_location=order_pickup_location,
                                      order_delivery_location=order_delivery_location,
                                      order_pickup_grid=order_pickup_grid,
                                      order_delivery_grid=order_delivery_grid,
                                      transfer_location=transfer_location,
                                      transfer_grid=transfer_grid,
                                      order_pickup_time=order_pickup_time,
                                      order_delivery_time=order_delivery_time,
                                      rl_courier_available_time=rl_courier_available_time,
                                      or_courier_available_time=or_courier_available_time,
                                      total_grid=total_grid)


