from collections import Counter, defaultdict
import os

import gurobipy as gp
import numpy as np
import yaml
from gurobipy import GRB

from RL_food_delivery.utils.rtv import RTVSolverGraph

_CONF_PATH = os.path.join(os.path.dirname(__file__), '..', 'conf', 'conf.yaml')


class RTVSolver(object):
    with open(_CONF_PATH, 'r') as stream:
        conf = yaml.safe_load(stream)

    def __init__(self, rtv_graph: RTVSolverGraph):
        self.rtv_graph = rtv_graph
        self.expend_limit = self.conf['RTV_SOLVER_CT']
        self.mu = float(self.conf.get('MU', 1.0))
        self.order_revenue = float(self.conf.get('ORDER_REV', 10.0))

        self.courier_num = None
        self.half_order = None

        self.courier_res = defaultdict(list)
        self.courier_time = defaultdict(float)
        self.courier_loc = defaultdict(list)

        self.finish_order = []

    @staticmethod
    def _extract_closed_orders(path_nodes):
        """A valid PD route must close every visited order exactly once (pickup + delivery)."""
        node_counter = Counter(path_nodes)
        if len(node_counter) == 0:
            return None
        if any(cnt != 2 for cnt in node_counter.values()):
            return None
        return frozenset(node_counter.keys())

    def _build_route_pool(self, courier_paths):
        route_pool = []
        seen_paths = set()

        for c_idx in range(self.courier_num):
            c_paths = courier_paths[c_idx]
            if len(c_paths) == 0 or c_paths[0] is None:
                continue

            for _, paths in c_paths[0].items():
                for raw_path in paths:
                    path_nodes = tuple(int(x) for x in list(raw_path))
                    if len(path_nodes) == 0:
                        continue
                    # De-duplicate candidate routes for the same courier.
                    signature = (c_idx, path_nodes)
                    if signature in seen_paths:
                        continue
                    seen_paths.add(signature)

                    covered_orders = self._extract_closed_orders(path_nodes)
                    if not covered_orders:
                        continue

                    route_value = self.order_revenue * len(covered_orders) - self.mu
                    # With dummy unserved variables in the master, non-positive routes are never useful.
                    if route_value <= 0:
                        continue

                    route_pool.append({
                        'courier': c_idx,
                        'orders': covered_orders,
                        'path': list(path_nodes),
                        'value': route_value
                    })

        return route_pool

    def _create_rsp_model(self, route_pool):
        model = gp.Model()
        y_vars = {}
        order_cover = defaultdict(list)
        courier_cover = defaultdict(list)

        for r_idx, route in enumerate(route_pool):
            y_vars[r_idx] = model.addVar(vtype=GRB.BINARY, obj=route['value'], name=f"y_{r_idx}")
            courier_cover[route['courier']].append(r_idx)
            for o_idx in route['orders']:
                order_cover[o_idx].append(r_idx)

        # Route-set partitioning with dummy "unserved" assignment keeps the model always feasible.
        for o_idx in range(self.rtv_graph.n):
            dummy_unserved = model.addVar(vtype=GRB.BINARY, obj=0.0, name=f"u_{o_idx}")
            model.addConstr(
                gp.quicksum(y_vars[r_idx] for r_idx in order_cover[o_idx]) + dummy_unserved == 1,
                name=f"order_{o_idx}"
            )

        for c_idx in range(self.courier_num):
            model.addConstr(
                gp.quicksum(y_vars[r_idx] for r_idx in courier_cover[c_idx]) <= 1,
                name=f"courier_{c_idx}"
            )

        model.modelSense = GRB.MAXIMIZE
        model.setParam('outputflag', False)
        model.setParam('Presolve', 1)
        model.setParam('Method', 1)
        model.update()
        return model, y_vars

    def receive_input_config(self, input_config):
        self.rtv_graph.receive_input_config(input_config)
        self.courier_num = self.rtv_graph.instance.num_couriers_or
        self.half_order = input_config['half_reward_order']
        self.order_revenue = float(input_config.get('order_revenue', self.order_revenue))
        self.courier_res = defaultdict(list)
        self.finish_order = []
        self.courier_time = defaultdict(float)
        self.courier_loc = defaultdict(list)

        # import matplotlib.pyplot as plt
        #
        # plt.scatter(self.rtv_graph.instance.order_pickup_location[:, 0],
        #             self.rtv_graph.instance.order_pickup_location[:, 1], c='lightgrey', alpha=0.5)
        # plt.scatter(self.rtv_graph.instance.order_delivery_location[:, 0],
        #             self.rtv_graph.instance.order_delivery_location[:, 1], c='lightgrey', alpha=0.5)
        #
        # for ho in self.half_order:
        #     o_loc = self.rtv_graph.instance.order_pickup_location[ho]
        #     d_loc = self.rtv_graph.instance.order_delivery_location[ho]
        #     plt.plot([o_loc[0], d_loc[0]], [o_loc[1], d_loc[1]], c='r',
        #              label=self.rtv_graph.instance.order_delivery_time[ho] - self.rtv_graph.instance.order_pickup_time[
        #                  ho])
        #
        # # plt.legend()
        # plt.show()
        # raise SystemError

    def solve(self):
        courier_paths = self.rtv_graph.generate_rtv_graph(self.expend_limit)
        route_pool = self._build_route_pool(courier_paths)

        if len(route_pool) == 0:
            half_order_set = set(self.half_order)
            return 0.0, sorted(half_order_set & set()), sorted(half_order_set)

        lap_model, y_vars = self._create_rsp_model(route_pool)
        lap_model.optimize()

        if lap_model.status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
            half_order_set = set(self.half_order)
            return 0.0, sorted(half_order_set & set()), sorted(half_order_set)

        selected_orders = set()
        used_couriers = 0

        for r_idx, y_var in y_vars.items():
            if y_var.X <= 0.5:
                continue
            route_info = route_pool[r_idx]
            c_idx = route_info['courier']
            orders = sorted(route_info['orders'])
            self.courier_res[c_idx] = orders
            selected_orders |= set(orders)
            used_couriers += 1

        for c_idx in range(self.courier_num):
            _ = self.courier_res[c_idx]

        half_order_set = set(self.half_order)
        served_half_order = sorted(half_order_set & selected_orders)
        unserved_half_order = sorted(half_order_set - selected_orders)
        terminal_reward = self.order_revenue * len(selected_orders) - self.mu * used_couriers

        return terminal_reward, served_half_order, unserved_half_order


if __name__ == '__main__':
    s_input_config = np.load('./data_for_test_darp/large_instance.npy', allow_pickle=True).item()
    s_rtv_graph = RTVSolverGraph()
    test_rtv_solver = RTVSolver(s_rtv_graph)
    test_rtv_solver.receive_input_config(s_input_config)

    print(test_rtv_solver.solve())
