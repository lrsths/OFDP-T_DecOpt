import gurobipy as gp
from gurobipy import GRB
from collections import defaultdict
import numpy as np


class OGapLP(object):
    def __init__(self, order_num, courier_num):
        self.order_num = order_num
        self.courier_num = courier_num
        self.lp_buffer = None
        self.renew_buffer()

    def renew_buffer(self):
        self.lp_buffer = defaultdict(list)

    def _sanitize_route(self, served_orders):
        valid = [int(o_id) for o_id in served_orders if 0 <= int(o_id) < self.order_num]
        return sorted(set(valid))

    def add_column(self, courier_idx, served_orders):
        self.lp_buffer[courier_idx].append(self._sanitize_route(served_orders))

    def check_courier_solution(self, courier_idx, served_orders):
        candidate_route = self._sanitize_route(served_orders)
        route_pool = self._sample_route_pool(courier_idx, candidate_route)
        ogap_lp, y_vars = self.construct_lp(route_pool)
        ogap_lp.optimize()

        selected_route = []
        if ogap_lp.status == GRB.OPTIMAL:
            for r_i, route in enumerate(route_pool[courier_idx]):
                if y_vars[courier_idx, r_i].X > 0.5:
                    selected_route = route
                    break

        lambda_value = self._jaccard(candidate_route, selected_route)
        return {
            'lambda': lambda_value,
            'ilp_route': selected_route,
        }

    def _sample_route_pool(self, courier_idx, candidate_route, sample_size=3):
        route_pool = {}
        for c_i in range(self.courier_num):
            selected = []
            if c_i == courier_idx:
                selected.append(candidate_route)

            history = self.lp_buffer[c_i]
            if len(history) > 0:
                sample_k = min(sample_size, len(history))
                sampled_ids = np.random.choice(len(history), size=sample_k, replace=False)
                for s_i in sampled_ids:
                    sampled_route = history[int(s_i)]
                    if sampled_route not in selected:
                        selected.append(sampled_route)

            if len(selected) == 0:
                selected = [[]]
            route_pool[c_i] = selected
        return route_pool

    @staticmethod
    def _jaccard(route_a, route_b):
        set_a = set(route_a)
        set_b = set(route_b)
        union = set_a | set_b
        if len(union) == 0:
            return 1.0
        return len(set_a & set_b) / len(union)

    def construct_lp(self, route_pool):
        lp_model = gp.Model()
        y_vars = {}

        for c_i in range(self.courier_num):
            for r_i, route in enumerate(route_pool[c_i]):
                y_vars[c_i, r_i] = lp_model.addVar(
                    vtype=GRB.BINARY,
                    obj=len(route),
                    name=f"y_{c_i}_{r_i}",
                )

        lp_model.addConstrs(
            (
                gp.quicksum(
                    y_vars[c_i, r_i]
                    for c_i in range(self.courier_num)
                    for r_i, route in enumerate(route_pool[c_i])
                    if o_i in route
                ) <= 1
                for o_i in range(self.order_num)
            ),
            name='order'
        )

        lp_model.addConstrs(
            (
                gp.quicksum(
                    y_vars[c_i, r_i]
                    for r_i in range(len(route_pool[c_i]))
                ) == 1
                for c_i in range(self.courier_num)
            ),
            name='courier'
        )

        lp_model.modelSense = GRB.MAXIMIZE

        lp_model.update()
        lp_model.setParam('outputflag', False)
        lp_model.setParam('Presolve', 1)
        lp_model.setParam('Method', 1)

        return lp_model, y_vars


if __name__ == "__main__":
    order_num = 10
    courier_num = 3
    ogap_test = OGapLP(order_num, courier_num)

    ogap_test.add_column(0, [1, 4, 7])
    ogap_test.add_column(1, [2, 5, 8])
    ogap_test.add_column(2, [3, 6, 9])

    ogap_test.add_column(0, [2, 4, 7, 1])
    ogap_test.add_column(1, [2, 5, 8, 6])
    ogap_test.add_column(2, [3, 6, 9, 2])

    print(ogap_test.check_courier_solution(0, [1, 4, 0, 7]))
