import time
import timeit
from copy import deepcopy
import pandas as pd
from pandas.core.common import random_state

pd.options.mode.chained_assignment = None  # default='warn'
import gurobipy as gp
from gurobipy import GRB, Column
import numpy as np
import json
from queue import PriorityQueue, LifoQueue


class BPC_Node:
    '''
    An Implementation of Branch-Price-and-Cut (BPC) Algorithm
    '''

    def __init__(self, bpc_solver, branching_constraints, added_set_S=None, set_darp_paths=None,
                 start_branching=False, master_prob=None, best_LP_obj=-1):

        self.branching_constraints = deepcopy(branching_constraints)
        self.bpc_solver = bpc_solver
        self.params = self.bpc_solver.params
        self.demand_info = self.bpc_solver.demand_info

        self.time_od = self.bpc_solver.time_od
        self.scenario = self.bpc_solver.scenario
        self.master_prob = None
        self.vars = None
        self.solved = False
        self.best_IP_obj = None
        self.best_LP_obj = best_LP_obj
        self.opt_gap = 100
        self.num_added_cuts = 0
        self.num_paths = 0
        self.num_selected_paths = 0
        self.hard_time = 0
        self.start_branching = start_branching
        self.sptimer = 0
        self.mptimer = 0
        self.cut_gen_time = 0
        self.num_explored_labels = 0
        self.global_set_of_cliques = set()
        self.dual_c0 = -1  # it's a placeholder, since we don't have constraint 0 when minimizing total cost.
        self.added_set_S = [] if added_set_S is None else added_set_S
        self.set_darp_paths = [] if set_darp_paths is None else set_darp_paths

        self.RMP_path = []

        self.b_rI = []
        self.b_rI_stren = []
        self.fi_rS = []
        self.fi_rS_len = []  # two-path
        self.fi_rC_len = []  # rounded capacity
        self.fi_cliques_len = []  # two-path

        self.warmup = True  # time for initializing Julia
        self.master_prob = master_prob
        self.branching_strategy = self.bpc_solver.branching_strategy
        self.branching_tree = self.bpc_solver.branching_tree

        self.set_infeasible_paths = self.bpc_solver.set_infeasible_paths
        self.set_infeasible_paths2 = self.bpc_solver.set_infeasible_paths2
        self.set_infeasible_S = self.bpc_solver.set_infeasible_S
        self.set_rounded_capacity = self.bpc_solver.set_rounded_capacity
        self.set_rounded_capacity_rhs = self.bpc_solver.set_rounded_capacity_rhs
        self.set_cliques = self.bpc_solver.set_cliques

        self.num_S = self.bpc_solver.num_S
        self.num_inf_paths = self.bpc_solver.num_inf_paths
        self.num_inf_paths2 = self.bpc_solver.num_inf_paths2
        self.num_rounded_capacity = self.bpc_solver.num_rounded_capacity
        self.num_cliques = self.bpc_solver.num_cliques
        self.Label = self.bpc_solver.Label

        self.n = len(self.demand_info['order_id'])
        self.courier_num = self.demand_info['num_courier']

        self.order_revenue = self.bpc_solver.inputConfig['order_revenue']

        self.courier_t = self.bpc_solver.inputConfig['courier_t']
        self.order_p_t = self.bpc_solver.inputConfig['order_p_t']
        self.order_d_t = self.bpc_solver.inputConfig['order_d_t']
        self.vehicle_capacity = self.bpc_solver.inputConfig['vehicle_capacity']
        self.time_od = self.bpc_solver.inputConfig['time_od']
        self.service_time = None
        self.cost = None
        self.load = None
        self.jl_p_t = None
        self.jl_d_t = None

        self._process_jl_data()

        self.sp_solver = self.bpc_solver.sp_solver  # our julia solver

    def _process_jl_data(self):
        time_od_dim = len(self.time_od)
        self.time_od = np.concatenate([self.time_od, np.zeros(shape=(time_od_dim, 1))], axis=-1)
        self.time_od = np.concatenate([self.time_od, np.zeros(shape=(1, time_od_dim + 1))], axis=0)
        # courier + order_p + order_d + destination
        self.jl_p_t = self.courier_t.tolist() + self.order_p_t.tolist() + self.order_p_t.tolist() + [0]
        self.jl_d_t = [1e4 for _ in range(self.courier_num)] + self.order_d_t.tolist() + self.order_d_t.tolist() + [1e4]

        self.service_time = [0 for _ in range(len(self.time_od))]

        revenue_mask = np.ones_like(self.time_od)
        revenue_mask[:, -1] = 0
        for c_i in range(self.courier_num):
            revenue_mask[:, c_i] = 0

        # self.cost = -self.time_od + revenue_mask * self.order_revenue
        self.cost = revenue_mask * self.order_revenue

        # if len(self.bpc_solver.inputConfig['half_reward_order']) > 0:
        #     self.cost[self.courier_num + np.array(self.bpc_solver.inputConfig['half_reward_order']), :] = 0

        self.load = [0 for _ in range(self.courier_num)] + [1 for _ in range(self.n)] + [-1 for _ in range(self.n)] + [
            0]

    def process(self, shot=False):
        '''
        Return: Whether the optimality is achieved.
        '''
        self.time_start = timeit.default_timer()

        # Check if branching should start
        if self.start_branching:
            # If best LP objective is better than best IP objective, no need to solve the master problem
            if self.best_LP_obj > self.bpc_solver.best_IP_obj:  # prune node
                return self.solved, 0.0

            # Solve LP problem
            self.solve_lp()
        else:
            # Solve root node
            is_feasible = self.solve_root_node(shot)
            if not is_feasible:
                self.solved = False

        end = timeit.default_timer()
        if shot:
            return is_feasible
        else:
            return self.solved, end - self.time_start

    def initialize_paths(self, initial_set_of_paths=None):
        if self.bpc_solver.set_darp_paths:
            return self.bpc_solver.set_darp_paths
        elif not self.start_branching:
            return self.generate_initial_paths_combination()
        else:
            return self.generate_initial_paths_combination(initial_set_of_paths)

    def generate_initial_paths_combination(self, initial_set_of_paths=None):
        paths = []
        paths += self.generate_pseudo_initial_paths(
            method="short_trip") if not initial_set_of_paths else initial_set_of_paths
        return paths

    def extract_dual_variables(self, master_prob):
        n1, n2 = self.get_constr_ids()
        order_duals = [master_prob.getConstrByName(f"order[{o_c}]").Pi for o_c in range(n1)]
        courier_duals = [master_prob.getConstrByName(f"courier[{c_c}]").Pi for c_c in range(n2 - n1)]

        return order_duals, courier_duals

    def feed_jl_data(self):
        jl_origins = self.courier_num
        jl_orders = self.n
        jl_capacity = self.vehicle_capacity
        jl_time_od = self.time_od
        jl_cost = self.cost

        jl_load = self.load
        jl_early_time = self.jl_p_t
        jl_late_time = self.jl_d_t
        jl_service_time = self.service_time

        return jl_origins, jl_orders, jl_capacity, jl_cost, jl_time_od, jl_load, jl_early_time, jl_late_time, jl_service_time

    def warm_up(self, initial_set_of_paths=None):
        """
        A warm-up to get set of feasible columns
        """
        set_darp_paths = self.initialize_paths(initial_set_of_paths)

        # print("set_darp_paths:", [(p.set_v,p.path_revenue) for p in set_darp_paths])
        #
        # raise SystemError

        iter_time = 0
        master_prob = self.set_up_RMP_model(set_darp_paths)  # initiate the Gurobi model.

        pred_first_path = None

        while True:
            iter_time += 1
            master_prob = self.solve_MP(master_prob)
            self.mptimer += master_prob.Runtime

            if master_prob.status == 3:  # infeasible model
                print(f"MP is infeasible [Warm_up] at iteration: {iter_time}")
                return False  # MP_is_not_feasible

            order_dual, courier_dual = self.extract_dual_variables(master_prob)

            path_to_adds, path_reduced_costs = self.sp_solver.solve(*self.feed_jl_data(), o_dual=order_dual,
                                                                    v_dual=courier_dual)

            if pred_first_path is not None:
                if list(pred_first_path) == list(path_to_adds[0]):
                    break
            pred_first_path = path_to_adds[0]

            print(path_to_adds)
            print(path_reduced_costs)

            if np.max(path_reduced_costs) > 1e-3:  # causing the digit set in julia is 1e-4
                master_prob = self.adding_labels(master_prob, path_to_adds)
            else:
                break

        print(f"UB:{self.bpc_solver.best_IP_obj}, LB:{master_prob.ObjVal}")

        master_prob.update()

        self.warmup = False
        self.master_prob = master_prob
        return True, iter_time

    def solve_root_node(self, shot):
        MP_is_feasible, warm_up_iter_time = self.warm_up()  # self.generate_pseudo_initial_paths()
        if not MP_is_feasible:
            return MP_is_feasible
        print("start solving root node")

        master_prob = self.master_prob.copy()
        master_prob.optimize()

        # just solve the RMP
        # todo careful!
        # x_vars = master_prob.getVars()
        # for var in x_vars:
        #     var.vtype = GRB.BINARY

        selected_half_orders = dict(zip(self.bpc_solver.inputConfig['half_reward_order'],
                                        [0] * len(self.bpc_solver.inputConfig['half_reward_order'])))

        selected_x = []
        for v_idx, var in enumerate(master_prob.getVars()):
            if var.X > 1e-6:
                temp_path = np.array(self.RMP_path[v_idx][1:-1]) - self.courier_num
                for order in temp_path:
                    if order in selected_half_orders.keys():
                        selected_half_orders[order] += var.X
                selected_x.append(var.X)

        # print(selected_half_orders)
        # print(selected_x)

        # actually we have solved the problem, if we don't want add cuts, then we can stop here
        # while True:  # iter_time < max_iter_times+num_initial_paths:
        #     iter_time += 1
        #     master_prob = self.solve_MP(master_prob)  # the model that is set up via Gurobi
        #     self.mptimer += master_prob.Runtime
        #
        #     if master_prob.status == 3:  # infeasible model
        #         print("MP is infeasible [Root Node] !!!!!!!!")
        #         return False  # not feasible
        #
        #     solution = [var.x for var in master_prob.getVars()]
        #     order_dual,courier_dual = self.extract_dual_variables(master_prob)
        #
        #
        #     path_to_add, path_revenue = self.sp_solver.solve(*self.feed_jl_data(), o_dual=order_dual,
        #                                                      v_dual=courier_dual)
        #
        #     if path_revenue > 1e-3:  # causing the digit set in julia is 1e-4
        #         master_prob = self.adding_labels(master_prob, path_to_add)
        #     else:
        #         break
        #
        # self.bpc_solver.root_node_time = self.sptimer + self.mptimer  # update the time for solving the root node

        # yvar_values = self.update_metrics(master_prob)
        #
        # self.check_sol_intergrity(yvar_values, master_prob)
        if shot:
            return master_prob.ObjVal, selected_half_orders
        else:
            return True  # MP is feasible

    def solve_lp(self):
        iter_time = 0
        use_exact_dominance = False
        master_prob = self.master_prob.copy()
        while True:  # iter_time < max_iter_times:
            iter_time += 1
            # master_problem_solver(set_darp_paths)
            # the model that is set up via Gurobi
            master_prob = self.solve_MP(master_prob)
            self.mptimer += master_prob.Runtime

            if master_prob.status == 3:  # infeasible model
                return

            solution = [var.x for var in master_prob.getVars()]
            dual_vars = self.extract_dual_variables(master_prob, iter_time)

            set_path_to_add, set_travel_cost, set_risk_per_passenger, julia_info = self.jl_generator.solve(
                self.dual_c0, dual_vars, self.set_darp_paths,
                self.set_infeasible_paths + self.set_infeasible_paths2,
                self.set_infeasible_S, self.set_cliques, self.added_set_S, self.set_rounded_capacity,
                self.branching_constraints, use_exact_dominance,
                self.warmup, self.branching_strategy, problem_type="RDARP")

            if set_path_to_add:
                ## adding dual collecting here to avoid inconsistency.
                master_prob, _ = self.adding_labels(master_prob, set_path_to_add, set_travel_cost,
                                                    set_risk_per_passenger, None, iter_time)
            else:
                if use_exact_dominance:
                    break
                use_exact_dominance = True

            if iter_time % 100 == 0:
                print(f"UB:{self.bpc_solver.best_IP_obj}, LB:{master_prob.ObjVal}")

            # if self.params.Run.do_export and self.params.Run.enabled_GNN_Train:
            #     current_iteration = self.bpc_solver.num_explored_labels + self.num_explored_labels
            #     current_step = (
            #            current_iteration // self.params.GNN.SAMPLE_SIZE_PER_STEP) * self.params.GNN.SAMPLE_SIZE_PER_STEP
            #     if (
            #         current_step>self.bpc_solver.last_step
            #     ):
            #         self.write_master_problem_to_lp(master_prob, current_iteration)
            #         self.bpc_solver.last_step = current_step

        yvar_values = self.update_metrics(julia_info, master_prob)

        self.check_sol_intergrity(yvar_values, master_prob, branching_start=True)

    def check_sol_intergrity(self, yvar_values, master_prob, branching_start=False):

        integer_ids = [k for k, v in enumerate(yvar_values) if v > 0.999]
        fractional_ids = [k for k, v in enumerate(yvar_values) if 0.001 < v < 0.999]

        self.best_LP_obj = master_prob.ObjVal

        if not branching_start:
            self.bpc_solver.root_node_LP = master_prob.ObjVal

        if not fractional_ids:  # no fractional solutions
            self.update_solution(integer_ids, master_prob.ObjVal)
            print('Found one integer solution!')

        else:  # If there are fractional solutions
            if branching_start:
                self.handle_fractional_solution(master_prob, integer_ids, fractional_ids)
            if not self.solved:
                self.prepare_for_branching(master_prob, yvar_values)

    def update_solution(self, integer_ids, objective_value):
        self.bpc_solver.ip_sol = [self.set_darp_paths[k].set_v for k in integer_ids]
        self.bpc_solver.travel_cost = sum([self.set_darp_paths[k].travel_cost for k in integer_ids])
        self.bpc_solver.best_IP_obj = objective_value

    def handle_fractional_solution(self, master_prob, integer_ids, fractional_ids):
        # if self.bpc_solver.num_explored_nodes % 5 == 1:
        #     self.solve_IP(master_prob)  # Update the IP solution if available
        if self.best_LP_obj > self.bpc_solver.best_IP_obj:
            return
        elif np.abs(
                self.bpc_solver.best_IP_obj - self.best_LP_obj) <= 1e-5:
            self.update_solution(integer_ids, master_prob.ObjVal)
            self.solved = True

    def prepare_for_branching(self, master_prob, yvar_values):
        self.master_prob = master_prob.copy()

        self.branching(branching_on=self.branching_strategy, y_vars=yvar_values)
        self.start_branching = True

    def set_up_RMP_model(self, set_darp_paths):
        """
        Set up the Gurobi-based model
        """
        model = gp.Model(name="RMP")
        num_patterns = len(set_darp_paths)

        vehicle_coeffs = []
        order_coeffs = []
        path_coeffs = []

        for path in set_darp_paths:
            vehicle_coeff = np.zeros(self.courier_num)
            order_coeff = np.zeros(self.n)
            vehicle_coeff[path.set_v[0]] = 1
            vehicle_coeffs.append(vehicle_coeff)
            served_node = [i for i in path.set_v[1:] if i < self.n]
            order_coeff[served_node] = 1
            order_coeffs.append(order_coeff)
            path_coeffs.append(path.path_revenue)
        x_vars = model.addVars(num_patterns, obj=path_coeffs, lb=0, vtype=GRB.CONTINUOUS, name="x")

        model.addConstrs(
            (gp.quicksum(order_coeffs[x][i] * x_vars[x] for x in range(num_patterns)) <= 1 for i in range(self.n)),
            name='order')

        model.addConstrs(
            (gp.quicksum(vehicle_coeffs[x][i] * x_vars[x] for x in range(num_patterns)) <= 1 for i in
             range(self.courier_num)), name='courier')

        model.modelSense = GRB.MAXIMIZE

        model.update()
        model.setParam('outputflag', False)
        model.setParam('Presolve', 0)
        model.setParam('Method', 0)
        model.setParam('ScaleFlag', 1)

        # for check
        print("finish create RMP")
        # model.write("RMP_model.lp")

        return model

    def solve_MP(self, m):
        m.update()
        m.optimize()
        return m

    def get_clique_coefficients(self, new_added_cuts, set_darp_paths=None):
        fi_cliques_coeff = []

        if set_darp_paths == None:
            set_darp_paths = self.set_darp_paths
        for path in set_darp_paths:
            r = set([s for s in zip(path.set_v[:-1], path.set_v[1:])])

            fi_len_cliques = [len([1 for arc in r if (arc[0] in inf_S) and (arc[1] not in inf_S)]) for inf_S in
                              new_added_cuts]  # rounded capacity
            if fi_len_cliques:
                fi_cliques_coeff.append(fi_len_cliques)
        return fi_cliques_coeff

    def adding_cuts_to_master_problem(self, model, cuts, set_darp_paths):
        i = -1
        new_added_cuts = []
        for i, cut in enumerate(cuts):
            new_added_cuts.append(cut)
            if 1 + i + self.num_cliques >= self.params.GNN.NUM_CLIQUE_THRESHOLD:
                break
        fi_cliques_coeff = self.get_clique_coefficients(new_added_cuts,
                                                        set_darp_paths)  # append the coefficients to fi_cliques_len

        # get variables
        y = model.getVars()[1:]  # the first one is pseudo risk (H_max)
        fi_clique = np.array(fi_cliques_coeff).T
        # print(f"y: {len(y)}; shape of fi: {fi_clique.shape}, previous_num_cliques: {self.num_cliques}, new cuts: {len(new_added_cuts)}")
        for i in range(len(new_added_cuts)):
            model.addConstr(gp.LinExpr(fi_clique[i], y) >= 2, name=f"NeuCuts[{self.num_cliques + i + 1}]")
        model.update()

        self.set_cliques.extend(new_added_cuts)
        self.num_cliques += (i + 1)

        return model

    def update_master_problem(self, model, new_path, path_rev):
        '''
        remove: remove invalid columns: self.selected_column_id
        add new columns to MP,
        update the constraints
        '''
        consts = model.getConstrs()
        new_path_py = np.array(new_path) - 1  # from julia index to python index
        served_order = [i - self.courier_num for i in new_path_py[1:-1] if i < self.n + self.courier_num]
        coff_1 = [1 if i in served_order else 0 for i in range(self.n)]
        coff_2 = [0 for _ in range(self.courier_num)]
        coff_2[new_path_py[0]] = 1

        new_column = Column(coff_1 + coff_2, consts)
        model.addVar(name=f"x[{len(model.getVars())}]", vtype=GRB.CONTINUOUS, lb=0, obj=path_rev, column=new_column)

        model.update()
        return model  # , var, constr

    def update_cut_constraints(self, LHS):
        """
        Add cuts based on whether enabling the types of cuts.
        """
        if self.params.Features.CUT_INFEASIBLE_PATHS:
            if self.b_rI:
                LHS += self.b_rI[-1]
            if self.b_rI_stren:
                LHS += self.b_rI_stren[-1]
        # print("step_1", len(LHS))
        if self.params.Features.CUT_TWO_PATHS or self.params.Features.GNN_CLIQUE_TEST:
            LHS += self.fi_rS_len[-1]

        # print("step_2", len(LHS))
        if self.params.Features.CUT_ROUNDED_CAPACITY:
            LHS += self.fi_rC_len[-1]

        # print("step_3", len(LHS))
        # print("after_step_3: ", self.fi_cliques_len)
        # print("after_step_3: ", self.fi_cliques_len[-1])
        if self.params.Run.enabled_GNN_Train and self.fi_cliques_len:
            LHS += self.fi_cliques_len[-1]
        # print("step_4", len(LHS))
        # print(f"check the dim: {len(self.fi_cliques_len[-1])}, {len(self.set_cliques)}")
        return LHS

    def update_master_problem_rhs(self):
        """
        Triggered after warmup.
        """
        n1, n2, n3, n4, n5, n6, n7, n8 = self.get_constr_ids()
        length_per_inf_path = [len(i) - 1 for i in self.set_infeasible_paths]
        lenth_per_stren_inf_path = [len(i) - 2 for i in self.set_infeasible_paths2]
        self.master_prob.setAttr("RHS", self.master_prob.getConstrs()[n3:n4],
                                 length_per_inf_path)  # update the RHS then.
        self.master_prob.setAttr("RHS", self.master_prob.getConstrs()[n4:n5],
                                 lenth_per_stren_inf_path)  # update the RHS then.
        self.master_prob.setAttr("RHS", self.master_prob.getConstrs()[n5:n6],
                                 2 * np.ones(self.num_S))  # update the RHS then.
        self.master_prob.setAttr("RHS", self.master_prob.getConstrs()[n6:n7],
                                 self.set_rounded_capacity_rhs)  # update the RHS then.
        # update fleet size.
        self.master_prob.update()

    def adding_labels(self, master_prob, path_to_adds):

        for path_to_add in path_to_adds:
            # print(path_to_add)
            travel_cost = self._cal_rev(path_to_add)
            master_prob = self.update_master_problem(master_prob, path_to_add, travel_cost)
            self.num_explored_labels += 1
        return master_prob

    def _cal_rev(self, path_to_add):
        path_to_add_py = np.array(path_to_add) - 1  # from julia index to python index
        self.RMP_path.append(path_to_add_py)

        rev = 0
        for n_i in path_to_add_py[1:-1]:
            if n_i not in self.bpc_solver.inputConfig['half_reward_order']:
                rev += self.order_revenue
        return rev

    def write_info_to_json(self, m, dual_vars, iter_time, solutions):
        with open(self.bpc_solver.logger_reduced_cost, 'a') as f:
            json.dump({"Node_ID": self.bpc_solver.num_explored_nodes,
                       "cpu_time": timeit.default_timer() - self.bpc_solver.time_start,
                       "timer": self.bpc_solver.sp_time + self.sptimer,
                       "iter_time": iter_time,
                       "sample_id": self.bpc_solver.sample_id,
                       "best_LP": m.ObjVal,
                       "best_IP": self.bpc_solver.best_IP_obj,
                       "dual_vars": dual_vars,
                       "solutions": solutions}, f)
            f.write("\n")

    def update_metrics(self, master_prob):
        yvar_values = [v.X for v in master_prob.getVars()[1:]]
        sum_y = sum(yvar_values)
        self.num_paths = len(self.set_darp_paths)
        self.num_selected_paths = sum_y
        return yvar_values

    def int_check(self):
        '''
        return:
        True if the solution is integer, False otherwise;
        list of fractional varibles (if any)
        '''
        fractional_yvars = []
        for yvar_name, yvar in self.vars.y.items():
            if yvar.X < 0.001 or yvar.X > 0.999:
                continue
            else:
                fractional_yvars.append(yvar_name)
        if fractional_yvars:  # no fractional varibale in solution is found
            print("the solution is not integer")
            return False, fractional_yvars
        else:
            return True, fractional_yvars

    def branching(self, branching_on, y_vars):
        """
        First, branching on # of vehicles
        Second, branchiong on pair of customers//branching on arcs
        return: enforce: two nodes(passengers) on the same trip; forbid: separate.
        """
        num_vehicles = sum(y_vars)

        if not self.Is_Int(num_vehicles):  # if fractional, first branching on number of nodes
            # raise ValueError(f"The number of vehicles is not integer: {num_vehicles}")
            print("branching on number num_vehicle")
            l_node, r_node = self.branching_on_num_vehicles(num_vehicles)
        elif branching_on == "nodes":  # we branch on pair of nodes (as secondary be default)
            print("branch on nodes")
            l_node, r_node = self.branching_on_pairwise_nodes(y_vars)
        else:
            print("Check input branching method!")
            return

        if self.branching_tree == "bfs":
            if l_node:
                self.bpc_solver.pending_nodes.put((self.best_LP_obj, id(l_node), l_node))
            if r_node:
                self.bpc_solver.pending_nodes.put((self.best_LP_obj - 1e-2, id(r_node), r_node))  # >= is of priority
        elif self.branching_tree == "dfs":
            if l_node:
                self.bpc_solver.pending_nodes.put(l_node)
            if r_node:
                self.bpc_solver.pending_nodes.put(r_node)

    # branching strategies:
    def branching_on_num_vehicles(self, times_departing_depot):
        self.added_set_S.append(["vehicles", times_departing_depot])
        return self.generate_BPC_Node_branches(times_departing_depot, method="vehicles")

    def branching_on_pairwise_nodes(self, y_vars):

        n = self.n
        outflow = np.zeros((2 * n + 2, 2 * n + 2))
        paths = self.set_darp_paths
        visited_list_of_node_pair = [s[1] for s in self.added_set_S if s[0] != "vehicles"]

        for r in range(len(y_vars)):
            if y_vars[r] > 1e-4:  # considered as valid LP solution
                path = np.array(paths[r].set_v, dtype=np.int64)
                outflow[path[:-1], path[1:]] += y_vars[r]

        outflow[self.adj_mat == 0] = 0
        outflow[:, 2 * n + 1] = np.nan
        outflow[0, :] = np.nan

        best_pairwise_outflow = 0.5 - 1e-4  # must be fractional solutions
        best_ij = [None, None]
        best_pair_found = False
        for i in range(1, 2 * n + 1):
            for j in range(1, 2 * n + 1):
                # if i<j and self.adj_mat[i,j]!=0: # i==j-n: we only need to consider a set of two passengers.
                if i < j:
                    node_pair = [i, j]
                    pairwise_outflow = np.nansum(outflow[node_pair, :]) - np.nansum(
                        outflow[np.ix_(node_pair, node_pair)])
                    if [i, j] not in visited_list_of_node_pair and [j, i] not in visited_list_of_node_pair:
                        if np.abs(pairwise_outflow - 1.5) < best_pairwise_outflow:
                            best_pairwise_outflow = np.abs(pairwise_outflow - 1.5)
                            best_ij = [i, j]
                            if best_pairwise_outflow < 1e-4:  # we can stop early when we find an exactly 1.5 solution.
                                best_pair_found = True
                                break
            if best_pair_found:  # break another loop since we have the best pair
                break
        if best_ij[0] == None:  # all integer.
            return None, None

        self.added_set_S.append(["nodes"] + [best_ij])
        return self.generate_BPC_Node_branches(best_ij, "nodes")

    def generate_BPC_Node_branches(self, best_pair, method):
        """
        best_pair: pair of nodes, customers, or arcs.
        method="arc", "nodes", "customers"
        if method = vehicle: pair is RHS (floor or ceil)
        """

        left_grb_model = self.master_prob.copy()
        left_branching_constraints = deepcopy(self.branching_constraints)
        left_set_darp_paths = deepcopy(self.set_darp_paths)

        right_grb_model = self.master_prob.copy()
        right_branching_constraints = deepcopy(self.branching_constraints)
        right_set_darp_paths = deepcopy(self.set_darp_paths)

        if method == "vehicles":
            left_branching_constraints['set_K'].append([np.floor(best_pair), "<="])
            right_branching_constraints['set_K'].append([np.ceil(best_pair), ">="])
        else:
            left_branching_constraints['forbid_pairs'].append([method] + [best_pair])
            right_branching_constraints['enforced_pairs'].append([method] + [best_pair])

        if method == "nodes":
            left_set_darp_paths, left_b_rI, left_model = self.find_valid_columns_for_branching_on_nodes(
                left_branching_constraints, left_grb_model, left_set_darp_paths,
                same_trip=False)  # enforce to same trip
            right_set_darp_paths, right_b_rI, right_model = self.find_valid_columns_for_branching_on_nodes(
                right_branching_constraints, right_grb_model, right_set_darp_paths,
                same_trip=True)  # forbid to same trip (must separate)

        elif method == "vehicles":
            left_model = self.find_valid_columns_for_branching_on_vehicles(
                left_branching_constraints, left_grb_model)
            right_model = self.find_valid_columns_for_branching_on_vehicles(
                right_branching_constraints, right_grb_model)
        else:
            print("check the input method!!")
            return

        left_node = BPC_Node(bpc_solver=self.bpc_solver,
                             master_prob=left_model,
                             branching_constraints=left_branching_constraints,
                             set_darp_paths=left_set_darp_paths,
                             added_set_S=list(self.added_set_S),
                             start_branching=True,
                             best_LP_obj=self.best_LP_obj)

        right_node = BPC_Node(bpc_solver=self.bpc_solver,
                              master_prob=right_model,
                              branching_constraints=right_branching_constraints,
                              set_darp_paths=right_set_darp_paths,
                              added_set_S=list(self.added_set_S),
                              start_branching=True,
                              best_LP_obj=self.best_LP_obj)
        return left_node, right_node

    @staticmethod
    def find_valid_columns_for_branching_on_vehicles(branching_constraints, model):
        sense = branching_constraints['set_K'][-1:][0][1]
        if sense == "<=":  # floor
            rhs = branching_constraints['set_K'][-1:][0][0]
            model.addConstr(gp.quicksum(model.getVars()) <= rhs,
                            name=rf"total_vehicle[{len(branching_constraints['set_K']) - 1}]")
        else:
            rhs = branching_constraints['set_K'][-1:][0][0]
            model.addConstr(gp.quicksum(model.getVars()) >= rhs,
                            name=rf"total_vehicle[{len(branching_constraints['set_K']) - 1}]")
        model.update()

        return model

    def find_valid_columns_for_branching_on_nodes(self, branching_constraints, model, set_darp_paths, same_trip=False):
        '''
        find valid columns that are aligned with branching rules
        '''
        b_rI = self.b_rI
        # selected_darp_paths, model = self.find_valid_columns(set_darp_paths,model,branching_constraints)
        selected_darp_paths = set_darp_paths

        if same_trip:
            added_S = branching_constraints['enforced_pairs'][-1:]  # on same trip
            if added_S[0][0] == "nodes":
                b_ij_r = [len([1 for arc in zip(p.set_v[:-1], p.set_v[1:]) if
                               arc[0] in added_S[0][1] and arc[1] not in added_S[0][1]]) for p in selected_darp_paths]
                model.addConstr(gp.LinExpr(b_ij_r, model.getVars()[1:]) <= 1)
                model.update()
        else:
            added_S = branching_constraints['forbid_pairs'][-1:]
            if added_S[0][0] == "nodes":
                b_ij_r = [len([1 for arc in zip(p.set_v[:-1], p.set_v[1:]) if
                               arc[0] in added_S[0][1] and arc[1] not in added_S[0][1]]) for p in selected_darp_paths]
                model.addConstr(gp.LinExpr(b_ij_r, model.getVars()[1:]) >= 2)
                model.update()

        return selected_darp_paths, b_rI, model

    def generate_pseudo_initial_paths(self, method="long_trip"):
        """
        method:
        long-trip: a dummay path covering all passengers with super large travel cost
        short-trip: a trip only cover one passenger
        """

        if method == "long_trip":
            path = [0] + [i for i in range(self.n)]
            path_revenue = -1e9
            long_label = self.Label(path_revenue=path_revenue, set_v=path)
            results = [long_label]
            return results

        elif method == "short_trip":
            results = []
            time_od = self.time_od
            for c_i in range(self.courier_num):
                for i in range(self.courier_num, self.n + self.courier_num):
                    path = [c_i, i, self.n + i]
                    # we need to valid the path
                    if not self._valid_short_path(path):
                        continue
                    if i - self.courier_num in self.bpc_solver.inputConfig['half_reward_order']:
                        # path_revenue = self.order_revenue - time_od[c_i, i] - time_od[i, self.n + i]
                        path_revenue = self.order_revenue / 2
                    else:
                        path_revenue = self.order_revenue

                    self.RMP_path.append(path)

                    label_to_add = self.Label(path_revenue=path_revenue, set_v=path)
                    results.append(label_to_add)
            return results
        else:
            print("Check the input initial path generation method!!!")
            return None

    def _valid_short_path(self, path):
        # this function is to use to check short initial_path validation, so we don't have to do the capacity check
        # short path should be like [c_i, i, i+n]
        courier_id = path[0]
        order_id = int(path[1] - self.courier_num)
        s_t = self.courier_t[courier_id]
        d_t = np.max([self.order_p_t[order_id], s_t + self.time_od[courier_id, order_id + self.courier_num]]) + \
              self.time_od[order_id, order_id + self.n]

        if d_t > self.order_d_t[order_id]:
            return False
        else:
            return True

    def generate_labels(self, route, travel_cost, n):
        '''
        Generate labels based on input: route and risk information
        '''
        results = []
        flag = [1 if i in route else 0 for i in range(2 * n + 2)]
        label_to_add = self.Label(hs=[0] * n,
                                  travel_cost=travel_cost,
                                  set_v=route,
                                  flag=flag)
        results.append(label_to_add)

        return results

    def find_risky_paths(self):
        '''
        find the rounded risk cut.
        '''

        n_dim = self.adj_mat.shape[0]
        p_adj_mat = self.adj_mat[1:n_dim // 2, 1:n_dim // 2]

        n_p = p_adj_mat.shape[0]

        xid, yid = np.where(p_adj_mat == 1)  # the arcs in the graph

        adj_arcs = [[i, j] for i, j in zip(xid, yid) if i < j]

        visited = []

        for arc in adj_arcs:  # (i,j) in A.
            i, j = arc
            successors = yid[np.where(xid == j)]  # starting from j.
            for k in successors[successors != i]:  # making sure it will not connect back.
                set_to_add = [i + 1, j + 1, k + 1]
                if set_to_add not in visited:
                    visited.append(set_to_add)
        # node that the first node is the first passenger, now indexed by 0.
        rs = np.array(self.demand_info["risk_per_node"])

        violated_set_S = []
        for set_to_test in visited:
            min_deliver = np.min(self.time_od[set_to_test[-1], [i + n_p for i in set_to_test]])
            d = np.argmin(self.time_od[set_to_test[-1], :] == min_deliver)
            if d != 2:  # not deliver the last one.
                min_possible_risk = sum(rs[set_to_test[:2]]) * min_deliver + sum(rs[set_to_test[:1]]) * self.time_od[
                    set_to_test[0], set_to_test[1]]
            else:
                min_possible_risk = sum(rs[set_to_test[:2]]) * min_deliver

            if min_possible_risk >= self.params.Epsilon_Constraints_Method.EPSILON_EoT:
                violated_set_S.append([(i + 1, j + 1) for i, j in zip(set_to_test[:-1], set_to_test[1:])])

        RHSs = [2] * len(violated_set_S)

        return violated_set_S, RHSs

    def find_rounded_capacity_set(self):
        '''
        Source: Appendix C in Gschwind and Irnich (2015)
        '''
        n = self.n
        violated_set_S = []
        RHSs = []
        max_C = self.params.Paratransit.Max_C  # the capacity of the vehicle
        load_per_node = self.demand_info["load_per_node"]

        pi_S = lambda set_S: np.sum(
            [load_per_node[d - n] for d in set_S if (n + 1 <= d <= 2 * n) and (d - n not in set_S)])

        sigma_S = lambda set_S: np.sum([load_per_node[o + n] for o in set_S if (1 <= o <= n) and (o + n not in set_S)])

        S_outflow = lambda set_S, x_ij: np.nansum(x_ij[set_S, :]) - np.nansum(x_ij[np.ix_(set_S, set_S)])

        outflow_LB = lambda set_S: max([1.0, np.ceil(pi_S(set_S) / max_C), np.ceil(-sigma_S(set_S) / max_C)])

        f_S = lambda set_S, x_ij, l1, l2, l3: l1 * (
                max([pi_S(set_S), -sigma_S(set_S)]) - max_C * S_outflow(set_S, x_ij)) + \
                                              l2 * max_C * (max([np.ceil(pi_S(set_S) / max_C),
                                                                 np.ceil(-sigma_S(set_S) / max_C)]) - S_outflow(set_S,
                                                                                                                x_ij)) + \
                                              l3 * (min([pi_S(set_S), -sigma_S(set_S)]) - max_C * S_outflow(set_S,
                                                                                                            x_ij))

        for seed_i in range(15):
            np.random.seed(seed_i)
            x_ij = 0.2 * np.random.rand(2 * n + 2, 2 * n + 2)  # may change back to 0.5
            x_ij[self.adj_mat == 0] = np.nan

            # random lambda:
            l1 = np.random.uniform(1, 5)
            l2 = np.random.uniform(1, 5)
            l3 = np.random.uniform(0, 1)

            pq = LifoQueue()

            for i in range(1, 2 * n + 1):
                pq.put([0, S_outflow([i], x_ij), [i]])  # Loop for every node.

            while not pq.empty():
                max_delta_f_S, old_outflow, set_S = pq.get()
                best_j = None
                best_f_S = None
                for j in range(1, 2 * n + 1):
                    if j not in set_S:
                        new_f_S = f_S(set_S + [j], x_ij, l1, l2, l3)  # - f_S(set_S)
                        if new_f_S > max_delta_f_S:
                            best_j = j
                            best_f_S = new_f_S
                            max_delta_f_S = best_f_S
                if best_j == None:
                    continue
                best_set_S = set_S + [best_j]
                RHS = outflow_LB(best_set_S)
                LHS = S_outflow(best_set_S, x_ij)
                if LHS < 0.05 * RHS:  # len(best_set_S) <=4:
                    continue  # condition 1, far from violation.
                if LHS < RHS:  # the violation.
                    if set(best_set_S) not in violated_set_S:
                        violated_set_S.append(set(best_set_S))
                        RHSs.append(RHS)
                    pq.put([best_f_S, LHS, best_set_S])
                else:
                    continue
        violated_set_S = [list(i) for i in violated_set_S]

        return violated_set_S, RHSs

    def find_two_path_cuts(self, method="GNN"):
        if method == "separation_heuristic":
            return self.find_two_path_cuts_separation_heuristic()
        elif method == "GNN":
            print("GNN method is used for finding 2-path cuts=======")
            return self.find_two_path_cuts_GNN()
        else:
            raise ValueError("Check the input method!")

    def find_two_path_cuts_GNN(self):
        '''
        read the txt files and get the set.
        '''
        set_S_collection = []
        instance_name = self.bpc_solver.inputConfig["instance_name"]
        clique_file = f"gnn_module/gnn_outputs/cliques/{instance_name}.txt"
        with open(clique_file, 'r') as f:
            for line in f:
                # clique = line.split(":")[0]
                set_S_collection.append([int(i) for i in line[1:-2].split(", ")])
        print(f"TEST: Got {len(set_S_collection)} 2-path cuts from GNN......")
        if not set_S_collection:
            return [[1, 2 * self.n + 2]]
        return set_S_collection

    def find_two_path_cuts_separation_heuristic(self):
        n = self.n
        set_S_collection = []

        for seed_i in range(15):
            np.random.seed(seed_i)

            x_ij = 0.3 * np.random.rand(2 * n + 2, 2 * n + 2)
            x_ij[self.adj_mat == 0] = np.nan
            pq = PriorityQueue()

            for i in range(1, 2 * n + 1):
                pq.put([np.nansum(x_ij[i, :]), [i], 0])

            explored = []

            while not pq.empty() and len(set_S_collection) <= 500:
                sum_x, path, travel_time = pq.get()
                for j in range(1, 2 * n + 1):  # exclude origin and destination
                    if j not in path:
                        new_path = path + [j]
                        if set(new_path) not in explored:
                            explored.append(set(new_path))
                        else:
                            continue
                        v_sum = np.nansum(x_ij[new_path, :]) - np.nansum(x_ij[np.ix_(new_path, new_path)])
                        if v_sum >= 2:  # increasing this threshold may increase the number of cuts.
                            continue
                        pq.put([v_sum, new_path, 0])
                        if set(new_path) not in set_S_collection and len(new_path) <= 6:
                            set_S_collection.append(set(new_path))
                    else:
                        break

        set_S_collection = [[j + 1 for j in i] for i in set_S_collection]
        if not set_S_collection:
            return [[1, 2 * n + 2]]
        return set_S_collection

    def parse_results(self):
        return self.num_added_cuts, self.num_paths, self.num_selected_paths, self.num_cliques, np.sum(
            self.clique_2_indicator)

    def parse_inf_path_outputs(self, set_risk_inf_paths, set_infeasible_paths, set_infeasible_paths2, set_infeasible_S,
                               set_rounded_capacity, set_rounded_capacity_rhs, set_cliques):

        self.set_infeasible_paths = set_infeasible_paths + set_risk_inf_paths
        self.set_infeasible_paths2 = set_infeasible_paths2  # strengthened

        self.set_infeasible_S = [[i for i in set_s] for set_s in set_infeasible_S]

        for i in range(len(self.set_infeasible_S)):
            self.set_infeasible_S[i] = [a - 1 for a in self.set_infeasible_S[i]]

        self.set_rounded_capacity = set_rounded_capacity
        self.set_rounded_capacity_rhs = set_rounded_capacity_rhs

        for i in range(len(self.set_infeasible_paths)):
            self.set_infeasible_paths[i] = [(a[0] - 1, a[1] - 1) for a in self.set_infeasible_paths[i]]

        for i in range(len(self.set_infeasible_paths2)):
            self.set_infeasible_paths2[i] = [(a[0] - 1, a[1] - 1) for a in self.set_infeasible_paths2[i]]

        self.set_cliques = set_cliques
        self.num_cliques = len(self.set_cliques)

        self.num_inf_paths = len(self.set_infeasible_paths)
        self.num_inf_paths2 = len(self.set_infeasible_paths2)
        self.num_S = len(self.set_infeasible_S)
        self.num_rounded_capacity = len(self.set_rounded_capacity_rhs)
        print(
            f"Collected valid inequalities:, IPEC: {self.num_inf_paths}, strengthened IPEC: {self.num_inf_paths2}, 2-path: {self.num_S}, rounded capacity: {self.num_rounded_capacity}")

        self.bpc_solver.set_infeasible_S = self.set_infeasible_S
        self.bpc_solver.set_rounded_capacity = self.set_rounded_capacity
        self.bpc_solver.set_rounded_capacity_rhs = self.set_rounded_capacity_rhs
        self.bpc_solver.set_infeasible_paths = self.set_infeasible_paths
        self.bpc_solver.set_infeasible_paths2 = self.set_infeasible_paths2
        self.bpc_solver.num_S = len(self.set_infeasible_S)
        self.bpc_solver.num_inf_paths = len(self.set_infeasible_paths)
        self.bpc_solver.num_inf_paths2 = len(self.set_infeasible_paths2)
        self.bpc_solver.num_rounded_capacity = len(self.set_rounded_capacity)

        self.bpc_solver.set_cliques = self.set_cliques
        self.bpc_solver.num_cliques = len(self.set_cliques)

        if not self.params.Features.CUT_ENABLED:
            assert self.bpc_solver.num_S == 0
            assert self.bpc_solver.num_inf_paths == 0
            assert self.bpc_solver.num_inf_paths2 == 0
            assert self.bpc_solver.num_rounded_capacity == 0

    def Is_Int(self, x):
        diff = abs(int(x) - x)
        if diff <= 1e-3 or diff >= 1 - 1e-3:
            return True
        else:
            return False

    def get_constr_ids(self):
        n1 = self.n
        n2 = n1 + self.courier_num
        return n1, n2
