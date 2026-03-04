from typing import Union

from torch.onnx.symbolic_opset9 import index_put

from RL_food_delivery.simulator.tools.utils import Label
from RL_food_delivery.simulator.BB_Nodes.BPC_Node import BPC_Node
from queue import PriorityQueue
import numpy as np


class Solver:
    '''
    This class incorporates branch-and-bound procedure and dynamically adds valid inequalities as cut.
    The branch-and-bound algorithm is proceeded by iteratively fixing one randomly selected decision variable as 0 or 1.
    '''

    def __init__(self, sp_solver, problem_type, set_darp_paths=None, params=None,
                 inputConfig: Union[dict, None] = None, logger=None):
        if set_darp_paths is None:
            set_darp_paths = []
        self.params = params
        self.root_node_LP = 0
        self.ip_sol = None  # the IP solution
        self.travel_cost = None
        self.max_risk = None
        self.inputConfig = inputConfig
        self.logger = logger

        self.demand_info = self.inputConfig["demand_info"]
        self.time_od = self.inputConfig["time_od"]

        self.scenario = "BPC"
        self.branching_tree = "bfs"
        self.pending_nodes = PriorityQueue()  # return the BB Node with the lowest LP value we use BFS
        self.labeling_algorithm = "jl"  # Julia
        self.branching_strategy = "nodes"
        self.best_IP_obj = np.inf
        self.best_LP_obj = 0
        self.num_added_cuts = 0
        self.opt_gap = 100
        self.sp_time = 0
        self.mp_time = 0
        self.cpu_time = 0
        self.GNN_time = 0
        self.num_explored_labels = 0
        self.previous_step = 0
        self.julia_warmup = 0
        self.root_node_time = 0

        self.clique_num = 0
        self.clique_2_num = 0

        self.sp_solver = sp_solver
        self.problem_type = problem_type
        self.last_step = -1

        self.logger_reduced_cost = None
        self.logger_routes = None

        self.Label = Label
        self.set_infeasible_S = []
        self.set_rounded_capacity = []
        self.set_rounded_capacity_rhs = []
        self.set_infeasible_paths = []
        self.set_infeasible_paths2 = []
        self.set_cliques = []

        self.num_S = 0
        self.num_inf_paths = 0
        self.num_inf_paths2 = 0
        self.num_rounded_capacity = 0
        self.num_cliques = 0
        self.set_darp_paths = set_darp_paths
        self.num_paths = 0
        self.num_selected_path = 0
        self.num_explored_nodes = 0  # record the number of explored until all nodes are explored in the BnB tree

    def solve(self):
        initial_constraints = {'set_S': [], 'set_K': [], 'enforced_pairs': [],
                               'forbid_pairs': []}  # a set contains pair of nodes for branching purpose

        root_node = BPC_Node(self,
                             branching_constraints=initial_constraints,
                             added_set_S=None,
                             set_darp_paths=self.set_darp_paths,
                             start_branching=False)

        return root_node.process(True)
        # current_processing_node = None
        #
        # if self.branching_tree == "bfs":
        #     self.pending_nodes.put((self.best_IP_obj, id(root_node), root_node))
        # while not (self.pending_nodes.empty()):
        #     if self.branching_tree == "bfs":
        #         best_LP_node, _, current_processing_node = self.pending_nodes.get()  # get the current node following last in first out rule
        #         if best_LP_node > self.best_IP_obj:
        #             print("pruned the node")
        #             break
        #
        #     # self.learning_to_cut(current_processing_node) # train the model using first 200 columns, generate the global cuts every 100 columns afterwards.
        #     # self.add_global_cuts(current_processing_node) # for all succeeding nodes.
        #     optimal_achieved, cpu_time = current_processing_node.process()
        #
        #     self.sp_time += current_processing_node.sptimerr
        #     self.mp_time += current_processing_node.mptimer
        #     self.num_explored_labels += current_processing_node.num_explored_labels
        #     self.cpu_time += cpu_time
        #
        #     if optimal_achieved:  # we consider the case when some nodes have not been processed while the optimality is achieved.
        #         break
        #     self.num_explored_nodes += 1

    def save_results(self, num_added_cuts, num_paths, num_selected_path, clique_num, clique_2_num):
        self.num_added_cuts = num_added_cuts
        self.num_paths = num_paths
        self.num_selected_path = num_selected_path
        self.clique_num = clique_num
        self.clique_2_num = clique_2_num

    def get_results(self):
        '''
        Return: best objective value, best upper bound of objective value, number of cuts, number of explored nodes
        '''
        return self.best_IP_obj, self.root_node_LP, round(
            100 * (self.best_IP_obj + 1e-3 - self.root_node_LP) / (self.best_IP_obj + 1e-3), 2), \
            self.travel_cost, self.max_risk, self.num_explored_nodes, self.num_added_cuts, self.num_paths, \
            self.cpu_time, self.root_node_time, self.sp_time, self.mp_time, self.num_explored_labels


if __name__ == "__main__":
    import logging
    import numpy as np
    import json

    from julia.api import Julia

    jl = Julia(compiled_modules=False)
    from julia import Main
    from RL_food_delivery.simulator.tools.jl_utils import JlPathGenerator

    Main.include("./pricing.jl/port.jl")

    # demand info, time_od, adj_mat
    s_input_Config = {}

    s_input_Config['demand_info'] = json.load(open(r'./data_for_test_darp/demand_info.json', 'r'))
    s_input_Config['time_od'] = np.load(r'./data_for_test_darp/time_od.npy', allow_pickle=True)
    s_input_Config['order_revenue'] = 100
    s_input_Config['vehicle_capacity'] = 5

    s_input_Config['courier_t'] = np.load(r'./data_for_test_darp/or_courier_t.npy', allow_pickle=True)
    s_input_Config['order_p_t'] = np.load(r'./data_for_test_darp/order_p_t.npy', allow_pickle=True)
    s_input_Config['order_d_t'] = np.load(r'./data_for_test_darp/order_d_t.npy', allow_pickle=True)

    ssp_solver = JlPathGenerator(Main)

    solver = Solver(sp_solver=ssp_solver,
                    problem_type='max_revenue',
                    set_darp_paths=None,
                    inputConfig=s_input_Config,
                    logger=logging)

    print(solver.solve())
