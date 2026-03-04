import numpy as np
import pandas as pd


class Label:
    def __init__(self, set_v, path_revenue) -> None:
        """
        """
        self.eta = id
        self.set_v = list(set_v)  # visited nodes
        self.path_revenue = path_revenue


def Is_Int(x):
    diff = abs(int(x) - x)
    if diff <= 1e-3 or diff >= 1 - 1e-3:
        return True
    else:
        return False


def CheckFeasibility(visited_seq, demand_info, config, t_mat):
    '''
    An implement of the version revised by Tang et al. (2010)
    Pass 1: check the capacity and max waiting time
    Pass 2: check backward to see if one can delay to compensate the max waiting time
    Pass 3: check max ride time
    Params:
    e_i: earliest time window
    l_i: latest time window
    '''
    # preprocessing
    visited_seq = visited_seq[:-1]  # except for the destination depot
    max_wait = config["MAX_W"]  # cumulative waiting time for one vehicle
    max_ride_time = config["MAX_L"]
    s = config["SERVICE_DURATION"]
    n = config["NUM_PASSENGER"]
    e_i = demand_info["Te"]
    l_i = demand_info["Tl"]

    # Pass 1:
    # initial departure time
    D = e_i[0]
    L = l_i[0]
    list_L = [L]  # latest possible departure time

    list_D = [D]  # departure time
    list_A = [D]  # arrival time

    for vi, vj in zip(visited_seq[:-1], visited_seq[1:]):
        A = D + t_mat[vi, vj]  # A at j
        D = max(A, e_i[vj]) + s[vj]  # D at j
        L = min(L + t_mat[vi, vj] + max_wait, l_i[vj])
        list_A.append(A)
        list_D.append(D)
        list_L.append(L)

    # Pass 2: backward check
    isFeasible = True

    wait_time_counter = list_D[-1] - list_A[-1]
    len_route = len(visited_seq) - 1  # starting from the last second one

    print(f"list A {list_A}, list D: {list_D}")
    for j in range(len_route - 1, -1, -1):
        list_D[j] = list_A[j + 1] - t_mat[visited_seq[j], visited_seq[j + 1]]
        list_A[j] = max(list_A[j], list_D[j] - max_wait - s[visited_seq[j]])

        if 0 < visited_seq[j] <= n:
            pick_up_index = j
            drop_off_index = visited_seq.index(visited_seq[j] + n)
            DELTA = list_D[drop_off_index] - (list_D[pick_up_index] + s[visited_seq[pick_up_index]]) - max_ride_time
            if DELTA > 0:
                if DELTA > wait_time_counter:
                    isFeasible = False
                    return isFeasible
                else:
                    list_D[j] += DELTA  # an adjustment of Delta
                    list_A[j] = max(list_A[j], list_D[j] - max_wait - s[visited_seq[j]])
                    wait_time_counter -= DELTA
                    for k in range(j, len_route + 1):  # i's successors
                        list_D[k] = max(list_D[k], list_D[k - 1] + t_mat[visited_seq[k - 1], visited_seq[k]])
            if list_D[j] > list_L[j]:  # to address the latest possible departure time at node j
                isFeasible = False
                return isFeasible
        wait_time_counter += list_D[j] - list_A[j]
    # pass 3: ride time check

    for j in range(1, len_route + 1):
        list_A[j] = list_D[j - 1] + t_mat[j - 1, j]
        list_D[j] = max(list_A[j] + s[visited_seq[j]], list_D[j])
        if n + 1 <= visited_seq[j] <= 2 * n:
            pick_up_index = j
            drop_off_index = visited_seq.index(visited_seq[j] - n)
            DELTA = list_D[drop_off_index] - (list_D[pick_up_index] + s[visited_seq[pick_up_index]]) - max_ride_time
            if DELTA > 0:
                isFeasible = False
                return isFeasible

    return isFeasible


class Node:
    def __init__(self, id, is_pickup, time_window, service_duration, load):
        self.id = id  # Unique Node ID
        self.is_pickup = is_pickup  # True if pickup, False if delivery
        self.earliest = time_window[0]  # Earliest service time
        self.latest = time_window[1]  # Latest service time
        self.service_duration = service_duration  # Service duration at node
        self.load = load  # Load change at node (positive for pickup, negative for delivery)

    def __repr__(self):
        return f"Node(id={self.id}, is_pickup={self.is_pickup})"


class MaximumClusterAlgorithm:
    def __init__(self, nodes, distance_matrix, vehicle_capacity, L=float('inf')):
        """
        Initialize algorithm
        nodes: list of Node objects (not including depot)
        distance_matrix: (n+1)*(n+1) matrix where index 0 represents depot
        vehicle_capacity: vehicle capacity
        L: heuristic parameter to limit the number of explored paths
        """
        self.nodes = nodes  # List of Node objects
        self.distance_matrix = distance_matrix
        self.vehicle_capacity = vehicle_capacity
        self.L = L  # Heuristic parameter
        self.best_sequence = []
        self.max_served = 0
        self.paths_explored = 0

    def check_feasibility(self, current_time, current_load, last_pos, served_pickups, next_node):
        # Calculate travel time from last position to next node
        travel_time = self.distance_matrix[last_pos][next_node.id]
        arrival_time = current_time + travel_time

        # Check time windows
        start_time = max(arrival_time, next_node.earliest)
        if start_time > next_node.latest:
            return None  # Not feasible

        # Check capacity
        new_load = current_load + next_node.load
        if new_load > self.vehicle_capacity or new_load < 0:
            return None  # Not feasible

        # Check precedence
        new_served_pickups = served_pickups.copy()
        if next_node.is_pickup:
            new_served_pickups.add(next_node.id)
        else:
            pickup_id = next_node.id - 1  # Assuming delivery_id = pickup_id + 1
            if pickup_id not in served_pickups:
                return None  # Precedence constraint violated

        # Update state
        new_current_time = start_time + next_node.service_duration
        new_current_load = new_load
        new_last_pos = next_node.id

        return new_current_time, new_current_load, new_last_pos, new_served_pickups

    def get_remaining_nodes(self, sequence, remaining_set, next_node):
        """Get feasible remaining nodes after adding next_node to sequence"""
        feasible_nodes = set()
        test_sequence = sequence + [next_node]

        # Track served pickups
        served_pickups = {node.id for node in test_sequence if node.is_pickup}

        for node in remaining_set:
            # Ensure delivery nodes are only considered if their pickup is served
            if not node.is_pickup and (node.id -1) not in served_pickups:
                continue

            if node != next_node and self.check_feasibility(test_sequence, node):
                feasible_nodes.add(node)

        return feasible_nodes

    def recursive_search(self, sequence, remaining_nodes, current_time, current_load, last_pos, served_pickups, depth=0,
                         max_depth=20):
        # Update best solution if current sequence serves more customers
        current_served = len([n for n in sequence if not n.is_pickup and n.id != 0])
        if current_served > self.max_served:
            self.max_served = current_served
            self.best_sequence = sequence.copy()

        if not remaining_nodes or depth >= max_depth or self.paths_explored >= self.L:
            return

        # Consider possible next nodes
        for next_node in remaining_nodes:
            # Ensure delivery nodes are only considered if their pickup is served
            if not next_node.is_pickup and (next_node.id - 1) not in served_pickups:
                continue

            feasibility = self.check_feasibility(current_time, current_load, last_pos, served_pickups, next_node)
            if feasibility:
                new_current_time, new_current_load, new_last_pos, new_served_pickups = feasibility
                self.paths_explored += 1
                new_sequence = sequence + [next_node]
                new_remaining_nodes = remaining_nodes - {next_node}
                self.recursive_search(new_sequence, new_remaining_nodes, new_current_time, new_current_load,
                                      new_last_pos, new_served_pickups, depth + 1, max_depth)
                if self.paths_explored >= self.L:
                    return

    def solve(self):
        """Main function to find maximum cluster"""
        depot = Node(0, False, (0, float('inf')), 0, 0)  # Define depot as a node with id=0
        initial_state = (0, 0, depot.id, set())  # current_time, current_load, last_pos, served_pickups
        self.recursive_search([depot], set(self.nodes), *initial_state)
        return self.best_sequence


def check_ks(sets, order_file, dis_file):
    order_data = pd.read_csv(order_file)
    dis_data = np.load(dis_file)
    N = len(order_data) // 2 - 1
    nodes = []

    for s_idx, s in enumerate(sets):
        s_e, s_l = order_data.iloc[s, 2:4]
        e_e, e_l = order_data.iloc[s + N, 2:4]
        nodes.append(Node(s_idx * 2, True, (s_e, s_l), 0, 1))
        nodes.append(Node(s_idx * 2 + 1, False, (e_e, e_l), 0, -1))

    n_list = [0] + [int(n) for n in sets] + [int(n) + N for n in sets]
    distance_matrix = dis_data[n_list, :][:, n_list]

    solver = MaximumClusterAlgorithm(nodes, distance_matrix, vehicle_capacity=N, L=10000)
    solver.solve()

    if solver.max_served == len(sets):
        return 1
    else:
        return 0
