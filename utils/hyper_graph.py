import itertools
import os
from collections import defaultdict
from copy import deepcopy

from scipy.spatial import KDTree
import numpy as np
import yaml
from RL_food_delivery.utils.order_pre import DataPre, OrderDelivery
from RL_food_delivery.utils.util_funs import haversine, christofides_open_tsp

_CONF_PATH = os.path.join(os.path.dirname(__file__), '..', 'conf', 'conf.yaml')


class HyperGraph:
    with open(_CONF_PATH, 'r') as stream:
        conf = yaml.safe_load(stream)

    def __init__(self):

        """ pd path """
        self.pd_group = defaultdict(list)
        self.pd_group_cost = defaultdict(list)
        self.pd_group_latest_departure_time = defaultdict(list)

        """ pt path """
        self.pt_group = defaultdict(list)
        self.pt_group_latest_departure_time = defaultdict(list)

        """ td path"""
        self.td_group = defaultdict(list)
        self.td_group_latest_departure_time = defaultdict(list)

        self.order_ids = None
        self.order_pre_time = None
        self.order_delivery_time = None
        self.order_pickup_location = None
        self.order_delivery_location = None
        self.transfer_location = None
        self.transfer_tree = None
        self.pt_distance_matrix = None
        self.dt_distance_matrix = None

    def computer_travel_time(self, location_a, location_b):
        return haversine(location_a[1], location_a[0], location_b[1], location_b[0]) / float(self.conf['COURIER_SPD'])

    def is_sequence_feasible(self, seq):
        current_time = 0
        current_location = None
        group_size = len(seq) // 2
        have_seen_list = []
        time_gap = []

        for order in seq:

            order_location = self.order_pickup_location[order] if order not in have_seen_list else \
                self.order_delivery_location[order]

            if current_location is None:
                travel_time = 0
            else:
                travel_time = self.computer_travel_time(current_location, order_location)

            arrival_time = current_time + travel_time

            if order not in have_seen_list:
                current_time = max(self.order_pre_time[order], arrival_time)
                current_location = self.order_pickup_location[order]
                have_seen_list.append(order)
            else:
                if arrival_time > self.order_delivery_time[order]:
                    return None
                time_gap.append(self.order_delivery_time[order] - arrival_time)
                current_time = arrival_time
                current_location = self.order_delivery_location[order]

        self.pd_group[group_size].append(seq)
        self.pd_group_cost[group_size].append(current_time - self.order_pre_time[seq[0]])

        self.pd_group_latest_departure_time[group_size].append(self.order_pre_time[seq[0]] + np.min(time_gap))

    def _create_1_size_group(self):
        self.pd_group[1] = [[i, i] for i in self.order_ids]
        self.pd_group_cost[1] = [
            self.computer_travel_time(self.order_pickup_location[i], self.order_delivery_location[i])
            for i in self.order_ids]
        self.pd_group_latest_departure_time[1] = [self.order_delivery_time[i] - self.pd_group_cost[1][i] for i in
                                                  self.order_ids]

    def _create_2_size_group(self):
        combin_2 = itertools.permutations(self.order_ids, 2)
        for combin in combin_2:
            d_sequences = [[combin[0], combin[1]], [combin[1], combin[0]]]
            for d in d_sequences:
                pd_path = [combin[0], combin[1]] + d
                self.is_sequence_feasible(pd_path)

    def _filter_group(self, g_size):
        group_np = np.array(self.pd_group[g_size])
        group_cost_np = np.array(self.pd_group_cost[g_size])
        group_latest_departure_np = np.array(self.pd_group_latest_departure_time[g_size])

        cost_sort_idx = np.argsort(group_cost_np)
        sorted_group_np = group_np[cost_sort_idx]
        sorted_group_cost_np = group_cost_np[cost_sort_idx]
        sorted_group_latest_departure_np = group_latest_departure_np[cost_sort_idx]

        self.pd_group[g_size] = sorted_group_np.tolist()[:int(self.conf["GROUP_EXTEND_TRUNCATE"])]
        self.pd_group_cost[g_size] = sorted_group_cost_np.tolist()[:int(self.conf["GROUP_EXTEND_TRUNCATE"])]
        self.pd_group_latest_departure_time[g_size] = sorted_group_latest_departure_np.tolist()[
                                                      :int(self.conf["GROUP_EXTEND_TRUNCATE"])]

    def _best_insert(self, seq, new_order):

        seq = deepcopy(seq)

        have_seen_list = []
        delta_list = []
        for p_i in range(len(seq) - 1):
            s_n, e_n = seq[p_i], seq[p_i + 1]
            if s_n in have_seen_list:
                s_n_location = self.order_delivery_location[s_n]
            else:
                s_n_location = self.order_pickup_location[s_n]
            have_seen_list.append(s_n)
            if e_n in have_seen_list:
                # s_n and e_n are both d
                s_e_location = self.order_delivery_location[e_n]
            else:
                s_e_location = self.order_pickup_location[e_n]

            original_distance = self.computer_travel_time(s_n_location, s_e_location)
            if new_order not in seq:
                delta_distance = self.computer_travel_time(s_e_location, self.order_pickup_location[
                    new_order]) + self.computer_travel_time(self.order_pickup_location[new_order],
                                                            s_e_location) - original_distance
            else:
                if new_order in have_seen_list:
                    delta_distance = self.computer_travel_time(s_e_location, self.order_delivery_location[
                        new_order]) + self.computer_travel_time(self.order_delivery_location[new_order],
                                                                s_e_location) - original_distance
                else:
                    delta_distance = 9999
            delta_list.append(delta_distance)
        if new_order not in seq:
            delta_list.append(
                self.computer_travel_time(self.order_delivery_location[seq[-1]], self.order_pickup_location[new_order])
            )
        else:
            delta_list.append(
                self.computer_travel_time(self.order_delivery_location[seq[-1]],
                                          self.order_delivery_location[new_order])
            )

        seq.insert(np.argmin(delta_list) + 1, new_order)
        return seq

    def _expend_group(self):
        for g_size in range(3, int(self.conf['MAX_GROUP_SIZE']) + 1):
            # print(self.group_cost[g_size - 1])
            self._filter_group(g_size - 1)
            # print(self.group_cost[g_size - 1])
            for seq in self.pd_group[g_size - 1]:
                for new_order in self.order_ids:
                    if new_order in set(seq):
                        continue
                    else:
                        new_seq = self._best_insert(seq, new_order)
                        new_seq = self._best_insert(new_seq, new_order)
                        self.is_sequence_feasible(new_seq)

    def _find_best_transfer(self, orders):
        order_center = (np.mean(self.order_pickup_location[list(orders)], axis=-2) + np.mean(
            self.order_delivery_location[list(orders)], axis=-2)) / 2
        _, best_transfer = self.transfer_tree.query(order_center, k=1)

        return best_transfer

    @staticmethod
    def _calculate_total_distance(coords):
        """
        Calculate the sum of pairwise distances among a set of coordinates.
        """
        total_dist = 0
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                dist = np.linalg.norm(coords[i] - coords[j])
                total_dist += dist
        return total_dist

    def _log_half_path(self, clusters, pick_up):
        for cluster in clusters[:self.conf["GROUP_EXTEND_TRUNCATE"]]:
            best_transfer = self._find_best_transfer(cluster['indices'])
            if pick_up:
                complete_path = list(cluster['indices']) + [len(self.order_ids) + best_transfer]
                dis_mat = self.pt_distance_matrix[complete_path][:, complete_path]
                start_idx = np.argmin(self.order_pre_time[list(cluster['indices'])])
                end_idx = len(complete_path) - 1
            else:
                complete_path = [len(self.order_ids) + best_transfer] + list(cluster['indices'])
                dis_mat = self.dt_distance_matrix[complete_path][:, complete_path]
                start_idx = 0
                end_idx = np.argmax(self.order_delivery_time[list(cluster['indices'])])

            path = christofides_open_tsp(dis_mat, start_idx, end_idx)
            sp = np.array(complete_path)[path]

            if np.argmax(path) not in [0, len(complete_path) - 1]:
                continue
            self._is_valid_half_path(sp, pick_up)

    def _is_valid_half_path(self, sp, pick_up):
        if pick_up:
            orders = sp[:-1]

            order_pickup_time = self.order_pre_time[orders]
            order_f_time = np.min(self.order_delivery_time[orders])

            departure_time = order_pickup_time[0]

            for o_idx in range(len(orders) - 1):
                travel_time = self.dt_distance_matrix[orders[o_idx], orders[o_idx + 1]]
                departure_time = np.max([travel_time + departure_time, order_pickup_time[o_idx + 1]])

            arrival_transfer_time = departure_time + self.dt_distance_matrix[orders[-1], sp[-1]]

            if arrival_transfer_time + int(self.conf['TRANSFER_BUFFER']) > order_f_time:
                return None

            else:
                self.pt_group[len(orders)].append(sp)
                self.pt_group_latest_departure_time[len(orders)].append(
                    order_pickup_time[0] + (order_f_time - arrival_transfer_time - int(self.conf["TRANSFER_BUFFER"])))
        else:
            time_gap = []
            orders = sp[1:]
            order_delivery_time = [0] + list(self.order_delivery_time[orders])
            order_s_time = np.max(self.order_pre_time[orders])

            departure_time = order_s_time + int(self.conf["TRANSFER_BUFFER"])

            for sp_idx in range(len(sp) - 1):
                travel_time = self.dt_distance_matrix[sp[sp_idx], sp[sp_idx + 1]]
                departure_time = departure_time + travel_time
                if departure_time > order_delivery_time[sp_idx + 1]:
                    return None
                time_gap.append(order_delivery_time[sp_idx + 1] - departure_time)

            self.td_group[len(orders)].append(sp)
            self.td_group_latest_departure_time[len(orders)].append(
                order_s_time + int(self.conf["TRANSFER_BUFFER"]) + np.min(time_gap))

    def _create_half_path(self, pickup=True):
        n_requests = self.order_ids[-1]
        # Build KDTree for efficient nearest neighbor search among origins
        if pickup:
            origin_tree = KDTree(self.order_pickup_location)
        else:
            origin_tree = KDTree(self.order_delivery_location)

        # Initial clusters of size 2
        initial_pairs = []
        visited_pairs = set()

        for i in range(n_requests):
            # Find the nearest neighbor for each request (excluding itself)
            if pickup:
                distances, indices = origin_tree.query(self.order_pickup_location[i], k=2)
            else:
                distances, indices = origin_tree.query(self.order_delivery_location[i], k=2)
            if len(indices) < 2:
                continue  # Not enough neighbors
            neighbor_index = indices[1]  # indices[0] is the point itself
            pair = tuple(sorted((i, neighbor_index)))
            if pair in visited_pairs:
                continue
            visited_pairs.add(pair)

            # Calculate distances
            origin_coords = self.order_pickup_location[list(pair)]
            dest_coords = self.order_delivery_location[list(pair)]
            origin_dist = self._calculate_total_distance(origin_coords)
            dest_dist = self._calculate_total_distance(dest_coords)

            initial_pairs.append({
                'indices': pair,
                'origin_dist': origin_dist,
                'dest_dist': dest_dist,
                'size': 2
            })

        clusters = initial_pairs
        if pickup:
            clusters.sort(key=lambda x: (x['origin_dist'] - x['dest_dist']))
        else:
            clusters.sort(key=lambda x: (x['dest_dist'] - x['origin_dist']))

        self._log_half_path(clusters, pickup)

        # Now extend clusters incrementally up to size k
        for cluster_size in range(3, int(self.conf['MAX_GROUP_SIZE']) + 1):
            new_clusters = []
            visited_clusters = set()
            for cluster in clusters[:int(self.conf["GROUP_EXTEND_TRUNCATE"])]:
                cluster_indices = cluster['indices']
                # Find candidate requests to add
                # We'll consider requests not already in the cluster and close to cluster origins
                # For simplicity, we can consider all requests not in the cluster
                # For efficiency, consider nearby requests only
                # Compute the centroid of the cluster origins

                if pickup:
                    cluster_origin_coords = self.order_pickup_location[list(cluster_indices)]
                else:
                    cluster_origin_coords = self.order_delivery_location[list(cluster_indices)]

                cluster_centroid = np.mean(cluster_origin_coords, axis=0)
                # Find nearby candidates
                candidate_distances, candidate_indices = origin_tree.query(
                    cluster_centroid, k=min(int(self.conf['KNN_NEIGHBOR']), n_requests)
                )

                # Convert to a list if k=1
                if np.isscalar(candidate_indices):
                    candidate_indices = [candidate_indices]
                # Filter out indices already in the cluster
                candidate_indices = [idx for idx in candidate_indices if idx not in cluster_indices]
                for candidate_idx in candidate_indices:
                    new_cluster_indices = tuple(sorted(cluster_indices + (candidate_idx,)))
                    if new_cluster_indices in visited_clusters:
                        continue
                    visited_clusters.add(new_cluster_indices)
                    # Calculate new distances
                    new_origin_coords = self.order_pickup_location[list(new_cluster_indices)]
                    new_dest_coords = self.order_delivery_location[list(new_cluster_indices)]
                    new_origin_dist = self._calculate_total_distance(new_origin_coords)
                    new_dest_dist = self._calculate_total_distance(new_dest_coords)
                    # Create new cluster
                    new_cluster = {
                        'indices': new_cluster_indices,
                        'origin_dist': new_origin_dist,
                        'dest_dist': new_dest_dist,
                        'size': cluster_size
                    }
                    new_clusters.append(new_cluster)
                    # For demonstration, break after finding one candidate
                    # Remove the break statement to consider all candidates
                    # break
            # Update clusters
            clusters = new_clusters
            if pickup:
                clusters.sort(key=lambda x: (x['origin_dist'] - x['dest_dist']))
            else:
                clusters.sort(key=lambda x: (x['dest_dist'] - x['origin_dist']))

            self._log_half_path(clusters, pickup)

    def _create_distance_matrix(self):
        total_num = len(self.order_ids) + len(self.transfer_location)
        self.pt_distance_matrix = np.zeros(shape=(total_num, total_num))
        self.dt_distance_matrix = np.zeros(shape=(total_num, total_num))

        """ create distance matrix Ot and Dt """
        for i in range(total_num):
            for j in range(i, total_num):
                i_flag, j_flag = False, False
                if i >= len(self.order_ids):
                    ki = i - len(self.order_ids)
                    i_flag = True
                else:
                    ki = i
                if j >= len(self.order_ids):
                    kj = j - len(self.order_ids)
                    j_flag = True
                else:
                    kj = j

                location_ip = self.transfer_location[ki] if i_flag else self.order_pickup_location[ki]
                location_id = self.transfer_location[ki] if i_flag else self.order_delivery_location[ki]

                location_jp = self.transfer_location[kj] if j_flag else self.order_pickup_location[kj]
                location_jd = self.transfer_location[kj] if j_flag else self.order_delivery_location[kj]

                self.pt_distance_matrix[i, j] = self.computer_travel_time(location_ip, location_jp)
                self.dt_distance_matrix[i, j] = self.computer_travel_time(location_id, location_jd)

                self.pt_distance_matrix[j, i] = self.pt_distance_matrix[i, j]
                self.dt_distance_matrix[j, i] = self.dt_distance_matrix[i, j]

    def create(self, epoch_info: OrderDelivery):
        self.order_ids = np.arange(epoch_info.num_orders)
        self.order_pre_time = epoch_info.order_pickup_time
        self.order_delivery_time = epoch_info.order_delivery_time
        self.order_pickup_location = epoch_info.order_pickup_location
        self.order_delivery_location = epoch_info.order_delivery_location
        self.transfer_location = epoch_info.transfer_location
        self.transfer_tree = KDTree(self.transfer_location)

        self._create_distance_matrix()

        # for pd
        self._create_1_size_group()
        self._create_2_size_group()
        self._expend_group()
        self._filter_group(int(self.conf["MAX_GROUP_SIZE"]))

        # for pt or td
        self._create_half_path(pickup=True)
        self._create_half_path(pickup=False)


