from dataclasses import dataclass
import numpy as np
from RL_food_delivery.utils.util_funs import haversine
from sklearn.cluster import KMeans


@dataclass(frozen=True)
class OrderDelivery:
    num_orders: int
    num_couriers_rl: int
    num_couriers_or: int
    num_transfer: int

    rl_courier_location: np.ndarray  # [courier, (lng, lat)]
    or_courier_location: np.ndarray
    rl_courier_grid: np.ndarray
    or_courier_grid: np.ndarray

    order_pickup_location: np.ndarray  # [order, (lng, lat)]
    order_delivery_location: np.ndarray  # [order, (lng, lat)]
    transfer_location: np.ndarray  # [transfer, (lng, lat)]

    order_pickup_grid: np.ndarray  # [order, grid]
    order_delivery_grid: np.ndarray  # [order, grid]
    transfer_grid: np.ndarray  # [transfer, grid]

    order_pickup_time: np.ndarray  # [order]
    order_delivery_time: np.ndarray  # [order]

    rl_courier_available_time: np.ndarray
    or_courier_available_time: np.ndarray

    total_grid: int


class DataPre(object):
    GRID_LENGTH = 1  # KM

    def __init__(self, od_pd, num_couriers_rl, num_couriers_or,
                 num_orders, num_transfer, transfer_location=None,
                 rl_courier_available_time=None, or_courier_available_time=None):

        self.od_pd = od_pd
        self.num_couriers_rl = num_couriers_rl
        self.num_couriers_or = num_couriers_or

        self.num_orders = num_orders
        self.num_transfer = num_transfer
        self.transfer_location = transfer_location

        self.rl_courier_available_time = rl_courier_available_time
        self.or_courier_available_time = or_courier_available_time

        self.use_kmeans = False

        assert num_couriers_rl + num_couriers_or <= num_orders, "num_couriers should be less than num_orders"
        if self.num_transfer > 1:
            if transfer_location is None:
                # we will use K-means to create transfer node
                self.use_kmeans = True

        if rl_courier_available_time is not None:
            assert len(rl_courier_available_time) == num_couriers_rl
        if or_courier_available_time is not None:
            assert len(or_courier_available_time) == num_couriers_or

        for i in ['sender_lng', 'sender_lat', 'recipient_lng', 'recipient_lat', 'grab_lng', 'grab_lat']:
            self.od_pd[i] = self.od_pd[i] / 1e6

        box_lower = 45.80
        box_upper = 45.95
        box_left = 174.50
        box_right = 174.65

        # data cleaning
        self.od_pd = self.od_pd[self.od_pd['estimate_meal_prepare_time'] > 0]
        self.od_pd = self.od_pd[self.od_pd['estimate_arrived_time'] > 0]

        self.od_pd = self.od_pd[self.od_pd['sender_lng'] > box_left]
        self.od_pd = self.od_pd[self.od_pd['recipient_lng'] > box_left]
        self.od_pd = self.od_pd[self.od_pd['grab_lng'] > box_left]

        self.od_pd = self.od_pd[self.od_pd['sender_lng'] < box_right]
        self.od_pd = self.od_pd[self.od_pd['recipient_lng'] < box_right]
        self.od_pd = self.od_pd[self.od_pd['grab_lng'] < box_right]

        self.od_pd = self.od_pd[self.od_pd['sender_lat'] > box_lower]
        self.od_pd = self.od_pd[self.od_pd['recipient_lat'] > box_lower]
        self.od_pd = self.od_pd[self.od_pd['grab_lat'] > box_lower]

        self.od_pd = self.od_pd[self.od_pd['sender_lat'] < box_upper]
        self.od_pd = self.od_pd[self.od_pd['recipient_lat'] < box_upper]
        self.od_pd = self.od_pd[self.od_pd['grab_lat'] < box_upper]

        self.od_pd['estimate_meal_prepare_time'] = (self.od_pd['estimate_meal_prepare_time'] - self.od_pd[
            'platform_order_time']) / 60
        self.od_pd['estimate_arrived_time'] = (self.od_pd['estimate_arrived_time'] - self.od_pd[
            'platform_order_time']) / 60

        self.od_pd = self.od_pd[self.od_pd['estimate_meal_prepare_time'] < 30]
        self.od_pd = self.od_pd[self.od_pd['estimate_meal_prepare_time'] < self.od_pd['estimate_arrived_time']]
        self.od_pd = self.od_pd[self.od_pd['estimate_meal_prepare_time'] > self.od_pd['estimate_arrived_time'] - 60]

        # for check
        print(rf'There are {len(self.od_pd)} total orders left.')

        if self.rl_courier_available_time is None:
            self.rl_courier_available_time = np.array([0.0 for _ in range(self.num_couriers_rl)])

        if self.or_courier_available_time is None:
            self.or_courier_available_time = np.array([0.0 for _ in range(self.num_couriers_or)])

        # grid processing
        min_lng = np.min(self.od_pd[['sender_lng', 'recipient_lng', 'grab_lng']].min())
        max_lng = np.max(self.od_pd[['sender_lng', 'recipient_lng', 'grab_lng']].max())

        min_lat = np.min(self.od_pd[['sender_lat', 'recipient_lat', 'grab_lat']].min())
        max_lat = np.max(self.od_pd[['sender_lat', 'recipient_lat', 'grab_lat']].max())

        lng_grid_num = int(haversine(min_lat, min_lng, min_lat, max_lng) / self.GRID_LENGTH) + 1
        lat_grid_num = int(haversine(min_lat, min_lng, max_lat, min_lng) / self.GRID_LENGTH) + 1

        delta_lng = (max_lng - min_lng) / lng_grid_num
        delta_lat = (max_lat - min_lat) / lat_grid_num

        for i in ['sender_lng', 'sender_lat', 'recipient_lng', 'recipient_lat', 'grab_lng', 'grab_lat']:
            if i.endswith('_lng'):
                self.od_pd[str(i) + '_grid'] = self.od_pd[i].apply(lambda x: int((x - min_lng) / delta_lng))
            if i.endswith('_lat'):
                self.od_pd[str(i) + '_grid'] = self.od_pd[i].apply(lambda x: int((x - min_lat) / delta_lat))

        for i in ['sender', 'recipient', 'grab']:
            self.od_pd[str(i) + '_grid'] = self.od_pd[str(i) + '_lng_grid'] * self.od_pd[str(i) + '_lat_grid']

        all_used_grid = [self.od_pd['sender_grid'].values.tolist()] + [self.od_pd['recipient_grid'].values.tolist()] + [
            self.od_pd['grab_grid'].values.tolist()]
        all_used_grid = np.unique(all_used_grid)
        transfer_grid_dict = dict(zip(all_used_grid, np.arange(len(all_used_grid))))
        self.total_grid = len(all_used_grid)
        for i in ['sender', 'recipient', 'grab']:
            self.od_pd[str(i) + '_grid_t'] = self.od_pd[str(i) + '_grid'].apply(lambda x: transfer_grid_dict[x])

        # create transfer node
        if self.transfer_location is None:
            if self.use_kmeans:
                p_location = [[x, y] for x, y in zip(self.od_pd['sender_lng'], self.od_pd['sender_lat'])]
                d_location = [[x, y] for x, y in zip(self.od_pd['recipient_lng'], self.od_pd['recipient_lat'])]
                all_loc = np.concatenate((p_location, d_location), axis=0)

                kmeans = KMeans(n_clusters=self.num_transfer, random_state=42)
                kmeans.fit(all_loc)

                self.transfer_location = kmeans.cluster_centers_
            else:
                self.transfer_location = np.array(
                    [(np.mean(self.od_pd['sender_lng']), np.mean(self.od_pd['sender_lat']))])

        self.transfer_grid = []
        for transfer in self.transfer_location:
            self.transfer_grid.append(transfer_grid_dict[
                                          int((transfer[0] - min_lng) / delta_lng) * int(
                                              (transfer[1] - min_lat) / delta_lat)])
        self.transfer_grid = np.array(self.transfer_grid)

        # for test

        # od_dis = []
        # for iter_idx, iter_row in self.od_pd.iterrows():
        #     od_dis.append(haversine(iter_row['sender_lat'], iter_row['sender_lng'], iter_row['recipient_lat'],
        #                             iter_row['recipient_lng']) / 0.416)
        # import matplotlib.pyplot as plt
        # plt.scatter(all_loc[:, 0], all_loc[:, 1], s=1, alpha=0.01)
        # plt.scatter(self.transfer_location[:, 0], self.transfer_location[:, 1], s=20, c='red')
        # plt.tight_layout()
        # plt.show()
        # raise SystemError

    def pre_process(self):
        game_od_pd = self.od_pd.sample(n=self.num_orders)

        rl_courier_location = np.array([(lng, lat) for (lng, lat) in
                                        zip(game_od_pd['grab_lng'].values, game_od_pd['grab_lat'].values)])[
                              :self.num_couriers_rl]
        or_courier_location = np.array([(lng, lat) for (lng, lat) in
                                        zip(game_od_pd['grab_lng'].values, game_od_pd['grab_lat'].values)])[
                              self.num_couriers_rl:self.num_couriers_rl + self.num_couriers_or]

        rl_courier_grid = np.array([grid_id for grid_id in game_od_pd['grab_grid_t'].values][:self.num_couriers_rl])
        or_courier_grid = np.array([grid_id for grid_id in game_od_pd['grab_grid_t'].values][
                                   self.num_couriers_rl:self.num_couriers_rl + self.num_couriers_or])

        order_pickup_location = np.array([(lng, lat) for (lng, lat) in
                                          zip(game_od_pd['sender_lng'].values, game_od_pd['sender_lat'].values)])
        order_pickup_grid = np.array([grid for grid in game_od_pd['sender_grid_t'].values])

        order_delivery_location = np.array([(lng, lat) for (lng, lat) in
                                            zip(game_od_pd['recipient_lng'].values,
                                                game_od_pd['recipient_lat'].values)])
        order_delivery_grid = np.array([grid for grid in game_od_pd['recipient_grid_t'].values])

        order_pickup_time = game_od_pd['estimate_meal_prepare_time'].values
        order_pickup_time = np.zeros_like(order_pickup_time)


        order_delivery_time = game_od_pd['estimate_arrived_time'].values

        return OrderDelivery(num_orders=self.num_orders, num_couriers_rl=self.num_couriers_rl,
                             num_couriers_or=self.num_couriers_or, num_transfer=self.num_transfer,
                             rl_courier_location=rl_courier_location, or_courier_location=or_courier_location,
                             rl_courier_grid=rl_courier_grid, or_courier_grid=or_courier_grid,
                             order_pickup_location=order_pickup_location,
                             order_delivery_location=order_delivery_location, transfer_location=self.transfer_location,
                             order_pickup_grid=order_pickup_grid, order_delivery_grid=order_delivery_grid,
                             transfer_grid=self.transfer_grid, order_pickup_time=order_pickup_time,
                             order_delivery_time=order_delivery_time,
                             rl_courier_available_time=self.rl_courier_available_time,
                             or_courier_available_time=self.or_courier_available_time, total_grid=self.total_grid)


