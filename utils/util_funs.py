import math
import networkx as nx
from typing import List, Tuple

def haversine(lat1, lon1, lat2, lon2, radius=6371):
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    d = radius * c
    return d


def christofides_open_tsp(distance_matrix, start, end):
    """
    Solve the Open TSP using a modified Christofides' algorithm.

    Parameters:
    - distance_matrix: 2D numpy array representing distances between nodes.
    - start: Index of the start node.
    - end: Index of the end node.

    Returns:
    - List of node indices representing the tour from start to end.
    """

    n = len(distance_matrix)
    G = nx.complete_graph(n)

    # Assign weights to the edges
    for i in G.nodes:
        for j in G.nodes:
            if i != j:
                G[i][j]['weight'] = distance_matrix[i][j]

    # Step 1: Compute the Minimum Spanning Tree (MST)
    mst = nx.minimum_spanning_tree(G, weight='weight')

    # Step 2: Find nodes with odd degree in MST
    odd_degree_nodes = [v for v in mst.nodes() if mst.degree(v) % 2 == 1]

    # For Open TSP, we have to ensure that start and end have odd degrees
    # and all other nodes have even degrees.
    # If start and end are different and both have even degree in MST,
    # add them to the list to make their degrees odd.
    # If one is odd and the other is even, add the even one.
    # If both are odd, do nothing.
    current_odd = set(odd_degree_nodes)
    if start in current_odd:
        current_odd.remove(start)
    else:
        current_odd.add(start)

    if end in current_odd:
        current_odd.remove(end)
    else:
        current_odd.add(end)

    odd_degree_nodes = list(current_odd)

    # Step 3: Find minimum weight perfect matching among the odd degree nodes
    # Create a subgraph for matching
    matching_subgraph = G.subgraph(odd_degree_nodes)

    # Compute the minimum weight matching
    # 'maxcardinality=True' ensures maximum number of matched edges
    matching = nx.algorithms.matching.min_weight_matching(matching_subgraph, weight='weight')

    # Step 4: Combine the edges of the MST and the matching
    multigraph = nx.MultiGraph()
    multigraph.add_edges_from(mst.edges(data=True))
    multigraph.add_edges_from(((u, v, G[u][v]) for u, v in matching))

    # Step 5: Find an Eulerian path from start to end
    # Since we adjusted the degrees, such a path should exist
    eulerian_path = list(nx.eulerian_path(multigraph, source=start))

    # Step 6: Shortcut the Eulerian path to obtain a Hamiltonian path
    visited = set()
    path = []
    for u, v in eulerian_path:
        if u not in visited:
            path.append(u)
            visited.add(u)
    # Add the end node
    if end not in visited:
        path.append(end)

    return path


def is_point_in_polygon(point, polygon) -> bool:
    x, y = point
    n = len(polygon)
    inside = False
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if min(p1y, p2y) < y <= max(p1y, p2y) and x <= max(p1x, p2x):
            if p1y != p2y:
                xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
            if p1x == p2x or x <= xinters:
                inside = not inside
        p1x, p1y = p2x, p2y

    return inside



if __name__ == '__main__':
    polygon_points = [(0, 0), (5, 0), (5, 5), (0, 5)]
    test_point = (3, 3)
    print(is_point_in_polygon(test_point, polygon_points))  # 输出 True