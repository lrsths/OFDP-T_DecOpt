class JlPathGenerator(object):
    def __init__(self, julia_solver):
        self.julia_solver = julia_solver
        self.max_int = 10

    def solve(self, origins, orders, capacity, cost, time, load, early_time, late_time, service_time, o_dual, v_dual):

        pg = self.julia_solver.ESPPRC_Instance(origins, orders, capacity, cost.tolist(), time.tolist(), load,
                                               early_time, late_time, service_time, o_dual, v_dual)

        res = self.julia_solver.solveESPPRC(pg, method="monodirectional", DSSR=False, max_int=self.max_int)

        return res
