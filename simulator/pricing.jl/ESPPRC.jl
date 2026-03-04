# Main ESPPRC function
function solveESPPRC(org_pg::ESPPRC_Instance; method="monodirectional", DSSR=false,max_int=100)
    best_label, best_cost = monodirectional(org_pg; DSSR=DSSR,max_neg_routes=max_int)
    return best_label, best_cost
end