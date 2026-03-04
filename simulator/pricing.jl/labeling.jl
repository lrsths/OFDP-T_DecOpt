function is_identical(label::Label, other_label::Label)
    if label.cost != other_label.cost
        return false
    elseif label.time != other_label.time
        return false
    elseif label.load != other_label.load
        return false
    else
        for i in 1:length(label.flag)
            if label.flag[i] != other_label.flag[i]
                return false
            end
        end
    end
    return true

end

function dominate(label::Label, other_label::Label, pg::ESPPRC_Instance)

    l_ser,l_sered = exam_path(label,pg)
    o_ser,o_sered = exam_path(other_label,pg)

    # Check if label dominates other_label
    if label.cost < other_label.cost # we use revenue here
        return false

    elseif label.time > other_label.time
        return false

    elseif !is_subset(l_ser,o_ser)
        return false

#     elseif l_sered != o_sered
#         return false
    end

    return true
end

function is_subset(a::Vector, b::Vector)
    return all( x-> x in b, a)
end

function exam_path(label::Label,pg::ESPPRC_Instance)
    ser,sered = [],[]
    for node in label.path
        if node > pg.origins && node <= pg.origins+pg.orders
            if in(node + pg.orders,label.path)
                push!(sered,node)
            else
                push!(ser,node)
            end
        end
    end
    return sort(ser),sort(sered)
end

function update_flag!(label::Label, pg::ESPPRC_Instance; direction="forward")
    if direction=="forward"

        v_j = label.path[end]
        label.flag[v_j] = 1 # you can't go to yourself node

        for v_k in successors(v_j, pg)
            if label.flag[v_k] == 0
                is_reachable, _, _ = forward_reach(label, v_j, v_k, pg)
                if !is_reachable
                    label.flag[v_k] = 1
                    if v_k != pg.destination && in(v_k-pg.orders,label.path)
                        return false
                    end
                end
            end
        end

    else
        # do nothing
    end
    return true
end

function EFF!(Λ::Vector{Vector{Label}}, label::Label, v_j::Int, pg::ESPPRC_Instance)
    is_updated = false
    n_nodes = length(pg.service_time)

    # Delete existing lables, if dominated by new candidate `label`.
    n = 1

    while n <= length(Λ[v_j]) # what if we have some Label already current at this v_j
        other_label = Λ[v_j][n]
        if dominate(label, other_label, pg) && !is_identical(label, other_label)
            # @show "label dominate other_label"
            deleteat!(Λ[v_j], n)
        else
            n += 1
        end
    end

    # add the new candidate `label` to the label set, if not dominated.
    is_non_dominated = true
    for n in 1:length(Λ[v_j])
        other_label = Λ[v_j][n]
        if dominate(other_label, label, pg) || is_identical(label, other_label)
            # @show "other_lable dominate label"
            is_non_dominated = false
            break
        end
    end
    if is_non_dominated
        push!(Λ[v_j], label)
        is_updated = true
    end

    return is_updated
end


function predecessors(v_i::Int, pg::ESPPRC_Instance)
    return pg.reverse_star[v_i]
end

function successors(v_i::Int, pg::ESPPRC_Instance)
    return pg.forward_star[v_i]
end

function forward_extend(λ_i::Label, v_i::Int, v_j::Int, pg::ESPPRC_Instance)
    is_reachable, new_time, new_load = forward_reach(λ_i, v_i, v_j, pg)

    if !is_reachable
        # λ_i.flag[v_j] = 1
        return nothing
    end
    if v_j <= pg.origins + pg.orders
        new_cost = λ_i.cost + pg.cost[v_i, v_j] - pg.order_dual[v_j-pg.origins] # we should add order duals here
    elseif v_j != pg.destination
        new_cost = λ_i.cost + pg.cost[v_i, v_j]
    else
        unsered_order,_=exam_path(λ_i,pg)

        if length(unsered_order) >0
            return nothing
        else
            new_cost = λ_i.cost + pg.cost[v_i, v_j]
        end
    end
    new_path = copy(λ_i.path)
    push!(new_path, v_j)

    global counter += 1
    label = Label(new_time, new_load, copy(λ_i.flag), new_cost, new_path)

    if v_j <= pg.orders + pg.origins # now you pickup order, you can dropoff it
        label.flag[v_j+pg.orders] = 0
    end
    vaild_label = update_flag!(label, pg, direction="forward") # but if your destination is unreachable then you become invaild
    if !vaild_label
        return nothing
    end

    if label.flag[end] == 1 && label.path[end] != pg.destination
        throw(InterruptException)
    end
    return label
end


function prepare_return_values!(labels::Vector{Label}, max_neg_routes::Int)
    if isempty(labels)
        return [-1],[-1]

    else
        best_label = find_best_label!(labels)

#         @show max_neg_routes

        path_res = []
        cost_res = []

        f_loop_count = 0
        for res_l in labels
            push!(path_res,res_l.path)
            append!(cost_res,res_l.cost)
            f_loop_count += 1
            if f_loop_count >= max_neg_routes
                return path_res,cost_res
            end
        end
        return path_res,cost_res
    end
end


function select_node!(set_E::Vector{Int}, pg::ESPPRC_Instance)
    if isempty(set_E)
        @error("The candidate set is empty.")
    else
        return set_E[1]
    end
end

function forward_search!(v_i::Int, Λ_fw::Vector{Vector{Label}}, set_E::Vector{Int}, neg_cost_routes::Vector{Label}, pg::ESPPRC_Instance)
    # v_i is the current node
    # Forward Extension

    for λ_i in Λ_fw[v_i] # enumrate all the label that current that the node, v_i

        for v_j in successors(v_i, pg)
            if λ_i.flag[v_j] == 0 || !in(v_j, pg.critical_nodes)
                label = forward_extend(λ_i, v_i, v_j, pg) # the new label object
                if !isnothing(label)
                    is_updated = EFF!(Λ_fw, label, v_j, pg)
                    if is_updated
                        global counter1 += 1
                        push!(set_E, v_j)
                    end
                    if v_j == pg.destination && label.cost > 0.0
                        push!(neg_cost_routes, label)
                    end
                end
            end
        end

    end
end

function find_cycle_nodes(path::Vector{Int}, n_nodes::Int)
    visit_count = zeros(Int, n_nodes)
    for i in path
        visit_count[i] += 1
    end
    cycle_nodes = findall(x->x>1, visit_count)
    return cycle_nodes
end

function hascycle(path::Vector{Int})
    visit_count = zeros(Int, maximum(path))
    for i in path
        visit_count[i] += 1
    end
    has_cycle = !isnothing(findfirst(x->x>1, visit_count))
    return has_cycle
end

function remove_labels_with_cycle!(Λ::Vector{Vector{Label}}, pg::ESPPRC_Instance)
    n_nodes = length(pg.service_time)
    for v_j in 1:n_nodes
        n = 1
        while n <= length(Λ[v_j])
            label = Λ[v_j][n]
            if hascycle(label.path)
                deleteat!(Λ[v_j], n)
            else
                n += 1
            end
        end
    end
end

function monodirectional(org_pg::ESPPRC_Instance; max_neg_routes::Int, DSSR=false)
    # Feillet, D., Dejax, P., Gendreau, M., Gueguen, C., 2004. An exact algorithm for the elementary shortest path problem with resource constraints: Application to some vehicle routing problems. Networks 44, 216–229. https://doi.org/10.1002/net.20033

    pg = deepcopy(org_pg)
    graph_reduction!(pg)
    save_forward_star!(pg)

    n_nodes = length(pg.early_time)
    set_N = 1:n_nodes

    if DSSR
        pg.critical_nodes = Set(Int[])
    else
        pg.critical_nodes = Set(set_N)
    end

    neg_cost_routes = Label[]
    final_labels = Label[]
    best_label = nothing
    has_cycle = true
    DSSR_iter = 1
    global counter = 0
    global counter1 = 0

    # Searchinc
    while has_cycle
        # Initial Label Set
        Λ_fw = Vector{Vector{Label}}(undef, n_nodes)
        for v_i in set_N
            Λ_fw[v_i] = Label[]
        end

        # Label at the origins
        for o in 1:pg.origins
            unreachable = zeros(Int, n_nodes)
            init_label = Label(pg.early_time[o], 0.0, unreachable, -pg.vehicle_dual[o], [o])
            update_flag!(init_label, pg, direction="forward")
            push!(Λ_fw[o], init_label)
        end
        # Inititial search nodes
        set_E = [i for i in 1:pg.origins]

        while !isempty(set_E)
            # @show set_E
            v_i = select_node!(set_E, pg) :: Int

            forward_search!(v_i, Λ_fw, set_E, neg_cost_routes, pg)

            if length(neg_cost_routes) >= max_neg_routes
                break
            end
            setdiff!(set_E, v_i)
        end

        best_label = find_best_label!(Λ_fw[pg.destination])
        cycle_nodes = find_cycle_nodes(best_label.path, n_nodes)

        # @show pg.critical_nodes
        # @show best_label
        # @show cycle_nodes

        if isempty(cycle_nodes)
            has_cycle = false
            final_labels = Λ_fw[pg.destination]

            # @show counter, counter1, counter2
#             @show "???"
#             @show length(final_labels)

            total_labels = 0
            for L in Λ_fw
                total_labels += length(L)
            end
            # @show total_labels
        else
            # @show cycle_nodes
            union!(pg.critical_nodes, cycle_nodes)
            DSSR_iter += 1
        end
    end
    # @show size(final_labels)

    if DSSR
        @show DSSR_iter
    end

    return prepare_return_values!(final_labels, max_neg_routes)

end

