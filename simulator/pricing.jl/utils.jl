function save_forward_star(pg::ESPPRC_Instance; sorted=true)
    n_nodes = length(pg.service_time)
    return save_forward_star(n_nodes, pg.cost; sorted=sorted)
end

function save_forward_star(n_nodes::Int, destination::Int, cost::Matrix{Float64}; sorted=true)
    forward_star = Vector{Vector{Int}}(undef, n_nodes)
    for v_i in 1:n_nodes
        if v_i == destination
            forward_star[v_i] = Int[]
        else
            fs = findall(x -> x < Inf, cost[v_i, :])
            if sorted
                sort!(fs, by= x->cost[v_i, x])
            end
            forward_star[v_i] = fs
        end
    end
    return forward_star
end

function save_forward_star!(pg::ESPPRC_Instance; sorted=true)
    n_nodes = length(pg.service_time)

    for v_i in 1:n_nodes
        if v_i == pg.destination
            pg.forward_star[v_i] = Int[]
        else
            fs = findall(x -> x > -Inf, pg.cost[v_i, :])
            if sorted
                sort!(fs, by= x->pg.cost[v_i, x],rev=true)
            end
            pg.forward_star[v_i] = fs
        end
    end
end

function graph_reduction!(pg::ESPPRC_Instance)
    n_nodes = length(pg.early_time)
    os = [i for i in 1:pg.origins]

    OD = vcat(os,[pg.destination])

    for o in 1:pg.origins
        pg.cost[o, pg.destination] = -Inf
    end

    for j in 1:n_nodes
        pg.cost[j, j] = -Inf
        pg.cost[pg.destination, j] = -Inf
        for i in 1:n_nodes
            if i != j && !in(i, OD) && !in(j, OD)
                if pg.early_time[i] + pg.service_time[i] + pg.time[i, j] > pg.late_time[j]
                    pg.cost[i, j] = -Inf
                end
            end
            if in(i,os) && in(j,os)
                pg.cost[i,j] = -Inf
            end
        end
    end
    # Inclusion of updating fs leads to increased iterations. Don't know why.
    # save_forward_star!(pg)
    # save_reverse_star!(pg)
end


function forward_reach(λ_i::Label, v_i::Int, v_j::Int, pg::ESPPRC_Instance)
    if v_i == pg.destination
        return false, NaN,  NaN
    end

    # Can't go back to origin
    if v_j <= pg.origins
        return false,NaN, NaN
    end

    # Check time
    arrival_time = max(λ_i.time + pg.service_time[v_i] + pg.time[v_i, v_j] , pg.early_time[v_j] )
    if arrival_time > pg.late_time[v_j]
        return false, NaN,  NaN
    end

    # Check capacity
    new_load = λ_i.load + pg.load[v_i, v_j]
    if new_load > pg.capacity
        return false, NaN,  NaN
    end

    # Check pickup and dropoff sequence
    if v_j > pg.orders + pg.origins && !in(v_j - pg.orders, λ_i.path) && v_j != pg.destination
        return false,NaN, NaN
    end

    return true, arrival_time, new_load
end

function find_best_label!(labels::Vector{Label})
    if isempty(labels)
        return Label(0.0, 0.0, [0], Inf, [1])
    else
        sort!(labels, by=x->x.cost,rev=true)
        best_label = labels[1]
        return best_label
    end
end
