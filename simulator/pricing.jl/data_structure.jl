mutable struct Label
    time        ::Float64
    load        ::Float64
    flag        ::Vector{Int} # to log where can go
    cost        ::Float64
    path        ::Vector{Int}

    function Label(time::Float64, load::Float64, flag::Vector{Int}, cost::Float64, path::Vector{Int})
        time = round(time, digits=4)
        load = round(load, digits=4)
        cost = round(cost, digits=4)
        new(time, load, flag, cost, path)
    end
end

mutable struct ESPPRC_Instance
    origins     :: Int
    orders      :: Int
    destination :: Int
    capacity    :: Float64
    cost        :: Matrix{Float64}
    time        :: Matrix{Float64}
    load        :: Matrix{Float64}
    early_time  :: Vector{Float64}
    late_time   :: Vector{Float64}
    service_time:: Vector{Float64}
    order_dual :: Vector{Float64}
    vehicle_dual :: Vector{Float64}
    critical_nodes  :: Set{Int}
    forward_star    :: Vector{Vector{Int}}
end

function ESPPRC_Instance(origins, orders, capacity, cost, time, load_on_node, early_time, late_time, service_time, o_dual,v_dual)
    n_nodes = length(service_time)
    destination = origins + 2*orders +1
    critical_nodes = Set(1:n_nodes)
    fs = Vector{Vector{Int}}(undef,n_nodes)
    load = zeros(n_nodes, n_nodes)
    for i in 1:n_nodes, j in 1:n_nodes
        load[i, j] = load_on_node[j]
    end
    return ESPPRC_Instance(origins,orders,destination,capacity,cost,time,load,early_time,late_time,service_time,o_dual,v_dual,critical_nodes,fs)
end