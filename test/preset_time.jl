using OrdinaryDiffEqTsit5, DiffEqCallbacks, ForwardDiff, SparseArrays, StaticArrays, Test
import DiffEqBase
import SciMLBase: add_tstop!

function some_dynamics(u, p, t)
    du = zeros(length(u))
    for i in 1:length(u)
        for j in 1:length(u)
            du[i] += p[i, j] * u[j] * u[i]
        end
    end
    return du
end

p = rand(4, 4)
startp = copy(p)

u0 = zeros(length(p[1, :])) .+ 0.1
tspan = (0.0, 1.0)
prob = ODEProblem(some_dynamics, u0, tspan, p)
cb = PresetTimeCallback(0.5, integrator -> integrator.p .= rand(4, 4))
sol = solve(prob, Tsit5(), callback = cb)
@test 0.5 ∈ sol.t
@test p != startp

p = rand(4, 4)
startp = copy(p)

prob = ODEProblem(some_dynamics, u0, tspan, p)
cb = PresetTimeCallback([0.0, 0.3, 0.6], integrator -> integrator.p .= rand(4, 4))
integrator = init(prob, Tsit5(), callback = cb)
@test first_tstop(integrator) == 0.3
solve!(integrator)
sol = integrator.sol
@test 0.3 ∈ sol.t
@test 0.6 ∈ sol.t
@test p != startp

notcalled = true
prob = ODEProblem(some_dynamics, u0, tspan, p)
cb = PresetTimeCallback([1.2], integrator -> notcalled = false)
sol = solve(prob, Tsit5(), callback = cb)
@test notcalled

cb = PresetTimeCallback(
    [1.2], integrator -> begin
        global notcalled
        notcalled = false
    end, filter_tstops = false
)
sol = solve(prob, Tsit5(), callback = cb)
@test !notcalled

notcalled = true
prob = ODEProblem(some_dynamics, u0, (1.0, 0.0), p)
cb = PresetTimeCallback([-0.2], integrator -> notcalled = false)
sol = solve(prob, Tsit5(), callback = cb)
@test notcalled

cb = PresetTimeCallback(
    [-0.2], integrator -> begin
        global notcalled
        notcalled = false
    end, filter_tstops = false
)
sol = solve(prob, Tsit5(), callback = cb)
@test !notcalled

# Test indexes reset
# https://github.com/SciML/DifferentialEquations.jl/issues/1022

function mod(du, u, p, t)
    return du[1] = -p[1] * u[1]
end

p = [1.0]
u0 = [10.0]
tspan = (0.0, 72.0)

times1 = 0.0:24.0:tspan[2]
times2 = 24.0:24.0:tspan[2]
preset_affect!(integrator) = integrator.u[1] += 10.0
cb1 = PresetTimeCallback(times1, preset_affect!)
cb2 = PresetTimeCallback(times2, preset_affect!)

prob1 = ODEProblem(mod, u0, tspan, p, callback = cb1)
prob2 = ODEProblem(mod, u0, tspan, p)

sol1 = solve(prob1, Tsit5())
sol2 = solve(prob2, Tsit5(), callback = cb1)

@test sol1(0.0) == [10.0]
@test sol1(24.0 + eps(24.0)) ≈ [10.0]
@test sol1(48.0 + eps(48.0)) ≈ [10.0]
@test sol2(0.0) == [10.0]
@test sol2(24.0 + eps(24.0)) ≈ [10.0]
@test sol2(48.0 + eps(48.0)) ≈ [10.0]

_some_test_func(integrator) = derivative_discontinuity!(integrator, false)
@inferred PresetTimeCallback(
    collect(range(0, 10, 100)), _some_test_func, save_positions = (false, false)
)

# Callable tstops depending on the model parameters
# https://github.com/SciML/DiffEqCallbacks.jl/issues/178
decay_preset!(du, u, p, t) = (du[1] = -u[1])

hits = Float64[]
cb = PresetTimeCallback(integrator -> integrator.p, integrator -> push!(hits, integrator.t))
@inferred PresetTimeCallback(integrator -> integrator.p, integrator -> nothing)
prob = ODEProblem(decay_preset!, [1.0], (0.0, 1.0), [0.6, 0.3])
sol = solve(prob, Tsit5(), callback = cb)
@test hits == [0.3, 0.6]
@test 0.3 ∈ sol.t && 0.6 ∈ sol.t
@test prob.p == [0.6, 0.3]

# The same callback picks up new stops after a remake with updated parameters.
empty!(hits)
sol = solve(remake(prob; p = [0.75]), Tsit5(), callback = cb)
@test hits == [0.75]
@test 0.75 ∈ sol.t

# A callable may return a single time, and stops outside the interval are filtered.
empty!(hits)
cb_scalar = PresetTimeCallback(
    integrator -> integrator.p[1], integrator -> push!(hits, integrator.t)
)
solve(remake(prob; p = [0.4]), Tsit5(), callback = cb_scalar)
@test hits == [0.4]
empty!(hits)
solve(remake(prob; p = [1.2]), Tsit5(), callback = cb_scalar)
@test isempty(hits)

@test_throws ArgumentError PresetTimeCallback("0.5", integrator -> nothing)
cb_bad = PresetTimeCallback(integrator -> "0.5", integrator -> nothing)
@test_throws ArgumentError solve(prob, Tsit5(), callback = cb_bad)

# ForwardDiff through a parameter-dependent stop: u' = -u with u += 1 at
# t = p[1] gives u(1) = exp(-1) + exp(-(1 - p[1])).
function preset_fd_solve(pval)
    cb_fd = PresetTimeCallback(
        integrator -> integrator.p, integrator -> (integrator.u[1] += 1)
    )
    prob_fd = ODEProblem(decay_preset!, [1 + 0 * pval], (0 * pval, 1 + 0 * pval), [pval])
    sol_fd = solve(
        prob_fd, Tsit5(), callback = cb_fd, save_everystep = false,
        abstol = 1.0e-12, reltol = 1.0e-12
    )
    return sol_fd.u[end][1]
end
@test preset_fd_solve(0.4) ≈ exp(-1) + exp(-0.6) atol = 1.0e-8
@test ForwardDiff.derivative(preset_fd_solve, 0.4) ≈ exp(-0.6) atol = 1.0e-6

mutable struct PresetStopSink{S}
    tstops::Vector{Float64}
    tdir::Float64
    sol::S
    limit::Int
end

function add_tstop!(sink::PresetStopSink, t)
    length(sink.tstops) < sink.limit || error("too many registered stops")
    push!(sink.tstops, t)
    return nothing
end

preset_sink(stops, limit) =
    PresetStopSink(sizehint!(stops, limit), 1.0, (prob = (tspan = (0.0, 1.0),),), limit)

@testset "Aliased preset stops" begin
    prob = ODEProblem((u, p, t) -> zero(u), 1.0, (0.0, 1.0))
    source = i -> view(DiffEqBase.get_tstops_array(i), :)
    cb = PresetTimeCallback(source, identity; sort_inplace = true)
    integ = init(prob, Tsit5(); tstops = [0.25, 0.75], callback = cb)
    @test sort(DiffEqBase.get_tstops_array(integ)) == [0.25, 0.25, 0.75, 0.75, 1.0]

    sink = preset_sink([0.25, 0.75], 4)
    cb = PresetTimeCallback(
        i -> i.tstops, identity; sort_inplace = true,
        initialize = (c, u, t, i) -> nothing
    )
    cb.initialize(cb, 1.0, 0.0, sink)
    @test sink.tstops == [0.25, 0.75, 0.25, 0.75]
end

function check_preset_initializer_allocations()
    sink = preset_sink(Float64[], 2)
    cb = PresetTimeCallback(
        [-0.25, 0.0, 0.25, 0.75, 1.0, 1.25], identity;
        initialize = (c, u, t, i) -> nothing
    )
    cb.initialize(cb, 1.0, 0.0, sink)
    empty!(sink.tstops)
    @test (@allocated cb.initialize(cb, 1.0, 0.0, sink)) == 0
    return @test sink.tstops == [0.25, 0.75]
end

@testset "Preset initializer allocations" begin
    check_preset_initializer_allocations()
end

@testset "Sparse preset stops" begin
    prob = ODEProblem((u, p, t) -> zero(u), 0.0, (1.0, 2.0))
    for sort_inplace in (false, true)
        stops = sparsevec([3, 5, 8, 9], [1.75, 2.1, 1.25, 1.5], 10_000)
        cb = PresetTimeCallback(stops, identity; sort_inplace = sort_inplace)
        integ = init(prob, Tsit5(); callback = cb)
        @test sort(DiffEqBase.get_tstops_array(integ)) == [1.25, 1.5, 1.75, 2.0]

        cb_fn = PresetTimeCallback(_ -> copy(stops), identity; sort_inplace = sort_inplace)
        integ_fn = init(prob, Tsit5(); callback = cb_fn)
        @test sort(DiffEqBase.get_tstops_array(integ_fn)) == [1.25, 1.5, 1.75, 2.0]
    end

    function sparse_preset_init_time(n)
        stops = sparsevec([3, 5, 8, 9], [1.75, 2.1, 1.25, 1.5], n)
        cb = PresetTimeCallback(stops, identity)
        run() = init(prob, Tsit5(); callback = cb)
        @test sort(DiffEqBase.get_tstops_array(run())) == [1.25, 1.5, 1.75, 2.0]
        return minimum([@elapsed run() for _ in 1:5])
    end

    t_small = sparse_preset_init_time(10_000)
    t_large = sparse_preset_init_time(10_000_000)
    @test t_large <= 50 * max(t_small, 1.0e-5)

    # Also verify non-aliased Float32 view snapshot branch and slice-sized allocation.
    vals = Float32[0.5, 1.25, 1.75, 2.5]
    cb_view = PresetTimeCallback(view(vals, :), identity; sort_inplace = true)
    integ_view = init(prob, Tsit5(); callback = cb_view)
    @test sort(DiffEqBase.get_tstops_array(integ_view)) == [1.25, 1.75, 2.0]

    function check_view_snapshot_allocations()
        big_vals = Float32[i * 1.0f-6 for i in 1:1_000_000]
        sink = PresetStopSink(sizehint!(Float64[], 5), 1.0, (prob = (tspan = (0.0f0, 5.5f-6),),), 5)
        cb_big = PresetTimeCallback(
            view(big_vals, :), identity;
            sort_inplace = true, initialize = (c, u, t, i) -> nothing
        )
        cb_big.initialize(cb_big, 0.0f0, 0.0f0, sink)
        empty!(sink.tstops)
        allocs = @allocated cb_big.initialize(cb_big, 0.0f0, 0.0f0, sink)
        @test allocs < 1024
        return @test sink.tstops == Float64.(big_vals[1:5])
    end
    check_view_snapshot_allocations()
end

@testset "Binary-search filtering edge cases" begin
    function run_sink(stops, tdir, tspan; sort_inplace = false)
        sink = PresetStopSink(Float64[], tdir, (prob = (tspan = tspan,),), 32)
        cb = PresetTimeCallback(
            stops, identity;
            sort_inplace = sort_inplace, initialize = (c, u, t, i) -> nothing
        )
        cb.initialize(cb, 0.0, tspan[1], sink)
        return sink.tstops
    end

    mixed = [-Inf, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, Inf, NaN]
    @test run_sink(mixed, 1.0, (0.0, 1.0)) == [0.5]
    @test run_sink(mixed, 1.0, (-0.0, 1.0)) == [0.5]
    @test run_sink(mixed, 1.0, (-1.0, 0.0)) == [-0.5]
    @test run_sink(mixed, 1.0, (-1.0, -0.0)) == [-0.5]
    @test run_sink(mixed, 1.0, (-1, 0)) == [-0.5]
    @test run_sink(mixed, 1.0, (0, 1)) == [0.5]
    @test run_sink(mixed, -1.0, (0.0, -1.0)) == [-0.5]
    @test run_sink(mixed, -1.0, (1.0, -0.0)) == [0.5]
    @test run_sink(mixed, 0.0, (0.0, 1.0)) == Float64[]
    @test run_sink(mixed, 1.0, (-Inf, Inf)) == [-1.0, -0.5, -0.0, 0.0, 0.5, 1.0]
    @test run_sink(Float64[], 1.0, (0.0, 1.0)) == Float64[]

    sp_neg0 = sparsevec([1, 2, 3], [-0.0, 0.5, -0.5], 10)
    @test run_sink(sp_neg0, 1.0, (-1.0, 0.0)) == [-0.5]
    @test run_sink(sp_neg0, 1.0, (-1, 0)) == [-0.5]
    @test run_sink(sp_neg0, 1.0, (0.0, 1.0)) == [0.5]
    @test run_sink(sp_neg0, 1.0, (-0.0, 1.0)) == [0.5]

    @test run_sink(0.0:0.25:1.0, 1.0, (0.0, 1.0)) == [0.25, 0.5, 0.75]
    @test run_sink(1.0:-0.25:0.0, 1.0, (0.0, 1.0)) == [0.25, 0.5, 0.75]
    @test run_sink(range(0.0, 1.0; length = 0), 1.0, (0.0, 1.0)) == Float64[]
    @test run_sink(LinRange(0.0, 1.0, 0), 1.0, (0.0, 1.0)) == Float64[]
    @test run_sink(range(-1.5e308, 1.5e308; length = 5), 1.0, (0.0, 1.0e308)) == [7.5e307]
    @test run_sink(Base.IdentityUnitRange(-5:5), 1.0, (-2.0, 2.0)) == [-1.0, 0.0, 1.0]
    @test run_sink(0:4, 1.0, (0, 4)) == [1.0, 2.0, 3.0]
    @test run_sink(SVector(0.75, 0.25, -0.0, 0.0, NaN), 1.0, (0.0, 1.0)) == [0.25, 0.75]
end
