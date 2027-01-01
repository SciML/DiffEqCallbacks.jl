using OrdinaryDiffEqVerner, Test, DiffEqBase, DiffEqCallbacks, RecursiveArrayTools,
    NonlinearSolve
using ForwardDiff, ADTypes

u0 = ones(2, 2)
f = function (du, u, p, t)
    du[1, :] = u[2, :]
    return du[2, :] = -u[1, :]
end
prob = ODEProblem(f, u0, (0.0, 100.0))

function g(resid, u, p)
    resid[1] = u[2]^2 + u[1]^2 - 2
    return resid[2] = u[3]^2 + u[4]^2 - 2
end

g_t(resid, u, p, t) = g(resid, u, p)

sol = solve(prob, Vern7())
@test !(sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2)

# autodiff=true
@inferred ManifoldProjection(g; autonomous = Val(false), resid_prototype = zeros(2))
cb = ManifoldProjection(g; resid_prototype = zeros(2), autodiff = AutoForwardDiff())
solve(prob, Vern7(), callback = cb)
@time sol = solve(prob, Vern7(), callback = cb)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

cb_t = ManifoldProjection(g_t; resid_prototype = zeros(2), autodiff = AutoForwardDiff())
solve(prob, Vern7(), callback = cb_t)
@time sol_t = solve(prob, Vern7(), callback = cb_t)
@test sol_t.u == sol.u && sol_t.t == sol.t

sol = solve(prob, Vern7(), callback = cb, dt = eps(1.0))
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

# autodiff=false
cb_false = ManifoldProjection(
    g; nlsolve = NewtonRaphson(; autodiff = AutoFiniteDiff()), resid_prototype = zeros(2),
    autodiff = AutoFiniteDiff()
)
solve(prob, Vern7(), callback = cb_false)
sol = solve(prob, Vern7(), callback = cb_false)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

cb_t_false = ManifoldProjection(
    g_t,
    nlsolve = NewtonRaphson(; autodiff = AutoFiniteDiff()), resid_prototype = zeros(2),
    autodiff = AutoFiniteDiff()
)
solve(prob, Vern7(), callback = cb_t_false)
sol_t = solve(prob, Vern7(), callback = cb_t_false)
@test sol_t.u == sol.u && sol_t.t == sol.t

# test array partitions
function f_ap!(du, u, p, t)
    du[1:2] .= u[3:4]
    return du[3:4] .= u[1:2]
end

u₀ = ArrayPartition(ones(2), ones(2))
prob = ODEProblem(f_ap!, u₀, (0.0, 100.0))

sol = solve(prob, Vern7(), callback = cb)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

sol = solve(prob, Vern7(), callback = cb, dt = eps(1.0))
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

sol = solve(prob, Vern7(), callback = cb_t)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

sol = solve(prob, Vern7(), callback = cb_false)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

sol = solve(prob, Vern7(), callback = cb_t_false)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

# Test termination if cannot project to manifold
function g_unsat(resid, u, p)
    resid[1] = u[2]^2 + u[1]^2 - 1000
    return resid[2] = u[2]^2 + u[1]^2 - 20
end

cb_unsat = ManifoldProjection(
    g_unsat; resid_prototype = zeros(2), autodiff = AutoForwardDiff()
)
sol = solve(prob, Vern7(), callback = cb_unsat)
@test !SciMLBase.successful_retcode(sol)
@test last(sol.t) != 100.0

cb_unsat = ManifoldProjection(
    g_unsat; resid_prototype = zeros(2), autodiff = AutoForwardDiff(), nlsolve = NewtonRaphson()
)
sol = solve(prob, Vern7(), callback = cb_unsat)
@test !SciMLBase.successful_retcode(sol)
@test last(sol.t) != 100.0

# Tests for OOP Manifold Projection
function g_oop(u, p)
    return [
        u[2]^2 + u[1]^2 - 2
        u[3]^2 + u[4]^2 - 2
    ]
end

g_oop_t(u, p, t) = g_oop(u, p)

f_oop = function (u, p, t)
    return stack((u[2, :], -u[1, :]))
end
prob = ODEProblem(f_oop, u0, (0.0, 100.0))

# autodiff=true
@inferred ManifoldProjection(g_oop; autonomous = Val(false))
cb = ManifoldProjection(g_oop; autodiff = AutoForwardDiff())
solve(prob, Vern7(), callback = cb)
@time sol = solve(prob, Vern7(), callback = cb)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

cb_t = ManifoldProjection(g_oop_t; autodiff = AutoForwardDiff())
solve(prob, Vern7(), callback = cb_t)
@time sol_t = solve(prob, Vern7(), callback = cb_t)
@test sol_t.u == sol.u && sol_t.t == sol.t

sol = solve(prob, Vern7(), callback = cb, dt = eps(1.0))
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

# autodiff=false
cb_false = ManifoldProjection(
    g_oop; nlsolve = NewtonRaphson(; autodiff = AutoFiniteDiff()), autodiff = AutoFiniteDiff()
)
solve(prob, Vern7(), callback = cb_false)
sol = solve(prob, Vern7(), callback = cb_false)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

cb_t_false = ManifoldProjection(
    g_oop_t,
    nlsolve = NewtonRaphson(; autodiff = AutoFiniteDiff()), autodiff = AutoFiniteDiff()
)
solve(prob, Vern7(), callback = cb_t_false)
sol_t = solve(prob, Vern7(), callback = cb_t_false)
@test sol_t.u == sol.u && sol_t.t == sol.t

# test array partitions
f_ap(u, p, t) = ArrayPartition(u[3:4], u[1:2])

u₀ = ArrayPartition(ones(2), ones(2))
prob = ODEProblem(f_ap, u₀, (0.0, 100.0))

sol = solve(prob, Vern7(), callback = cb)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

sol = solve(prob, Vern7(), callback = cb, dt = eps(1.0))
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

sol = solve(prob, Vern7(), callback = cb_t)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

sol = solve(prob, Vern7(), callback = cb_false)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

sol = solve(prob, Vern7(), callback = cb_t_false)
@test sol.u[end][1]^2 + sol.u[end][2]^2 ≈ 2

let
    rot!(du, u, p, t) = (du[1] = -u[2]; du[2] = u[1]; nothing)
    unit_circle(resid, u, p, t) = (resid[1] = u[1]^2 + u[2]^2 - 1; nothing)
    prob_rot = ODEProblem{true, SciMLBase.FullSpecialize}(
        rot!, [1.0, 0.0], (0.0, 1.0e4)
    )
    cb_rot = ManifoldProjection(
        unit_circle; resid_prototype = [0.0], autodiff = AutoForwardDiff(), save = false
    )
    integ = init(prob_rot, Vern7(); callback = cb_rot, save_everystep = false)
    for _ in 1:20
        step!(integ)
    end
    step!(integ)
    n = 200
    bytes = @allocated for _ in 1:n
        step!(integ)
    end
    @test bytes / n < 500
end

# An analytic manifold Jacobian has to be re-evaluated as the state moves. `growth` pushes
# the state radially off the circle; projecting along the current normal keeps the angle, so
# the exact solution is (cos(t), -sin(t)) for every value of it.
@testset "Analytic manifold Jacobian, nlsolve = $(nameof(typeof(nlsolve)))" for nlsolve in (
        missing, NewtonRaphson(),
    )
    circle(u, p) = [u[1]^2 + u[2]^2 - 1]
    circle_jacobian(u, p) = [2u[1] 2u[2]]
    circle!(resid, u, p) = (resid[1] = u[1]^2 + u[2]^2 - 1; nothing)
    circle_jacobian!(J, u, p) = (J[1, 1] = 2u[1]; J[1, 2] = 2u[2]; nothing)
    oscillator(u, growth, t) = [u[2] + growth * u[1], -u[1] + growth * u[2]]
    function oscillator!(du, u, growth, t)
        du .= oscillator(u, growth, t)
        return nothing
    end

    cb_oop = ManifoldProjection(circle; nlsolve, manifold_jacobian = circle_jacobian)
    cb_iip = ManifoldProjection(
        circle!; nlsolve, manifold_jacobian = circle_jacobian!, resid_prototype = zeros(1)
    )

    # In place, only the pure oscillator: the first projection there still uses J(u0)
    for (rhs, cb, growth) in (
            (oscillator, cb_oop, 0.0), (oscillator, cb_oop, 0.1), (oscillator!, cb_iip, 0.0),
        )
        prob = ODEProblem(rhs, [1.0, 0.0], (0.0, 10.0), growth)
        # Without `save_everystep = false` the unprojected steps are saved as well
        sol = solve(
            prob, Vern7(); callback = cb, reltol = 1.0e-8, abstol = 1.0e-8,
            save_everystep = false
        )

        @test SciMLBase.successful_retcode(sol)
        @test sol.t[end] == 10.0
        @test maximum(abs, sol.u[end] - [cos(10.0), -sin(10.0)]) < 1.0e-6
        @test maximum(u -> abs(only(circle(u, nothing))), sol.u) < 1.0e-9
    end
end
