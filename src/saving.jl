"""
    SavedValues{tType <: Real, savevalType}

Container used by [`SavingCallback`](@ref) to store saved time points and
user-defined values.

# Fields

  - `t::Vector{tType}`: saved time points.
  - `saveval::Vector{savevalType}`: values returned by the saving function.

Construct empty storage with `SavedValues(tType, savevalType)`. The callback appends to both
vectors in place; do not mutate them while a solve is active.
"""
struct SavedValues{tType, savevalType}
    t::Vector{tType}
    saveval::Vector{savevalType}
end

"""
    SavedValues(tType::Type, savevalType::Type)

Construct empty storage for [`SavingCallback`](@ref).

# Arguments

  - `tType`: the element type of saved time points.
  - `savevalType`: the element type of saved values returned by the saving function.

# Returns

  - `SavedValues{tType, savevalType}`: storage whose `t` and `saveval` vectors are empty.

# Examples

```julia
using DiffEqCallbacks

saved_values = SavedValues(Float64, Tuple{Float64, Float64})
```
"""
function SavedValues(::Type{tType}, ::Type{savevalType}) where {tType, savevalType}
    return SavedValues{tType, savevalType}(Vector{tType}(), Vector{savevalType}())
end

function Base.show(io::IO, saved_values::SavedValues)
    tType = eltype(saved_values.t)
    savevalType = eltype(saved_values.saveval)
    return print(
        io, "SavedValues{tType=", tType, ", savevalType=", savevalType, "}",
        "\nt:\n", saved_values.t, "\nsaveval:\n", saved_values.saveval
    )
end

@recipe function plot(saved_values::SavedValues)
    DiffEqArray(saved_values.t, saved_values.saveval)
end

mutable struct SavingAffect{SaveFunc, tType, savevalType, saveatType, saveatCacheType}
    save_func::SaveFunc
    saved_values::SavedValues{tType, savevalType}
    saveat::saveatType
    saveat_cache::saveatCacheType
    save_everystep::Bool
    save_start::Bool
    save_end::Bool
    saveiter::Int
end

function (affect!::SavingAffect)(integrator, force_save = false)
    just_saved = false
    # see OrdinaryDiffEq.jl -> integrator_utils.jl, function savevalues!
    while !isempty(affect!.saveat) &&
            integrator.tdir * first(affect!.saveat) <= integrator.tdir * integrator.t # Perform saveat
        affect!.saveiter += 1
        curt = pop!(affect!.saveat) # current time
        if curt != integrator.t # If <t, interpolate
            if integrator isa SciMLBase.AbstractODEIntegrator
                # Expand lazy dense for interpolation
                SciMLBase.addsteps!(integrator)
            end
            if !SciMLBase.isinplace(integrator.sol.prob)
                curu = integrator(curt)
            else
                curu = first(get_tmp_cache(integrator))
                integrator(curu, curt) # inplace since save_func allocates
            end
            copyat_or_push!(affect!.saved_values.t, affect!.saveiter, curt)
            copyat_or_push!(
                affect!.saved_values.saveval, affect!.saveiter,
                affect!.save_func(curu, curt, integrator), Val{false}
            )
        else # ==t, just save
            just_saved = true
            copyat_or_push!(affect!.saved_values.t, affect!.saveiter, integrator.t)
            copyat_or_push!(
                affect!.saved_values.saveval, affect!.saveiter,
                affect!.save_func(integrator.u, integrator.t, integrator),
                Val{false}
            )
        end
    end
    if !just_saved &&
            affect!.save_everystep || force_save ||
            (affect!.save_end && integrator.t == integrator.sol.prob.tspan[end])
        affect!.saveiter += 1
        copyat_or_push!(affect!.saved_values.t, affect!.saveiter, integrator.t)
        copyat_or_push!(
            affect!.saved_values.saveval, affect!.saveiter,
            affect!.save_func(integrator.u, integrator.t, integrator),
            Val{false}
        )
    end
    return derivative_discontinuity!(integrator, false)
end

function saving_initialize(cb, u, t, integrator)
    saveat_cache = cb.affect!.saveat_cache
    if cb.affect!.saveiter != 0 || saveat_cache isa Number
        tspan = integrator.sol.prob.tspan
        saveat_cache = cb.affect!.saveat_cache
        if saveat_cache isa Number
            step = saveat_cache
            t0, tf = tspan
            if !cb.affect!.save_start
                t0 += step
            end
            if !cb.affect!.save_end
                tf -= step
            end
            saveat_vec = range(t0, tf; step)
            # avoid saving end twice
            if tspan[end] == last(saveat_vec)
                cb.affect!.save_end = false
            end
        else
            saveat_vec = saveat_cache
        end
        if integrator.tdir > 0
            cb.affect!.saveat = BinaryMinHeap(saveat_vec)
        else
            cb.affect!.saveat = BinaryMaxHeap(saveat_vec)
        end
        cb.affect!.saveiter = 0
    end
    cb.affect!.save_start && cb.affect!(integrator)
    return derivative_discontinuity!(integrator, false)
end

"""
    SavingCallback(
            save_func, saved_values::SavedValues;
            saveat = Vector{eltype(saved_values.t)}(),
            save_everystep = isempty(saveat),
            save_start = save_everystep || isempty(saveat) || saveat isa Number,
            save_end = save_everystep || isempty(saveat) || saveat isa Number,
            tdir = 1
        ) -> DiscreteCallback

The saving callback lets you define a function `save_func(u, t, integrator)` which
returns quantities of interest that shall be saved.

# Arguments

  - `save_func`: function called as `save_func(u, t, integrator)`. It must return a value
    compatible with `eltype(saved_values.saveval)` and must not return a view of `u`.
  - `saved_values::SavedValues`: storage whose time and value element types match the
    integration time and the output of `save_func`.

# Keywords

  - `saveat = Vector{eltype(saved_values.t)}()`: selected integration times, or a scalar
    interval at which to evaluate `save_func` throughout the problem time span.
  - `save_everystep::Bool = isempty(saveat)`: whether to save after every accepted step.
  - `save_start::Bool = ...`: whether to save at the initial condition.
  - `save_end::Bool = ...`: whether to save at the final time.
  - `tdir = 1`: integration direction used to order `saveat`. Set this to
    `sign(tspan[end] - tspan[1])` for reverse-time problems.

The output values are saved into `saved_values`. Time points are found via
`saved_values.t` and the values are `saved_values.saveval`.

When a `saveat` time falls between solver steps, the callback interpolates `u`
at that time, but passes the live integrator at the step endpoint. If another
callback changes `integrator.p`, a saving function that reads it can see the
new parameter value even for a sample before the change. To sample the live
parameters at the requested times, pass the same times as `saveat` to the callback
and as `tstops` to `solve`. In a `CallbackSet`, put discrete parameter updates
before the saving callback if samples at the event time should see the new value.

# Returns

  - `DiscreteCallback`: a callback that evaluates `save_func` at the requested times and
    appends the results to `saved_values`.

# Examples

```julia
using DiffEqCallbacks, OrdinaryDiffEq

prob = ODEProblem((u, p, t) -> -u, 1.0, (0.0, 1.0))
saved_values = SavedValues(Float64, Float64)
cb = SavingCallback((u, t, integrator) -> u^2, saved_values; saveat = 0.0:0.25:1.0)

sol = solve(prob, Tsit5(); callback = cb)
```

To save a parameter changed by a discrete callback:

```julia
using DiffEqCallbacks, OrdinaryDiffEq

prob = ODEProblem((u, p, t) -> p * u, 1.0, (0.0, 2.0), 0.0)
times = [0.5, 1.0, 1.5]
update = PresetTimeCallback([1.0], integrator -> (integrator.p = 1.0))
saved_values = SavedValues(Float64, Float64)
saving = SavingCallback((u, t, integrator) -> integrator.p, saved_values; saveat = times)

sol = solve(prob, Tsit5(); callback = CallbackSet(update, saving), tstops = times)
saved_values.saveval # [0.0, 1.0, 1.0]
```
"""
function SavingCallback(
        save_func, saved_values::SavedValues;
        saveat = Vector{eltype(saved_values.t)}(),
        save_everystep = isempty(saveat),
        save_start = save_everystep || isempty(saveat) || saveat isa Number,
        save_end = save_everystep || isempty(saveat) || saveat isa Number,
        tdir = 1
    )
    # saveat conversions, see OrdinaryDiffEq.jl -> integrators/type.jl
    if saveat isa Number
        # expand to range using tspan in saving_initialize
        saveat_cache = saveat
        saveat_heap = fill(saveat, 0)
    else
        saveat_heap = saveat_cache = collect(saveat)
    end

    if tdir > 0
        saveat_internal = BinaryMinHeap(saveat_heap)
    else
        saveat_internal = BinaryMaxHeap(saveat_heap)
    end
    affect! = SavingAffect(
        save_func, saved_values, saveat_internal, saveat_cache,
        save_everystep, save_start, save_end, 0
    )
    condition = true_condition
    return DiscreteCallback(
        condition, affect!;
        initialize = saving_initialize,
        save_positions = (false, false)
    )
end

# Sometimes, `integ(t)` yields a scalar instead of a vector :(
as_array(t::Number) = [t]
as_array(t::AbstractArray) = t

function is_linear_enough!(caches, is_linear, t₀, t₁, u₀, u₁, integ, abstol, reltol)
    (; y_linear, y_interp, slopes) = caches
    tspread = t₁ - t₀
    slopes .= (u₁ .- u₀) ./ tspread
    t_quartile(t_idx) = t₀ + tspread * t_idx / 4.0

    # Calculate interpolated and linear samplings in our three quartiles
    for t_idx in 1:3
        t = t_quartile(t_idx)
        # Linear interpolation
        y_linear[:, t_idx] .= u₀ .+ (t - t₀) .* slopes

        # Solver interpolation
        # We would like to use `integ(@view(y_interp[:, t_idx]))` here,
        # but in IDA the conversion of views to `NVector` loses the shared
        # memory that the view would have given us, so we instead use a
        # temporary array then copy it into `y_interp`, which loses very
        # little time and still prevents allocations from `integ(t)`.
        with_cache(caches.us) do u_interp
            integ(u_interp, t)
            y_interp[:, t_idx] .= u_interp
        end
    end

    # Return `is_linear` for each state
    for u_idx in 1:length(u₀)
        is_linear[u_idx] = true
        for t_idx in 1:3
            is_linear[u_idx] &= isapprox(
                y_linear[u_idx, t_idx],
                y_interp[u_idx, t_idx];
                atol = abstol,
                rtol = reltol
            )
        end
    end
    # Find worst time index so that we split our period there
    t_max_idx = 1
    e_max = 0.0
    for t_idx in 1:3
        for u_idx in 1:length(u₀)
            e = abs(y_linear[u_idx, t_idx] - y_interp[u_idx, t_idx])
            if e > e_max
                t_max_idx = t_idx
                e_max = e
            end
        end
    end
    return t_quartile(t_max_idx)
end

function linearize_period(
        t₀, t₁, u₀, u₁, integ, ilsc, caches, u_mask,
        dtmin, interpolate_mask, abstol, reltol
    )
    # Sanity check that we don't accidentally infinitely recurse
    if t₁ - t₀ < dtmin
        @debug(
            "Linearization failure",
            t₁, t₀, string(u₀), string(u₁), string(u_mask), dtmin
        )
        throw(ArgumentError("Linearization failed, fell below linearization subdivision threshold"))
    end

    return with_cache(caches.u_masks) do is_linear
        tᵦ = is_linear_enough!(
            caches,
            is_linear,
            t₀, t₁,
            u₀, u₁,
            integ,
            abstol, reltol
        )

        # Rename `is_linear` to `is_nonlinear`, invert the meaning
        # and mask by `u_mask` (but re-use the memory)
        is_nonlinear = is_linear
        for u_idx in 1:length(is_linear)
            is_nonlinear[u_idx] = !is_linear[u_idx] & u_mask[u_idx] &
                interpolate_mask[u_idx]
        end

        if any(is_nonlinear)
            # If it's not linear, split this period into two and recurse, altering our `u_mask`:
            with_cache(caches.us) do uᵦ
                integ(uᵦ, tᵦ)
                linearize_period(
                    t₀, tᵦ,
                    u₀, uᵦ,
                    integ,
                    ilsc,
                    caches,
                    is_nonlinear,
                    dtmin,
                    interpolate_mask,
                    abstol,
                    reltol
                )

                # Recurse into the second half of the period as well, as we're not guaranteed that
                # the second half is linear yet.   Also, use the full `u_mask` as we need to store
                # everyone this time.
                linearize_period(
                    tᵦ, t₁,
                    uᵦ, u₁,
                    integ,
                    ilsc,
                    caches,
                    u_mask,
                    dtmin,
                    interpolate_mask,
                    abstol,
                    reltol
                )
            end
        else
            # If everyone is linear, store this period, according to our `u_mask`!
            store_u_block!(ilsc, integ, caches, t₁, u₁, u_mask)
        end
    end
end

function store_u_block!(ilsc, integ, caches, t₁, u₁, u_mask)
    return with_cache(caches.us) do u
        caches.u_block[1, :] .= u₁
        for deriv_idx in 1:num_derivatives(ilsc)
            integ(u, t₁, Val{deriv_idx})
            caches.u_block[deriv_idx + 1, :] .= u
        end
        store!(ilsc, t₁, caches.u_block, u_mask)
    end
end

"""
    CachePool

Simple memory-reusing cache that allows us to grow a cache and keep
re-using those pieces of memory (in our case, typically `u` vectors)
until the solve is finished.  Note that this datastructure is _not_
thread-safe!
"""
mutable struct CachePool{T, F}
    pool::Vector{T}
    alloc::F
    write_idx::Int

    function CachePool(T, alloc::F) where {F}
        return new{T, F}(T[], alloc, 0)
    end
end

function with_cache(f::Function, cache::CachePool{T}) where {T}
    cache.write_idx += 1
    if length(cache.pool) < cache.write_idx
        push!(cache.pool, cache.alloc())
    end
    return try
        f(cache.pool[cache.write_idx])
    finally
        cache.write_idx -= 1
    end
end

"""
    LinearizingSavingCallback(
            ils::IndependentlyLinearizedSolution; kwargs...
        ) -> DiscreteCallback

Return a saving callback that inserts interpolation points so that linear interpolation
of the saved values is within `abstol`/`reltol` of the integrator interpolation.

The algorithm internally checks 3 equidistant points between each time point to determine
goodness of fit versus the linearly interpolated function; this should be sufficient for
interpolations up to the 4th order, higher orders may need more points to ensure good
fit.  This has not been implemented yet.

# Arguments

  - `ils`: the [`IndependentlyLinearizedSolution`](@ref) storage object to fill.
# Keywords

  - `interpolate_mask::BitVector`: select the state indices for which the
    integrator interpolant can be queried. False indices are linearly interpolated
    from the solution time points without subdivision. By default, all indices are selected.
  - `abstol = nothing`: absolute tolerance for comparing linearized and integrator
    interpolation. Defaults to the integrator absolute tolerance.
  - `reltol = nothing`: relative tolerance for comparing linearized and integrator
    interpolation. Defaults to the integrator relative tolerance.

# Returns

  - `DiscreteCallback`: a callback that stores independently linearized output in `ils`.

# Examples

```julia
using DiffEqCallbacks, OrdinaryDiffEq

prob = ODEProblem((du, u, p, t) -> (du .= -u), [1.0, 2.0], (0.0, 1.0))
ils = IndependentlyLinearizedSolution(prob)
sol = solve(prob, Tsit5(); callback = LinearizingSavingCallback(ils))
```
"""
function LinearizingSavingCallback(
        ils::IndependentlyLinearizedSolution{T, S};
        interpolate_mask = BitVector(true for _ in 1:length(ils.ilsc.u_chunks)),
        abstol::Union{S, Nothing} = nothing,
        reltol::Union{S, Nothing} = nothing
    ) where {T, S}
    ilsc = ils.ilsc
    full_mask = BitVector(true for _ in 1:length(ilsc.u_chunks))
    # caches will be allocated in `initialize()`
    caches = nothing
    return DiscreteCallback(
        # We will process every timestep
        (u, t, integ) -> begin
            return true
        end,
        # On each timepoint, we linearize and save the timesteps into `ilsc`
        integ -> begin
            t₀ = integ.tprev
            t₁ = integ.t
            with_cache(caches.us) do u₀
                with_cache(caches.us) do u₁
                    # Get `u₀` and `u₁` from the integrator
                    integ(u₀, t₀)
                    integ(u₁, t₁)

                    # Store first timepoints.  Usually we'd do this in `initialize`
                    # but `integ(u, t, deriv)` doesn't work that early, and so we
                    # must wait until we've taken at least a single step.
                    if isempty(ilsc)
                        store_u_block!(ilsc, integ, caches, t₀, u₀, full_mask)
                    end

                    dtmin = eps(t₁ - t₀) * 1000.0
                    linearize_period(
                        t₀, t₁, u₀, u₁,
                        integ, ilsc, caches,
                        full_mask, dtmin, interpolate_mask,
                        # Loosen `abstol` and `reltol` according to the derivative level
                        something(abstol, integ.opts.abstol),
                        something(reltol, integ.opts.reltol)
                    )
                end
            end
            derivative_discontinuity!(integ, false)
        end,
        # In our `initialize`, we create some caches so we allocate less
        initialize = (
            c,
            u,
            t,
            integ,
        ) -> begin
            u = as_array(u)
            num_us = length(ilsc.u_chunks)

            # Workaround for Sundials allocations; `NVector()` allocates,
            # so we first use `typeof(integ.u_nvec)` to pull out the `NVector` type,
            # then teach our `CachePool` to create pre-wrapped `NVector`s rather
            # than just `Vector{S}`'s.
            if hasfield(typeof(integ), :u_nvec)
                NVector = typeof(integ.u_nvec)
                us = CachePool(NVector, () -> NVector(Vector{S}(undef, num_us)))
            else
                us = CachePool(Vector{S}, () -> Vector{S}(undef, num_us))
            end
            caches = (;
                y_linear = Matrix{S}(undef, (num_us, 3)),
                y_interp = Matrix{S}(undef, (num_us, 3)),
                slopes = Vector{S}(undef, num_us),
                us = us,
                u_block = Matrix{S}(undef, (num_derivatives(ilsc) + 1, num_us)),
                u_masks = CachePool(BitVector, () -> BitVector(undef, num_us)),
            )
            derivative_discontinuity!(integ, false)
        end,
        # We need to finalize the ils and free our caches
        finalize = (c, u, t, integ) -> begin
            finish!(ils, check_error(integ))
            caches = nothing
        end,
        # Don't add tstops to the left and right.
        save_positions = (false, false)
    )
end

export SavingCallback, SavedValues, LinearizingSavingCallback
