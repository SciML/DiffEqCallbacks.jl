module DiffEqCallbacks

using ConcreteStructs: @concrete
using DataStructures: DataStructures, BinaryMaxHeap, BinaryMinHeap
using DiffEqBase: get_tstops, get_tstops_array, get_tstops_max
using DifferentiationInterface: DifferentiationInterface, Constant
using Base: adjoint, copyto!
using LinearAlgebra: LinearAlgebra, axpy!, diagind, mul!
using PrecompileTools: PrecompileTools
using Random: Random, randn!
using RecipesBase: @recipe
using RecursiveArrayTools: RecursiveArrayTools, DiffEqArray, copyat_or_push!
using SciMLBase: SciMLBase, CallbackSet, ContinuousCallback, DiscreteCallback, DiscreteProblem,
    NonlinearFunction, NonlinearProblem, RODEProblem,
    ReturnCode, SDEProblem, add_tstop!, check_error, derivative_discontinuity!,
    get_du, get_proposed_dt, get_tmp_cache,
    set_proposed_dt!, terminate!
using StaticArraysCore: StaticArraysCore

const DI = DifferentiationInterface
true_condition(u, t, integrator) = true

# Local reproduction of SciMLBase's `_unwrap_val` (a leading-underscore internal
# that will not be made public): pull the value out of a `Val`, pass anything
# else through unchanged.
_unwrap_val(B) = B
_unwrap_val(::Val{B}) where {B} = B

# No-op default `initialize` for `DiscreteCallback`, matching SciMLBase's
# (non-public) `INITIALIZE_DEFAULT`: reset the derivative-discontinuity flag.
INITIALIZE_DEFAULT(cb, u, t, integrator) = derivative_discontinuity!(integrator, false)

include("functor_helpers.jl")
include("autoabstol.jl")
include("manifold.jl")
include("domain.jl")
include("stepsizelimiters.jl")
include("function_caller.jl")
include("independentlylinearizedutils.jl")
include("saving.jl")
include("quadrature.jl")
include("integrating.jl")
include("integrating_sum.jl")
include("iterative_and_periodic.jl")
include("terminatesteadystate.jl")
include("preset_time.jl")
include("crossing.jl")
include("probints.jl")
include("integrating_GK_affect.jl")
include("integrating_GK_sum.jl")
include("precompilation.jl")

end # module
