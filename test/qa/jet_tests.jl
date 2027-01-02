using DiffEqCallbacks, Test, JET

@testset "JET" begin
    # JET tests are not run on LTS due to version-specific behavior
    if VERSION >= v"1.11"
        # Basic package analysis - only check for critical issues in DiffEqCallbacks itself
        # Note: Many JET warnings come from dependencies, so we use target_modules filter

        @testset "Data structure constructors" begin
            @test_opt target_modules = (DiffEqCallbacks,) DiffEqCallbacks.SavedValues(
                Float64, Float64
            )
            @test_opt target_modules = (DiffEqCallbacks,) DiffEqCallbacks.IntegrandValues(
                Float64, Float64
            )
            # IntegrandValuesSum should be constructed with a value, not a type
            # This tests the recommended API: pass an initial value
            @test_opt target_modules = (DiffEqCallbacks,) DiffEqCallbacks.IntegrandValuesSum(
                0.0
            )
            @test_opt target_modules = (DiffEqCallbacks,) DiffEqCallbacks.IntegrandValuesSum(
                zeros(3)
            )
        end

        @testset "Callback constructors" begin
            # Test TerminateSteadyState constructor
            @test_opt target_modules = (DiffEqCallbacks,) TerminateSteadyState()
            @test_opt target_modules = (DiffEqCallbacks,) TerminateSteadyState(
                1.0e-8, 1.0e-6; min_t = 1.0
            )

            # Test SavingCallback constructor
            saved_values = SavedValues(Float64, Float64)
            save_func = (u, t, integrator) -> sum(u)
            @test_opt target_modules = (DiffEqCallbacks,) SavingCallback(
                save_func, saved_values
            )
            @test_opt target_modules = (DiffEqCallbacks,) SavingCallback(
                save_func, saved_values; saveat = 1.0:-0.25:0.0
            )
            @test_opt target_modules = (DiffEqCallbacks,) SavingCallback(
                save_func, saved_values; saveat = [0.75, 0.25, 0.5, 0.25]
            )

            # Test PeriodicCallback constructor
            periodic_affect = (integrator) -> nothing
            @test_opt target_modules = (DiffEqCallbacks,) PeriodicCallback(
                periodic_affect, 0.1
            )

            # Test PresetTimeCallback constructor
            preset_affect = (integrator) -> nothing
            @test_opt target_modules = (DiffEqCallbacks,) PresetTimeCallback(
                [0.5, 1.0], preset_affect
            )

            # Test IterativeCallback constructor
            time_choice = (integrator) -> integrator.t + 0.1
            iter_affect = (integrator) -> nothing
            @test_opt target_modules = (DiffEqCallbacks,) IterativeCallback(
                time_choice, iter_affect
            )

            # Test AutoAbstol constructor
            @test_opt target_modules = (DiffEqCallbacks,) AutoAbstol()

            # Test StepsizeLimiter constructor
            dtFE = (u, p, t) -> 0.01
            @test_opt target_modules = (DiffEqCallbacks,) StepsizeLimiter(dtFE)

            # Test FunctionCallingCallback constructor
            func = (u, t, integrator) -> nothing
            @test_opt target_modules = (DiffEqCallbacks,) FunctionCallingCallback(func)

            # Test PositiveDomain constructor
            @test_opt target_modules = (DiffEqCallbacks,) PositiveDomain()

            # Test IntegratingCallback constructor
            integrand_values = IntegrandValues(Float64, Float64)
            integrand_func = (u, t, integrator) -> sum(u)
            @test_opt target_modules = (DiffEqCallbacks,) IntegratingCallback(
                integrand_func, integrand_values, 0.0
            )
        end
    else
        @test_broken false  # JET tests skipped on LTS
    end
end
