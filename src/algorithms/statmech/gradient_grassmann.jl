function leading_boundary(
        state::InfiniteMultilineMPS,
        operator::InfiniteMultilineMPO,
        alg::GradientGrassmann,
        envs::MultilineEnvironments = environments(
            state, operator, state; storage = grassmann_storage(state, operator, state), alg.backend
        )
    )
    method_verbosity = hasproperty(alg.method, :verbosity) ? alg.method.verbosity : 0
    # read the scheduler here rather than in `fg`, so that the allocator it selects is inferable
    scheduler = Defaults.scheduler[]
    sched_eff = _env_scheduler(envs, state, scheduler)
    # all sites are handled concurrently unless `SerialScheduler` is used
    envs_in = !(sched_eff isa SerialScheduler) ? with_verbosity(; verbosity = method_verbosity) do
        in_memory_environments(
            envs, alg.disk_environments, "GradientGrassmann",
            "the sites are handled concurrently (`$(typeof(sched_eff))`)"
        )
    end : envs
    return _leading_boundary(state, operator, alg, envs_in, scheduler)
end

function _leading_boundary(
        state::InfiniteMultilineMPS,
        operator::InfiniteMultilineMPO,
        alg::GradientGrassmann,
        envs::MultilineEnvironments,
        scheduler
    )
    # persistent scratch allocators, so that every call of `fg` reuses the same buffers
    scratch = GrassmannMPS.fg_scratch(state)
    fg(x) = GrassmannMPS.fg(x, operator, envs; alg.backend, scheduler, scratch)
    x, f, g, _, normgradhistory = try
        optimize(
            fg, state,
            alg.method;
            GrassmannMPS.transport!,
            GrassmannMPS.retract,
            GrassmannMPS.inner,
            GrassmannMPS.scale!,
            GrassmannMPS.add!,
            GrassmannMPS.precondition,
            alg.finalize!,
            alg.hasconverged,
            alg.shouldstop,
            isometrictransport = true
        )
    finally
        foreach(_release_allocator!, scratch)
    end

    info = _optimkit_info(alg, x, f, g, normgradhistory)
    return x, envs, info
end
