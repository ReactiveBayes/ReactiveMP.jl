@testitem "`UnspecifiedFormConstraint` should not error on `Distribution` objects" tags = [
    :engine,
] begin
    using Distributions
    import ReactiveMP: constrain_form

    @test constrain_form(UnspecifiedFormConstraint(), Beta(1, 1)) == Beta(1, 1)
    @test constrain_form(UnspecifiedFormConstraint(), Normal(0, 1)) ==
        Normal(0, 1)
    @test constrain_form(UnspecifiedFormConstraint(), MvNormal([0.0, 0.0])) ==
        MvNormal([0.0, 0.0])
end

@testitem "`CompositeFormConstraint` should call the constraints in the specified order" tags = [
    :engine,
] begin
    import ReactiveMP: constrain_form

    struct FormConstraint1 end
    struct FormConstraint2 end

    constrain_form(::FormConstraint1, x) = x + 1
    constrain_form(::FormConstraint2, x) = x * 2

    composite = CompositeFormConstraint((FormConstraint1(), FormConstraint2()))
    @test constrain_form(composite, 1) == 4

    composite = CompositeFormConstraint((FormConstraint2(), FormConstraint1()))
    @test constrain_form(composite, 1) == 3
end

@testitem "`CompositeFormConstraint` of constraints of different types is inferred and allocates nothing" tags = [
    :engine, :alloc,
] begin
    using Test, BayesBase, ExponentialFamily
    import ReactiveMP: constrain_form_logscale, CompositeFormConstraint, AbstractFormConstraint

    struct KeepForm <: AbstractFormConstraint end
    struct ShiftScale <: AbstractFormConstraint end
    struct ToPoint <: AbstractFormConstraint end

    ReactiveMP.constrain_form(::KeepForm, d) = d
    ReactiveMP.constrain_form_logscale(::ShiftScale, d) = d, 1.5
    ReactiveMP.constrain_form(::ToPoint, d) = PointMass(mean(d))

    # Measured with the result used inside a function that specialises on the arguments: the
    # test's own globals are not counted, and neither is a copy of the result made only to hand
    # it back to the test, which a run with code coverage makes.
    @noinline normaliser(constraint, d) = (result = constrain_form_logscale(constraint, d); result[2] === nothing ? 0.0 : result[2])
    function allocations(constraint::C, d::D) where {C, D}
        normaliser(constraint, d)
        return @allocated normaliser(constraint, d)
    end

    d = NormalMeanVariance(1.0, 2.0)

    # the same results as the parts applied one by one
    @test constrain_form_logscale(CompositeFormConstraint((KeepForm(), KeepForm())), d) === (d, nothing)
    @test constrain_form_logscale(CompositeFormConstraint((KeepForm(), ShiftScale(), ShiftScale())), d) === (d, 3.0)
    @test constrain_form_logscale(CompositeFormConstraint((ShiftScale(), ToPoint())), d) === (PointMass(1.0), nothing)

    @test constrain_form_logscale(CompositeFormConstraint((KeepForm(), ShiftScale(), ToPoint(), KeepForm())), d) === (PointMass(1.0), nothing)
    # parts that are not a tuple go through the loop, with the same result
    @test constrain_form_logscale(CompositeFormConstraint([KeepForm(), ShiftScale(), ShiftScale()]), d) === (d, 3.0)

    for constraints in ((KeepForm(), ShiftScale()), (KeepForm(), ToPoint()), (ShiftScale(), KeepForm(), ShiftScale()), (KeepForm(), ShiftScale(), ToPoint(), KeepForm()))
        @test allocations(CompositeFormConstraint(constraints), d) == 0
    end

    # each part's result has its own type: a loop over the tuple inferred the form as a `Union`
    # of the parts' results. Inferred through a plain function that calls the constraint, since
    # reflection on the generated method itself errors on Julia 1.10.
    constrained(constraint, d) = constrain_form_logscale(constraint, d)
    topoint = CompositeFormConstraint((KeepForm(), ToPoint()))
    @test Base.return_types(constrained, (typeof(topoint), typeof(d))) == [Tuple{PointMass{Float64}, Nothing}]
    # and so does a longer one that changes the form twice, which a recursion over the tuple
    # widened to `PointMass`. Its normaliser is `nothing`, since a part changes the form without
    # one: Julia 1.11 and later infer that, checked below, and 1.10 keeps the small `Union`.
    longer = CompositeFormConstraint((KeepForm(), ShiftScale(), ToPoint(), KeepForm()))
    @test only(Base.return_types(constrained, (typeof(longer), typeof(d)))) <: Tuple{PointMass{Float64}, Union{Nothing, Float64}}

    # Julia 1.11 and later can reflect on the generated method itself, so there every composite's
    # type is checked on the constraint directly: the form exactly, and the normaliser as a number
    # only where a part gives one
    if VERSION >= v"1.11"
        N = typeof(d)
        expected = (
            (KeepForm(), KeepForm()) => Tuple{N, Nothing},
            (KeepForm(), ShiftScale()) => Tuple{N, Union{Nothing, Float64}},
            (KeepForm(), ToPoint()) => Tuple{PointMass{Float64}, Nothing},
            (ShiftScale(), KeepForm(), ShiftScale()) => Tuple{N, Union{Nothing, Float64}},
            (KeepForm(), ShiftScale(), ToPoint(), KeepForm()) => Tuple{PointMass{Float64}, Nothing},
        )
        for (constraints, T) in expected
            composite = CompositeFormConstraint(constraints)
            @test Base.return_types(constrain_form_logscale, (typeof(composite), N)) == [T]
        end
    end
end

@testitem "`preprocess_form_constraints` should create `CompositeFormConstraint` from a tuple of constraints" tags = [
    :engine,
] begin
    import ReactiveMP: preprocess_form_constraints, AbstractFormConstraint

    struct FormConstraint1 <: AbstractFormConstraint end
    struct FormConstraint2 <: AbstractFormConstraint end

    constraints = (FormConstraint1(), FormConstraint2())
    @test preprocess_form_constraints(constraints) ==
        CompositeFormConstraint(constraints)
    @test preprocess_form_constraints(FormConstraint1()) == FormConstraint1()
    @test preprocess_form_constraints(FormConstraint2()) == FormConstraint2()
end

@testitem "`preprocess_form_constraints` should wrap unknown form constraints into a `WrappedFormConstraint`" tags = [
    :engine,
] begin
    import ReactiveMP:
        preprocess_form_constraints,
        AbstractFormConstraint,
        WrappedFormConstraint,
        WrappedFormConstraintNoContext

    struct FormConstraint1 <: AbstractFormConstraint end
    struct FormConstraint2 end
    struct FormConstraint3WithContext end
    struct FormConstraint3Context end

    ReactiveMP.prepare_context(::FormConstraint3WithContext) =
        FormConstraint3Context()

    @test preprocess_form_constraints(FormConstraint1()) == FormConstraint1()
    @test preprocess_form_constraints(FormConstraint2()) ==
        WrappedFormConstraint(
        FormConstraint2(), WrappedFormConstraintNoContext()
    )
    @test preprocess_form_constraints(FormConstraint3WithContext()) ==
        WrappedFormConstraint(
        FormConstraint3WithContext(), FormConstraint3Context()
    )
    @test preprocess_form_constraints((FormConstraint1(), FormConstraint2())) ==
        CompositeFormConstraint(
        (
            FormConstraint1(),
            WrappedFormConstraint(
                FormConstraint2(), WrappedFormConstraintNoContext()
            ),
        )
    )
    @test preprocess_form_constraints(
        (
            FormConstraint1(), FormConstraint3WithContext(),
        )
    ) == CompositeFormConstraint(
        (
            FormConstraint1(),
            WrappedFormConstraint(
                FormConstraint3WithContext(), FormConstraint3Context()
            ),
        )
    )
    @test preprocess_form_constraints(
        (
            FormConstraint2(), FormConstraint3WithContext(),
        )
    ) == CompositeFormConstraint(
        (
            WrappedFormConstraint(
                FormConstraint2(), WrappedFormConstraintNoContext()
            ),
            WrappedFormConstraint(
                FormConstraint3WithContext(), FormConstraint3Context()
            ),
        )
    )
    @test preprocess_form_constraints(
        (
            FormConstraint2(), FormConstraint3WithContext(), FormConstraint1(),
        )
    ) == CompositeFormConstraint(
        (
            WrappedFormConstraint(
                FormConstraint2(), WrappedFormConstraintNoContext()
            ),
            WrappedFormConstraint(
                FormConstraint3WithContext(), FormConstraint3Context()
            ),
            FormConstraint1(),
        )
    )

    @test preprocess_form_constraints(
        preprocess_form_constraints(FormConstraint2())
    ) == WrappedFormConstraint(
        FormConstraint2(), WrappedFormConstraintNoContext()
    )
    @test preprocess_form_constraints(
        preprocess_form_constraints(FormConstraint3WithContext())
    ) == WrappedFormConstraint(
        FormConstraint3WithContext(), FormConstraint3Context()
    )
end

@testitem "`WrappedFormConstraint` should simply redirect all the important functions to the underlying object" tags = [
    :engine,
] begin
    import ReactiveMP: constrain_form, preprocess_form_constraints

    struct FormConstraint end

    ReactiveMP.default_form_check_strategy(::FormConstraint) = "hello"
    ReactiveMP.default_prod_constraint(::FormConstraint) = "world"

    constrain_form(::FormConstraint, x) = x + 1

    constraint = preprocess_form_constraints(FormConstraint())

    @test default_form_check_strategy(constraint) == "hello"
    @test default_prod_constraint(constraint) == "world"
end

@testitem "`WrappedFormConstraint` should not pass empty context to the `constrain_form` call" tags = [
    :engine,
] begin
    import ReactiveMP: constrain_form, preprocess_form_constraints

    struct FormConstraintWithoutContext end

    function constrain_form(::FormConstraintWithoutContext, x)
        return x + 1
    end

    function constrain_form(::FormConstraintWithoutContext, context, x)
        error("This function should not be called")
    end

    constraint = preprocess_form_constraints(FormConstraintWithoutContext())

    @test constrain_form(constraint, 1) == 2
    @test constrain_form(constraint, 2) == 3
    @test constrain_form(constraint, 7) == 8
end

@testitem "`WrappedFormConstraint` should be able to reuse the context between multiple `constrain_form` calls" tags = [
    :engine,
] begin
    import ReactiveMP: constrain_form, preprocess_form_constraints

    struct FormConstraintWithContext end
    mutable struct FormConstraintContext
        value::Int
    end

    ReactiveMP.prepare_context(::FormConstraintWithContext) =
        FormConstraintContext(0)

    function constrain_form(::FormConstraintWithContext, x)
        error("This function should not be called")
    end

    function constrain_form(
            ::FormConstraintWithContext, context::FormConstraintContext, x
        )
        context.value += 1
        return x + context.value
    end

    constraint = preprocess_form_constraints(FormConstraintWithContext())

    @test constrain_form(constraint, 1) == 2
    @test constraint.context.value === 1

    @test constrain_form(constraint, 2) == 4
    @test constraint.context.value === 2

    @test constrain_form(constraint, 6) == 9
    @test constraint.context.value === 3
end
