export AbstractFormConstraint
export FormConstraintCheckEach,
    FormConstraintCheckLast, FormConstraintCheckPickDefault
export constrain_form, constrain_form_logscale, default_prod_constraint, default_form_check_strategy
export UnspecifiedFormConstraint, CompositeFormConstraint

using TupleTools

import BayesBase: resolve_prod_strategy

# Form constraints control the functional form of messages during the product computation.
# There are two strategies for when to apply the constraint:
# - `FormConstraintCheckEach`: apply after each pairwise `prod` in `compute_product_of_two_messages`
# - `FormConstraintCheckLast`: apply once at the end in `compute_product_of_messages`

"""
    AbstractFormConstraint

The supertype of form constraints, which give a product of messages a chosen functional form
(see [`constrain_form`](@ref)). A constraint of another type works too, wrapped by
[`ReactiveMP.preprocess_form_constraints`](@ref) in a [`ReactiveMP.WrappedFormConstraint`](@ref);
subtyping it lets constraints be combined with `+` into a [`CompositeFormConstraint`](@ref).

A constraint implements [`constrain_form`](@ref), [`default_form_check_strategy`](@ref) and
[`default_prod_constraint`](@ref).
"""
abstract type AbstractFormConstraint end

"""
    FormConstraintCheckEach()

The check strategy that applies the form constraint after each pairwise product, inside
[`ReactiveMP.compute_product_of_two_messages`](@ref): `f(f(μ₁ μ₂) μ₃)`. It keeps every
intermediate product in the constrained form, where the product would otherwise grow or lose
its closed form.

See also [`FormConstraintCheckLast`](@ref), [`ReactiveMP.MessageProductContext`](@ref).
"""
struct FormConstraintCheckEach end

function Base.show(io::IO, ::FormConstraintCheckEach)
    print(
        io, get(io, :compact, false) ? "CheckEach" : "FormConstraintCheckEach()"
    )
    return nothing
end

"""
    FormConstraintCheckLast()

The check strategy that applies the form constraint once, to the whole product, at the end of
[`ReactiveMP.compute_product_of_messages`](@ref): `f(μ₁ μ₂ μ₃)`. It is the default of
[`ReactiveMP.MessageProductContext`](@ref), and the cheaper where the intermediate form does not
matter.

See also [`FormConstraintCheckEach`](@ref).
"""
struct FormConstraintCheckLast end

function Base.show(io::IO, ::FormConstraintCheckLast)
    print(
        io, get(io, :compact, false) ? "CheckLast" : "FormConstraintCheckLast()"
    )
    return nothing
end

"""
    FormConstraintCheckPickDefault()

The choice of the constraint's own check strategy, [`default_form_check_strategy`](@ref).
[`ReactiveMP.MessageProductContext`](@ref) resolves it when it is built, so a context's
`form_constraint_check_strategy` is [`FormConstraintCheckEach`](@ref) or
[`FormConstraintCheckLast`](@ref).
"""
struct FormConstraintCheckPickDefault end

"""
    default_form_check_strategy(form_constraint)

The check strategy `form_constraint` applies with by default, [`FormConstraintCheckEach`](@ref)
or [`FormConstraintCheckLast`](@ref). A constraint implements it; RxInfer calls it to build a
variable's [`ReactiveMP.MessageProductContext`](@ref), and a [`CompositeFormConstraint`](@ref)
requires its parts to agree.
"""
function default_form_check_strategy end

"""
    default_prod_constraint(form_constraint)

The product strategy for `BayesBase.prod` that `form_constraint` needs, such as
`BayesBase.GenericProd()`, which keeps a product with no closed form as a `ProductOf` for the
constraint to approximate. A constraint implements it; RxInfer calls it to build a variable's
[`ReactiveMP.MessageProductContext`](@ref), and a [`CompositeFormConstraint`](@ref) resolves its
parts' with `BayesBase.resolve_prod_strategy`.
"""
function default_prod_constraint end

"""
    constrain_form(constraint, distribution)
    constrain_form(constraint, context, distribution)

`distribution` in the form `constraint` imposes: the `f` of `q(x) = f(μ₁(x) μ₂(x))`. A
constraint implements it for the distributions it supports; the second form is called for a
[`ReactiveMP.WrappedFormConstraint`](@ref) with the context its
[`ReactiveMP.prepare_context`](@ref) prepared. A constraint that returns its input unchanged keeps
the product's log scale; one that returns something else leaves it undefined.

See also [`AbstractFormConstraint`](@ref), [`ReactiveMP.MessageProductContext`](@ref).
"""
function constrain_form end

"""
    constrain_form_logscale(constraint, distribution) -> (constrained, lognormaliser)
    constrain_form_logscale(constraint, context, distribution) -> (constrained, lognormaliser)

Return the result of [`constrain_form`](@ref) together with the log of the normaliser of
`distribution`, `log ∫ p(x) dx` for the density `p` that `logpdf` gives. The normaliser is
`nothing` if the constraint does not compute it, which is the default. A projection that computes
it, such as a Laplace approximation, implements this method, and the engine adds the normaliser
to the product's log scale. A product with no closed form, a `BayesBase.ProductOf`, then has a
defined log scale, which it otherwise lacks (see [`getlogscale`](@ref)). A
[`CompositeFormConstraint`](@ref) reports the sum of its parts' normalisers, or `nothing` if a
part changes its input without reporting a normaliser.

See also [`AbstractFormConstraint`](@ref).
"""
constrain_form_logscale(constraint, distribution) = (constrain_form(constraint, distribution), nothing)
constrain_form_logscale(constraint, context, distribution) = (constrain_form(constraint, context, distribution), nothing)

"""
    UnspecifiedFormConstraint()

The form constraint that constrains nothing, returning the distribution as it is: the default of
[`ReactiveMP.MessageProductContext`](@ref). Its check strategy is [`FormConstraintCheckLast`](@ref)
and its product strategy `BayesBase.GenericProd()`.
"""
struct UnspecifiedFormConstraint <: AbstractFormConstraint end

default_form_check_strategy(::UnspecifiedFormConstraint) =
    FormConstraintCheckLast()

default_prod_constraint(::UnspecifiedFormConstraint) = GenericProd()

constrain_form(::UnspecifiedFormConstraint, something) = something

"""
    ReactiveMP.WrappedFormConstraint(constraint, context)

A form constraint of a type that does not subtype [`AbstractFormConstraint`](@ref), with the
context its [`ReactiveMP.prepare_context`](@ref) returned. [`ReactiveMP.preprocess_form_constraints`](@ref)
builds it. [`constrain_form`](@ref), [`default_form_check_strategy`](@ref) and
[`default_prod_constraint`](@ref) forward to `constraint`, the first with the context when there
is one.
"""
struct WrappedFormConstraint{C, X} <: AbstractFormConstraint
    constraint::C
    context::X
end

struct WrappedFormConstraintNoContext end

"""
    ReactiveMP.prepare_context(constraint)

A context for `constraint`, computed once when it is wrapped and passed to every
`constrain_form(constraint, context, distribution)` call: a random number generator, a
precomputed quadrature, and so on. By default there is none, and `constrain_form(constraint,
distribution)` is called. A constraint that needs one adds a method.
"""
prepare_context(constraint) = WrappedFormConstraintNoContext()

constrain_form(wrapped::WrappedFormConstraint, something) =
    constrain_form(wrapped, wrapped.context, something)
constrain_form(
    wrapped::WrappedFormConstraint, ::WrappedFormConstraintNoContext, something
) = constrain_form(wrapped.constraint, something)
constrain_form(wrapped::WrappedFormConstraint, context, something) =
    constrain_form(wrapped.constraint, context, something)

constrain_form_logscale(wrapped::WrappedFormConstraint, something) =
    constrain_form_logscale(wrapped, wrapped.context, something)
constrain_form_logscale(wrapped::WrappedFormConstraint, ::WrappedFormConstraintNoContext, something) =
    constrain_form_logscale(wrapped.constraint, something)
constrain_form_logscale(wrapped::WrappedFormConstraint, context, something) =
    constrain_form_logscale(wrapped.constraint, context, something)

default_form_check_strategy(wrapped::WrappedFormConstraint) =
    default_form_check_strategy(wrapped.constraint)
default_prod_constraint(wrapped::WrappedFormConstraint) =
    default_prod_constraint(wrapped.constraint)

"""
    ReactiveMP.preprocess_form_constraints(constraints)

Form constraints as the engine takes them: an [`AbstractFormConstraint`](@ref) as it is, a tuple as
a [`CompositeFormConstraint`](@ref) of its elements, each preprocessed, and any other value
wrapped in a [`ReactiveMP.WrappedFormConstraint`](@ref) with its
[`ReactiveMP.prepare_context`](@ref).
"""
function preprocess_form_constraints end

preprocess_form_constraints(constraints::Tuple) =
    CompositeFormConstraint(map(preprocess_form_constraints, constraints))
preprocess_form_constraints(constraint::AbstractFormConstraint) = constraint
preprocess_form_constraints(constraint) =
    WrappedFormConstraint(constraint, prepare_context(constraint))

"""
    CompositeFormConstraint(constraints::Tuple)

Several form constraints applied in order, the output of each the input of the next. Combine
constraints with `+`, `a + b`, or give a tuple to [`ReactiveMP.preprocess_form_constraints`](@ref).
Its product strategy resolves its parts'.

# Throws

- `ErrorException` from [`default_form_check_strategy`](@ref) when its parts' default check
  strategies differ.
"""
struct CompositeFormConstraint{C} <: AbstractFormConstraint
    constraints::C
end

Base.show(io::IO, constraint::CompositeFormConstraint) =
    join(io, constraint.constraints, " :: ")

function constrain_form(composite::CompositeFormConstraint, something)
    return reduce(
        (form, constraint) -> constrain_form(constraint, form),
        composite.constraints;
        init = something,
    )
end

# The normalisers add up, each of its part's input: `nothing` from a part that changes its input
# without one makes the whole `nothing`, and one that leaves it unchanged adds nothing.
function constrain_form_logscale(composite::CompositeFormConstraint, something)
    form, total, known = something, nothing, true
    for constraint in composite.constraints
        constrained, lognormaliser = constrain_form_logscale(constraint, form)
        if lognormaliser === nothing
            known &= constrained === form
        else
            total = isnothing(total) ? lognormaliser : total + lognormaliser
        end
        form = constrained
    end
    return form, known ? total : nothing
end

# A tuple of parts, which is what the engine and RxInfer build, is unrolled, a statement per
# part with its own variables. The parts are of different types and each may change the type of
# the form, so the loop above infers neither, which boxed the tuple and its elements at every
# product of messages; a recursion over the tuple infers a short composite only.
@generated function constrain_form_logscale(composite::CompositeFormConstraint{C}, something) where {C <: Tuple}
    form(i) = Symbol(:form_, i)
    total(i) = Symbol(:total_, i)
    known(i) = Symbol(:known_, i)
    body = Expr(:block, :($(form(0)) = something), :($(total(0)) = nothing), :($(known(0)) = true))
    for i in 1:fieldcount(C)
        step = quote
            ($(form(i)), lognormaliser) = constrain_form_logscale(composite.constraints[$i], $(form(i - 1)))
            if lognormaliser === nothing
                $(known(i)) = $(known(i - 1)) & ($(form(i)) === $(form(i - 1)))
                $(total(i)) = $(total(i - 1))
            else
                $(known(i)) = $(known(i - 1))
                $(total(i)) = isnothing($(total(i - 1))) ? lognormaliser : $(total(i - 1)) + lognormaliser
            end
        end
        push!(body.args, step)
    end
    n = fieldcount(C)
    push!(body.args, :(return $(form(n)), $(known(n)) ? $(total(n)) : nothing))
    return body
end

function default_prod_constraint(constraint::CompositeFormConstraint)
    return mapfoldl(
        default_prod_constraint, resolve_prod_strategy, constraint.constraints
    )
end

function default_form_check_strategy(composite::CompositeFormConstraint)
    strategies = map(default_form_check_strategy, composite.constraints)
    if !(all(e -> e === first(strategies), TupleTools.tail(strategies)))
        error(
            "Different default form check strategy for composite form constraints found. Use `form_check_strategy` options to specify check strategy.",
        )
    end
    return first(strategies)
end

Base.:+(constraint::AbstractFormConstraint) = constraint

Base.:+(left::AbstractFormConstraint, right::AbstractFormConstraint) = CompositeFormConstraint((left, right))
Base.:+(left::AbstractFormConstraint, right::CompositeFormConstraint) = CompositeFormConstraint((left, right.constraints...))
Base.:+(left::CompositeFormConstraint, right::AbstractFormConstraint) = CompositeFormConstraint((left.constraints..., right))
Base.:+(left::CompositeFormConstraint, right::CompositeFormConstraint) = CompositeFormConstraint((left.constraints..., right.constraints...))
