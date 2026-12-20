## The sites of a random variable: cavity propagation

"""
    ReactiveMP.compute_site(policy, variable, index, message, cavity, previous) -> (site, outcome)

Compute the site of edge `index` of a [`RandomVariable`](@ref) activated with a site policy (see
[`RandomVariableActivationOptions`](@ref)). The site replaces the edge's inbound message in the
variable's products, that is, in its outbound messages and its marginal. It is the inbound message
projected against its cavity, `proj(message · cavity) / cavity`. The cavity is the product of the
sites of the other edges, which is the variable's outbound message on the same edge. This is
expectation propagation, or Laplace propagation when the projection is a Laplace approximation.

# Arguments

- `message`: the data of the inbound message;
- `cavity`: the product of the latest sites of the other edges, `missing` while none of them has
  a site;
- `previous`: the `outcome` of the edge's last site, `nothing` the first time. A projection can
  start from it.

# Returns

The site's data and an `outcome`, which can be any value and is carried by
[`ReactiveMP.AfterSiteComputationEvent`](@ref). A site of `missing` means that there is no site
yet, for example while the cavity is `missing`. The edge then contributes nothing to the products
until its next inbound message. A site of `nothing` means that the edge's site has not changed,
and the last one is sent again.

The engine does not implement a projection: an inference package defines a method for its policy.
RxInfer defines one for each of its cavity schemes, `LaplacePropagation()`,
`ExpectationPropagation()` and `NaturalGradientPropagation()`.
"""
function compute_site end

"""
    ReactiveMP.is_own_site(policy, message, site, outcome) -> Bool

Return whether a [`ReactiveMP.compute_site`](@ref) result is the inbound message itself, as it
is for a closed-form message, and not a projection against the cavity. The default is
`site === message`. A policy that returns a closed-form message in another representation adds a
method that returns `true` for it. A site that is its own message keeps the message's flags, and
the engine computes it only when something reads it. Before a projection, the engine brings the
sites of the other edges, which make up the cavity, up to date.
"""
is_own_site(policy, message, site, outcome) = site === message

"""
    ReactiveMP.seeded_cavity(policy, cavity, initial, waiting, degree) -> cavity

Return the cavity of a site while `waiting` of the other edges of a variable with `degree`
connections have no site yet, and the variable has an initial message `initial` (`μ(x)` in
`@initialization`). The result is `cavity` (`missing` while no other edge has a site) times
`initial^(waiting / (degree - 1))`. The first cavity of each edge is then the initial message
itself, for any degree, and the share of the initial message shrinks as the other edges' sites
arrive. The initial message enters the cavities only: the outbound messages and the marginal are
products of the sites alone.

The default returns `cavity` unchanged. As for [`ReactiveMP.compute_site`](@ref), an inference
package defines a method for its policy.
"""
seeded_cavity(policy, cavity, initial, waiting, degree) = cavity

# What the sites of a variable share: the initial message, if any, which edges have a site, and
# the edges themselves, so that a static one can be projected again (`refresh_static!`)
mutable struct SiteState
    initial::Any
    present::Vector{Bool}
    count::Int
    mappings::Vector{Any}
    sites::Vector{MessageObservable{AbstractMessage}}
    # the last edge, by index, whose inbound message is not clamped: its site starts a round
    last_dynamic::Int
    # how many mappings wait, hold a pending message, or have a static site, kept as each changes,
    # so that `refresh_waiting!`, `flush_pending!` and `refresh_static!` skip their scan of every
    # mapping when no other one needs it: with a scan per site, a variable of a few thousand edges
    # spent most of an iteration there
    waiting::Int
    pending::Int
    static::Int
end

SiteState(sites::Vector{MessageObservable{AbstractMessage}}) =
    SiteState(nothing, fill(false, length(sites)), 0, Any[], sites, 0, 0, 0, 0)

function mark!(state::SiteState, index, present::Bool)
    state.present[index] == present && return nothing
    state.present[index] = present
    state.count += present ? 1 : -1
    return nothing
end

# The cavity from the chain, and, while other edges have no site, the initial message for each.
# An initial marginal does not enter: a prior evaluated at its parents' means, as `FromPriors`
# gives, is far narrower than the belief, and its projections run away along a long chain.
function seeded(mapping, cavity)
    state = mapping.state
    initial = state.initial
    isnothing(initial) && return cavity
    d = length(state.present)
    waiting = d - state.count - (state.present[mapping.index] ? 0 : 1)
    waiting == 0 && return cavity
    return Message(seeded_cavity(mapping.policy, getdata(cavity), initial, waiting, d), false, true)
end

# The site of one edge, computed as the edge's inbound message arrives, against the cavity the
# variable's equality chain holds then: the product of the other edges' latest sites, from the
# chain's cached partial products. The sites are the chain's inputs and only an inbound message
# triggers a site, so the streams have no cycle, and the chain consumes the sites as it would the
# inbound messages: the outbound messages and the marginal are sent once each has new inputs. With
# the messages of an iteration arriving one by one, each site against the latest others, an
# iteration is a sweep of expectation propagation over the sites.
#
# Other wirings were tried and rejected. A site computed from the latest inbound and outbound
# messages of its edge (`combineLatestUpdates`) deadlocks: site k waits for a new outbound message
# k, which waits for new sites on the other edges, which wait for theirs. Firing on the inbound
# message and sampling the outbound one (`PushEachBut`) reads a cavity about an iteration old, a
# parallel schedule: 264 to 524 iterations where the sweep takes 4 to 12. And a separate stage
# that kept the sites and sent each product as a site changed grew as d³ per iteration in the
# number of connections d: one iteration of a logistic regression with 1000 observations took
# 117 s, against 0.34 s through the chain. A site is sent even when it has not changed: holding it
# back froze the consumers that fire once each of their inputs is new, such as a rule with two
# inputs.
#
# A raw message that is clamped, from a node whose inputs are all constants, arrives once, and its
# stream completes: its site, static, would keep the cavity of that moment, or wait for ever where
# it had none. So each round, as the last dynamic edge's message arrives, every static site is
# projected again against its cavity then (`refresh_static!`), and the chain and the marginal read
# each site's latest.
mutable struct SiteMapping{P, V, C, H}
    policy::P
    variable::V
    index::Int
    callbacks::C
    chain::H
    state::SiteState
    outcome::Any
    site::Message
    inbound::Any   # the last inbound message, `nothing` before the first
    projected::Bool # whether the site is a projection, or waits for one, rather than the message
    arrived::Any   # the last inbound message as it arrived, whose site is computed
    pending::Any   # an inbound message whose site no product has asked for yet, or `nothing`
    waiting::Bool  # whether the site is a projection computed while the edge had no cavity
end

SiteMapping(policy, variable, index, callbacks, chain, state = SiteState(chain.inputmsgs)) =
    SiteMapping(policy, variable, index, callbacks, chain, state, nothing, Message(missing, false, true), nothing, false, nothing, nothing, false)

function (mapping::SiteMapping)(inbound)
    mapping.arrived = inbound
    set_pending!(mapping, nothing)
    message = as_message(inbound)
    state, index = mapping.state, mapping.index
    if !is_clamped(message)
        state.last_dynamic = max(state.last_dynamic, index)
        index == state.last_dynamic && refresh_static!(state, index)
    end
    return compute_site!(mapping, message)
end

function compute_site!(mapping::SiteMapping, message::Message)
    chain, index, callbacks = mapping.chain, mapping.index, mapping.callbacks
    was_static = is_static(mapping)
    # a projection's cavity holds the other edges' latest sites
    refresh_waiting!(mapping.state, index)
    (isnothing(mapping.inbound) || mapping.projected) && flush_pending!(mapping.state, index)
    cavity = seeded(mapping, ChainOutboundMapping(index, chain)(nothing))
    return project_site!(mapping, message, cavity, mapping.outcome, was_static)
end

# A barrier: the cavity, a product read from the chain, and the edge's last outcome are inferred
# abstractly, so the projection and what follows it run behind a call that dispatches on their
# concrete types. Its arguments are heap objects; the policy, kept inline in the mapping, was
# copied to the heap for each run-time dispatch on it.
@noinline function project_site!(mapping::SiteMapping, message::Message, cavity::Message, previous, was_static::Bool)
    chain, index, callbacks = mapping.chain, mapping.index, mapping.callbacks
    span_id = generate_span_id(callbacks)
    @invoke_callback(callbacks, BeforeSiteComputationEvent(mapping.variable, index, message, cavity, span_id))
    site, outcome = compute_site(mapping.policy, mapping.variable, index, getdata(message), getdata(cavity), previous)
    @invoke_callback(callbacks, AfterSiteComputationEvent(mapping.variable, index, message, cavity, site, outcome, span_id))
    isnothing(outcome) || (mapping.outcome = outcome)
    mapping.inbound = message
    # the inbound message's own flags where it is its own site; a projection is clamped only
    # where both are, and initial where both are clamped or initial, as a rule's output is
    mapping.site = if isnothing(site)
        mapping.site
    elseif ismissing(site)
        mapping.projected = true
        Message(missing, false, true)
    elseif is_own_site(mapping.policy, getdata(message), site, outcome)
        mapping.projected = false
        Message(site, is_clamped(message), is_initial(message), getannotations(message), nothing)
    else
        mapping.projected = true
        clamped = is_clamped(message) && is_clamped(cavity)
        Message(site, clamped, !clamped && is_clamped_or_initial(message) && is_clamped_or_initial(cavity))
    end
    set_waiting!(mapping, mapping.projected && !has_data(cavity))
    now_static = is_static(mapping)
    was_static == now_static || (mapping.state.static += now_static ? 1 : -1)
    mark!(mapping.state, index, has_data(mapping.site))
    # the chain's products that hold this edge's site are stale, whichever of its streams have
    # subscribers
    ChainInvalidationCallback(index, chain)(nothing)
    return mapping.site
end

# Typed by its element, so that the marginal's product is called with a concrete type: a `map`
# gave a vector of whichever messages it held
function latest_sites(sites, messages)
    latest = Vector{AbstractMessage}(undef, length(sites))
    for (k, (site, message)) in enumerate(zip(sites, messages))
        latest[k] = something(getrecent(site), message)
    end
    return latest
end

# Every site that was computed while its edge had no cavity, computed again once the other
# edges' sites give it one. A message that arrived before any other edge had a site waits, or
# passes as it is, until then; one that does not arrive again, as when nothing upstream changes,
# would otherwise wait for ever. Its message is recorded as pending, so that, as any site, it is
# computed when a product reads it or before another edge's projection, whose cavity holds it.
function refresh_waiting!(state::SiteState, trigger)
    any_other(state, trigger, state.waiting, mapping -> mapping.waiting) || return nothing
    for (k, other) in enumerate(state.mappings)
        (k == trigger || !other.waiting || isnothing(other.arrived)) && continue
        has_data(ChainOutboundMapping(k, other.chain)(nothing)) || continue
        set_waiting!(other, false)
        isnothing(other.pending) && set_pending!(other, other.arrived)
    end
    return nothing
end

# Every static site, a projection of a clamped message, projected again against its cavity now,
# and sent as an initial message
function refresh_static!(state::SiteState, trigger)
    any_other(state, trigger, state.static, is_static) || return nothing
    for (k, other) in enumerate(state.mappings)
        (k == trigger || isnothing(other.inbound) || !other.projected || !is_clamped(other.inbound)) && continue
        site = compute_site!(other, other.inbound)
        other.site = Message(getdata(site), false, true)
        next!(state.sites[k].subject, other.site)
    end
    return nothing
end

# An inbound message is recorded as it arrives, and its site computed then if a product reads the
# site's stream; otherwise only before a projection of another edge, whose cavity holds it, so
# that a site nothing needs, such as a rate's beside a closed likelihood, costs nothing
record_pending!(mapping::SiteMapping, inbound) = (inbound === mapping.arrived || set_pending!(mapping, inbound); nothing)

function flush_pending!(state::SiteState, trigger)
    any_other(state, trigger, state.pending, mapping -> !isnothing(mapping.pending)) || return nothing
    for (k, other) in enumerate(state.mappings)
        (k == trigger || isnothing(other.pending)) && continue
        next!(state.sites[k].subject, other(other.pending))
    end
    return nothing
end

# The three flags the refreshes look for, set together with their counts in `SiteState`
function set_waiting!(mapping::SiteMapping, waiting::Bool)
    mapping.waiting == waiting || (mapping.state.waiting += waiting ? 1 : -1)
    mapping.waiting = waiting
    return nothing
end

function set_pending!(mapping::SiteMapping, pending)
    isnothing(mapping.pending) == isnothing(pending) || (mapping.state.pending += isnothing(pending) ? -1 : 1)
    mapping.pending = pending
    return nothing
end

is_static(mapping::SiteMapping) = !isnothing(mapping.inbound) && mapping.projected && is_clamped(mapping.inbound)

# Whether a mapping other than the trigger has the flag that `count` mappings have
function any_other(state::SiteState, trigger, count, flag)
    count == 0 && return false
    own = 1 <= trigger <= length(state.mappings) && flag(state.mappings[trigger])
    return count > own
end

Base.map(::Type{Message}, mapping::M) where {M <: SiteMapping} =
    Rocket.MapOperator{Message, M}(mapping)

has_data(value) = !ismissing(getdata(value))

# The sites of a variable with `d > 1` connections: the equality chain over them, with the
# variable's outbound messages and marginal as its products. A product still `missing`, every
# site it holds waiting, is not sent.
function activate_sites!(randomvar, options::RandomVariableActivationOptions, d)
    callbacks = options.prod_context_for_marginal_computation.callbacks
    sites = [MessageObservable(AbstractMessage) for _ in 1:d]
    chain = EqualityChain(sites, options.stream_postprocessor, randomvar, options.prod_context_for_message_computation)
    state = SiteState(sites)
    randomvar.sites = state
    for index in 1:d
        mapping = SiteMapping(options.site_policy, randomvar, index, callbacks, chain, state)
        push!(state.mappings, mapping)
        connect!(sites[index], randomvar.input_messages[index] |> map(Message, mapping))
        # every inbound message is recorded, whether or not a product reads the site: each site is
        # in the other edges' cavities, which a schedule that never asks for this edge's outbound
        # messages, nor the marginal, would otherwise leave at their seeds
        subscribe!(randomvar.input_messages[index], lambda(AbstractMessage; on_next = inbound -> record_pending!(mapping, inbound)))
    end
    products = [MessageObservable(Message) for _ in 1:d]
    initialize!(chain, products)
    foreach(index -> connect!(randomvar.output_messages[index], products[index] |> filter(has_data)), 1:d)
    # each site as the chain reads it, its latest: a static site's stream completes with its
    # message's, and is projected again after that (`refresh_static!`)
    marginals = collectLatest(AbstractMessage, Marginal, sites, (messages) -> _compute_marginal_from_messages(randomvar, options, latest_sites(sites, messages)), reset_vstatus)
    set_stream_of_marginals!(randomvar, postprocess_stream_of_marginals(options.stream_postprocessor, marginals |> filter(has_data)))
    return nothing
end
