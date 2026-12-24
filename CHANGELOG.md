# Changelog

All notable changes to ReactiveMP.jl will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [7.2.0] - 2026-12-24

### Added
- `ReactiveMP.resolve_dependencies` is public and documented. It gives the inputs of a node's
  outbound message, for a declaration of dependencies or for the default scheme, without
  activating the node.

## [7.1.2] - 2026-12-21

### Changed
- A product of messages allocates less, and a variable with sites much less. Values that
  the engine passes through calls dispatched at run time were copied to the heap at each call,
  and no longer are:
  - `constrain_form_logscale` of a `CompositeFormConstraint` applies its parts with `foldl`
    (which unrolls tuples via `Base.afoldl`). The loop inferred neither the parts nor the form,
    and now a composite of constraints of different types is inferred and allocates nothing.
    RxInfer gives every random variable such a composite, so this applies to every model.
  - `ReactiveMP.EqualityChain` and `ReactiveMP.MessageProductContext` are `mutable` with constant
    fields, so each is one heap object. Their fields and constructors are unchanged, but two
    contexts built from equal arguments are no longer `===`.
  - The site of an edge is computed behind one call that dispatches on the message, the cavity
    and the last outcome, so the site policy is not copied for `compute_site` and `is_own_site`.
  - The latest sites of a variable are collected in a vector of `AbstractMessage`, so the
    marginal's product is called with one concrete type whichever messages it holds.
  - A chain multiplies its two partial products directly, without a fold, and shares one
    `missing` message for the products it has not computed.

  On RxInfer's Bayesian neural network example under `NaturalGradientPropagation` (100 batches
  of 20 points, 20 iterations each), training takes 4.7 s instead of 7.9 s and allocates 2.8 GB
  instead of 6.1 GB, with the same posterior. This is measured together with RxInfer's matching
  change to its projection form constraint.

### Fixed
- The documentation builds again. MessagePassingRulesApproximations 1.1 moved its code into
  `ExpectationApproximations.MPRACompat` and now re-exports it, and its published inventory
  lists the names under that module. The migration guide now links to them by those names,
  such as `ExpectationApproximations.MPRACompat.Unscented`.
- The dissertation's page on TU/e's research portal has moved, and the README and the
  documentation's introduction link to its new address.

## [7.1.1] - 2026-12-02

### Fixed
- A variable with sites no longer scans all of its edges each time it computes a site. Its
  `SiteState` counts the edges that wait for a cavity, hold a pending message, or have a static
  site, and `refresh_waiting!`, `flush_pending!` and `refresh_static!` scan only when another
  edge needs them. A variable of d edges cost O(d²) per iteration before: on a Poisson regression
  whose coefficients have 5191 edges, under `NaturalGradientPropagation()`, three iterations take
  2.4 s instead of 5.9 s, with the same posterior.

## [7.1.0] - 2026-11-30

### Added
- Rule fallbacks are called through MessagePassingRulesBase's `call_fallback` and
  `call_energy_fallback`, which also pass the node's algorithm and rule context. A fallback is now
  also asked for a joint marginal or an average energy that has no rule. A fallback that is a
  function of three arguments is still asked about messages only. `NodeFunctionRuleFallback`
  computes the average energy of a mean-field node with the rule context's `expectation` backend.
  `MarginalMapping` takes a `rulefallback`, and the events report the fallback as the `rule` of a
  message, joint marginal or average energy it computed.
- The engine supplies the service `expectation`, which is `nothing` unless the context sets one,
  so that the engine's services are MessagePassingRulesBase's `DEFAULT_CONTEXT_SERVICES`.
- A rule fallback can declare the log scale of its message by returning
  `with_logscale(message, logscale)`. The engine unwraps it with MessagePassingRulesBase's
  `unwrap_fallback`. A joint marginal drops the log scale.
- `constrain_form_logscale(constraint, distribution)`, which returns the result of a form
  constraint's `constrain_form` together with the log of the normaliser of its input, or
  `nothing` by default. A product with no closed form, a `ProductOf`, now records the sum of its
  sides' log scales (with the cause `:unnormalised_product`), and a projection that computes the
  normaliser adds it, so the log scale is defined.
- `DampingPostprocessor(β)`, a stream postprocessor that mixes each outbound message with the
  previous message of its stream through `ReactiveMP.damp`. The new extension on
  ExponentialFamily.jl mixes two members of one exponential family in natural parameters. A
  damped message has an undefined log scale with the cause `:damping`.
- A node whose form is a function, such as `+`, `-`, `*` or `dot`, and that is created without
  `nodefn` now computes that function. `getnodefn(node, Target(:out))` returns it, with the
  inputs in the order the node declares them, so a rule fallback can pull messages back through
  it as it does through a Delta node.
- `rand([rng,] marginal[, dims...])` samples from a `Marginal`'s distribution, so a posterior
  kept with its log scale (RxInfer's `logscales = true`) samples like one without.
- The events `AfterMessageRuleCallEvent`, `AfterMarginalRuleCallEvent` and
  `AfterFactorBoundFreeEnergyEvent` have an `outcome` field: what the rule fallback declared with
  MessagePassingRulesBase's `with_outcome` about how it computed the result, or `nothing`. The
  constructors without it still work.
- Cavity propagation, the engine side of expectation propagation and Laplace propagation.
  `RandomVariableActivationOptions` has a fourth field, `site_policy` (`nothing` by default; the
  three-argument constructor is unchanged). A random variable activated with a site policy keeps
  one site per edge, computed by
  `ReactiveMP.compute_site(policy, variable, index, message, cavity, previous)`: the inbound
  message projected against its cavity. The cavity is the product of the other edges' sites,
  which is the variable's outbound message on that edge. The sites are the inputs of the
  equality chain. A site is computed when its inbound message arrives, against the cavity the
  chain holds at that moment, and the outbound messages and the marginal are products of the
  sites, sent as they are without sites. When the messages arrive in order, an iteration is one
  sweep over the sites and costs as much as the chain: linear in the number of connections. The
  events `BeforeSiteComputationEvent` and `AfterSiteComputationEvent` report each site to the
  callbacks of the marginal's product context. The engine does not implement a projection; an
  inference package, such as RxInfer, provides the policy.
  - A site that no product and no marginal reads is computed just before another edge's
    projection, whose cavity contains it, from the inbound message recorded when it arrived. A
    site's cavity is therefore up to date whatever the inference reads, and a site that nothing
    needs is not computed. `ReactiveMP.is_own_site(policy, message, site, outcome)`, by default
    `site === message`, tells the engine that a site is the message itself, for example a
    closed-form message in another representation, which needs no cavity.
  - An initial message, set with `set_initial_message!`, is also the first cavity of every edge.
    While some other edges have no site, the cavity counts each of them as the initial message
    raised to the power `1/(d - 1)`, through
    `ReactiveMP.seeded_cavity(policy, cavity, initial, waiting, degree)`. This lets a variable
    whose edges all carry raw messages start.
  - A raw message from a node whose inputs are all constants arrives once, clamped, and its
    stream completes. Its site is projected again in each round, when the last edge with a
    message that is not clamped receives one, and the chain and the marginal read the latest
    version of each site.
- `FactorBoundFreeEnergy(cavity = true)`, a node's free-energy term under cavity propagation. For
  a node with no rules under its algorithm, the term is the rule fallback's energy, computed from
  the node's inbound messages (the cavities) and its variables' marginals, which
  `call_energy_fallback` receives as the rule arguments `m` and `q`, minus the entropies of the
  point masses. Every other node's term is the Bethe term. `bethe_free_energy(...; cavity = true)`
  uses these terms and emits once per iteration, as the Bethe free energy does. The sum is
  expectation propagation's free energy, which is not a bound.

### Changed
- Requires MessagePassingRulesBase 1.2, BayesBase 1.7 and StandardMessagePassingRules 1.1.
- A node that folds its static inputs into its function but has no static inputs keeps its
  function unchanged, instead of a `StaticFold` with no static inputs, so that rules can dispatch
  on it. For example, `getnodefn` of such a `DeltaFn{typeof(exp)}` returns `exp`.

## [7.0.3] - 2026-11-23

### Fixed
- A factor node with two or more joint clusters no longer stalls: a joint activated before another kept reading a placeholder stream that the later activation replaced, so it never received the other joint's marginal and inference stopped after the initial values. Activation now connects each joint's stream instead of replacing it. The bug was in v6 too.

## [7.0.2] - 2026-11-03

### Fixed
- Make the `Message` and `Marginal` doctests independent of how Distributions prints distributions, which changed in Distributions v0.25.133.

## [7.0.1] - 2026-10-23

### Fixed
- Skip Reactant rewriting of `group_length` so nodes with grouped interfaces compile without walking their message streams.

### Changed
- The integration test runs RxInfer's `main` (RxInfer 6) on this checkout of ReactiveMP, which it develops, instead of RxInfer's v7 branch through `[sources]`.
- The README's installation section: RxInfer first, then the engine on its own, then the rule packages, each in a step of its own.

## [7.0.0] - 2026-10-19

ReactiveMP 7 is a new rule system for the engine. Nodes and rules are declared with
[MessagePassingRulesBase](https://github.com/ReactiveBayes/MessagePassingRulesBase.jl), and the
engine holds no rules of its own: they live in registered packages, one for the standard nodes and
one for each other node. Code that defines nodes or rules needs porting; the
[migration guide](https://reactivebayes.github.io/ReactiveMP.jl/stable/migration-guides/v6-to-v7/)
walks through it, from what moved where to a checklist for a mechanical port. Models that only use
nodes and rules from the packages run as before.

### Breaking

- Nodes and rules are declared with MessagePassingRulesBase's keyword macros,
  `@define_factor_node`, `@define_message_update_rule`, `@define_marginal_update_rule` and
  `@define_average_energy`, in place of `@node`, `@rule`, `@marginalrule` and `@average_energy`.
  Rules are called with `@call_message_update_rule`, `@call_marginal_update_rule` and
  `@call_average_energy`, which return a `RuleResult`: `getresult` is the value, `getlogscale` its
  log scale.
- The rules live in packages of their own, each in its repository `ReactiveBayes/<Package>.jl`:
  StandardMessagePassingRules (the distributions, arithmetic, logic, the mixtures and Probit), and
  Delta, GaussianCoupling, Autoregressive, SoftDot, ContinuousTransition, Polya, BIFM, Flow,
  DiscreteTransition and GCV. Loading a package is enough for the engine to find its rules.
  PolyaMessagePassingRules is GPL-3; every other package is MIT.
- A node's `meta` is replaced by an algorithm, such as `ARVMP`, `CTVMP`, `GCVApproximation`,
  `ProbitEP`, `DeltaApproximation` or `FlowApproximation`, and by services in the rule context
  (`ctx.rng`, `ctx.matrix_correction`), given with the activation option `context`.
- Functional dependencies are replaced by dependency declarations (`@define_dependencies`,
  `dependencies = …` on a node), which may extend the default scheme with `default`.
- `factornode` takes its interfaces and its factorisation by name, `(:out, x)` and
  `((:out, :μ), (:v,))`, and `FactorNodeActivationOptions` takes keywords.
- A log scale is part of a message, `Message{D, L}` and `Marginal{D, L}`, tracked with the
  activation option `logscales = true`, in place of `LogScaleAnnotations`.
- The Delta node takes three methods: `Unscented()`, `Linearization()` and, once
  ExponentialFamilyProjection is loaded, `CVIProjection()`. `CVI`, `ProdCVI`, `LaplaceApproximation`,
  `ImportanceSamplingApproximation`, `GaussLaguerreQuadrature` and the spherical-radial cubature
  are gone.
- `+` takes any number of terms, its interfaces `out` and the group `in`, so `a + b + c` is one
  node; `ManyPlus` is gone.
- Several rules and average energies are corrected where v6's were wrong, and a few run under
  slightly different conditions: the migration guide's *Behaviour that changed* lists every one.
- Julia 1.10 or later is required.

### Added

- Rule fallbacks: the activation option `rulefallback`, such as `NodeFunctionRuleFallback()`,
  gives the message where no rule matches, computed from the node's log-density.
- The rule context is open: any `NamedTuple` given with the activation option `context` reaches the
  rules as `ctx.name`, and the engine checks a rule's declared services as it resolves it.
- Engine diagnostics, off by default (`EngineDiagnostics`): purity, in-place forms and checked
  buffers of the rules a model runs.
- Tracing: the callbacks receive every rule call, every marginal rule call and every term of the
  free energy, with the rule that ran; with no handler listening, nothing is built.
- The activation option `initial_messages`, a node's default initial messages, and
  `MarginalRelaxation`, which starts factorisations whose clusters wait on each other.
- Scratch space and in-place forms for rules, and checks of a rule's inputs (`args_check`,
  `RuleInputError`); a `RuleNotFoundError` lists the near misses and what to try.
- Rich displays: a node, a rule, a rule's result or a dependency declaration draws itself in
  notebooks and the documentation, and `drawing(x)` gives the drawing as SVG.
- `ReactiveMPReactantExt`: graphs build untraced under Reactant, so a model compiled with Reactant
  runs its rules traced (partial Reactant support; see EnzymeAD/Reactant.jl#3506).
- New documentation: concepts, an example node every page runs, and the v6 → v7 migration guide.

### Changed

- The integration test runs RxInfer's suite on the latest Julia only; the root suite covers every supported version.
- The code is formatted with Runic, checked in CI by the workflow *Format* (`make format` fixes a diff), in place of JuliaFormatter and its pull requests that applied the formatting.
- The engine runs faster than v6 on the models measured, and the free energy's average energies
  resolve their rule at compile time.
- `FormConstraintCheckLast` applies once to each outbound message, as documented.
- A message or marginal that nothing may annotate shares one frozen, empty `AnnotationDict`, and
  span ids come from a counter instead of `uuid4()`.

### Removed

- The v6 rule macros and every node's rules from the engine (now in the rule packages), `ManyPlus`,
  and the Delta methods listed above.

## [6.6.0] - 2026-09-25

### Added
- A new `ManyPlus` node represents a sum with one factor and no intermediate sum variables, simplifying message initialization in RxInfer. Supports scalar Gaussian and fixed `PointMass` inputs, observed or fixed outputs, sum-product message rules, and deterministic joint-belief free-energy scoring. See the node documentation for constructing models with mixed random and fixed inputs or an observed sum.

## [6.5.0] - 2026-09-03

### Added
- A new exported `GaussianCoupling` factor node with potential `φ(out, in, a) = exp(out ⋅ a ⋅ in)`, the pairwise edge potential of Gaussian Belief Propagation ([Shental et al., arXiv:0810.1119](https://arxiv.org/abs/0810.1119)), where `a = -A[i, j]`. Combined with `NormalWeightedMeanPrecision(b[i], A[i, i])` self-potentials it expresses the solution of `A x = b` as message passing. Adds the node definition (`@node GaussianCoupling Stochastic [out, in, a]`), the average energy, the `:out`/`:in` message rules, the `:out_in` joint marginal rule and a documentation page. Only the structured factorization `q(out, in) q(a)` is supported, which is applied automatically when `a` is a constant. The potential is not integrable on its own: the `:out`/`:in` messages are improper Gaussians with negative precision, and the joint marginal is proper only when `w_out ⋅ w_in > a²`. Per the paper, the inferred means are exact when `A` is strictly diagonally dominant (or `ρ(|I - A|) < 1`), but the inferred variances are exact only on acyclic graphs — on graphs with cycles they are walk-sum approximations of `diag(inv(A))`.

## [6.4.1] - 2026-08-18

### Changed
- The invalid-observation error added in 6.4.0 now names the third legitimate option instead of only two. It presented "a real number, an array of real numbers, or a `UniformScaling`" or `missing`, but a custom node may be defined over data that has no moments at all — text, symbols, a struct — and is fed by wrapping the value in a `PointMass` explicitly, which routes through the deliberately unvalidated `new_observation!(::DataVariable, ::PointMass)` method. That path was intentional from the start yet documented nowhere, so anyone with a genuinely non-numeric observation was told their model was wrong when it wasn't (this is exactly how the RxInfer "Large Language Models" example, whose rules dispatch on `PointMass{<:String}`, broke on 6.4.0). The error now shows the wrap, and states the price of it: such a `PointMass` has no `variate_form`, hence no `mean`/`var`/`logpdf`, so only rules dispatching on its concrete type and reading the payload with `BayesBase.getpointmass` can consume it. `Distribution` payloads deliberately do *not* get the hint — `PointMass(Beta(1, 1))` is not what anyone means, and suggesting it would route a real mistake around the guard — and keep the existing "point values, not beliefs" note. Also documented in the `new_observation!` docstring and in a new "Non-standard observations" section of the Variables page, cross-referenced from "Adding a custom node" and the inference lifecycle. Message text and documentation only; the accepted set of payloads is unchanged ([#588](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/588))

## [6.4.0] - 2026-08-11

### Added
- Test coverage for the `GCV` message rule family, which previously had none — `grep -rn GCV test/` matched nothing, and the only GCV test file exercised the `ExponentialLinearQuadratic` distribution and `prod` without ever calling a message rule. New `test/rules/gcv/` covers `:y`, `:x`, `:z`, `:κ` (mean-field and structured variants), the `:y_x` joint marginal, and both `@average_energy` methods, with expected values derived in-source from the node's likelihood `N(y | x, exp(κz + ω))` rather than captured as golden numbers. Includes cross-method invariants that need no reference values at all: structured variants must reduce to their mean-field siblings at zero `y`–`x` covariance, `:y` and `:x` must agree under the node's `y ↔ x` symmetry, `:κ` and `:z` must agree under `κ ↔ z`, and the joint marginal's off-diagonal coupling must be the reciprocal of the variance the `:y` rule adds. GCV assertions go from 57 (distribution only) to 416 ([#626](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/626))
- Strengthened the weakest assertions in the mixture-node dependency tests. `collect_latest_marginals` returns a `(Val{names}, observable)` pair, and the tests asserted only `marg_names isa Val` and `!isnothing(marg_obs)` — which a transposed, truncated or wrongly-named tuple would satisfy, even though those names are what rule dispatch keys off. They now assert the exact name tuples, and the `of(nothing)` streams are subscribed to so the test confirms they actually *emit* rather than merely that an object was returned ([#629](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/629))
- `rtol` option for `@test_rules` / `@test_marginalrules`, accepted in the same spellings as `atol` (a single number or an array of `Type => value` pairs) and forwarded to `isapprox` alongside `atol`. This makes it possible to test rules whose inputs are very large or very small, where a fixed absolute tolerance is either meaninglessly loose or impossible to satisfy. The default is `0` for every float type, which reproduces `Base.isapprox`'s own behaviour when a positive `atol` is supplied, so existing test invocations are numerically unchanged. Set `atol = 0` explicitly to test purely relatively ([#573](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/573))
- Linking a `DataVariable` to a variable whose marginal is not a `PointMass` (e.g. a `RandomVariable`) now raises an informative error naming each offending argument by position and type, explaining that a linked data variable is a deterministic function of observed point values, and pointing at the alternatives. Previously this surfaced as a bare `MethodError: no method matching __apply_link(...)`, which named only an internal helper ([#634](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/634))
- `new_observation!` now rejects observation values that cannot be represented as a `PointMass` with an informative error naming the offending type, the accepted types, and `missing` as the likely intent. `PointMass` defines `variate_form` — and hence a usable `mean` — only for real numbers, arrays of real numbers and `UniformScaling`; wrapping anything else produced a `PointMass` that constructed fine but whose `mean` recursed between `Statistics.mean(itr)` and `BayesBase.mean(fn, ::PointMass)` until the stack overflowed. Passing `Uninformative()` in a data tuple where `missing` was meant therefore failed with a ~40,000-frame `StackOverflowError` that named neither the variable nor the mistake. Distributions get an additional note explaining that data variables hold observed point values rather than beliefs ([#588](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/588))

### Changed
- The 2-interface `DiscreteTransition(:in)` rule for `PointMass` inputs now uses `softmax!` like the twenty sibling rules in the same file, instead of `exp.` followed by `normalize!`, and two lines of unreachable code after its `return` have been removed. Output is unchanged — `clamplog` bounds the log values from below and the `probvec`-weighted average pulls them toward zero, so both formulations agree on any reachable input; this is a dead-code and consistency cleanup, not a bug fix ([#627](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/627))
- Rewrote the stale `# calculate marginals of input WRONG` marker in `src/rules/bifm/in.jl` to `# calculate the marginal of the input`. The marker was appended by the 2021 commit that *fixed* that rule (`edf799f4`, "fix BIFM input update rule"), most likely as a note that the previous formulation had been wrong, and read as a standing warning that the current rule is defective. Comment only — no behaviour change, and no claim either way about the rule's correctness ([#638](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/638))
- Pinned the formatter toolchain so CI and local runs cannot disagree. `scripts/Project.toml` had no compat bound on `JuliaFormatter`, `scripts/Manifest.toml` was gitignored, `scripts_init` ran `Pkg.update()` on every `make format` / `make check-format`, and `FormatCheck.yml` specified no Julia version — so which formatter (and which Julia, which matters because `JuliaFormatter` parses via `JuliaSyntax`) you got depended only on when you last ran the command. Now: `JuliaFormatter = "~2.12"` compat, `scripts/Manifest.toml` tracked, `Pkg.update()` moved out of `scripts_init` into a new `make scripts_update` target, and `FormatCheck.yml` pinned to Julia 1.12. Verified reproducible by instantiating the two files alone under an isolated depot
- `ImportanceSamplingApproximation` now warns (once per session) when it falls back to the proposal distribution's own moments, instead of substituting them silently. The fallback returns a confident-looking answer that never saw the target, so it should be visible ([#631](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/631))
- Documented that `ImportanceSamplingApproximation` is **not reentrant**: its sample and weight buffers are preallocated and overwritten in place, so an integrand `g` that itself calls `approximate_meancov` with the same approximation object silently corrupts the outer result. This is a reentrancy constraint, not a thread-safety one — ReactiveMP's schedulers are `@async` coroutines on a single thread ([#637](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/637))

### Removed
- Dead `d_logf` gradient closure in `LaplaceApproximation`'s `approximate_meancov`, which was constructed but never used ([#635](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/635))

### Fixed
- `ImportanceSamplingApproximation`'s effective sample size is now computed with the scale-invariant `(Σwᵢ)²/Σwᵢ²` instead of `1/Σwᵢ²`. The latter is only valid for weights that already sum to one, but at that point the buffer holds raw unnormalised `g(z)` values, so the `n_eff < N/10` resampling threshold depended on the absolute magnitude of `g` rather than on how uneven the weights were — rescaling `g` by a constant, which cannot change the estimate, switched resampling on or off, and perfectly uniform weights of value 1 gave `n_eff = 1/N` and triggered resampling ([#637](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/637))
- `ImportanceSamplingApproximation` no longer throws from inside resampling on degenerate weights. `sample!` rejects all-zero weights (`ArgumentError: all weights are zero`) and non-finite weights (`ArgumentError: weights cannot contain Inf or NaN values`); reaching it with either pre-empted the existing degenerate-estimate fallbacks and turned a handled case into a hard failure. Resampling is now skipped when the weights are not resamplable ([#637](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/637))
- `ImportanceSamplingApproximation`'s degenerate-estimate guard now also covers `isinf(v)` and `isnan(v)`; previously only the mean was checked for being non-finite, so an infinite variance escaped into the returned moments ([#637](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/637))
- `LaplaceApproximation`'s `approximate_meancov` returned a **negated covariance for every input**, not just pathological ones. It computed `-cholinv(H)` from the Hessian `H` of the log-density at the mode. `-(H⁻¹)` and `(-H)⁻¹` agree in exact arithmetic, but `cholinv` factorizes via Cholesky, which is only defined for positive-definite input — and at a maximum `H` is negative-definite. Passing it directly does not raise; it silently returns a matrix that is not `H⁻¹`, so the sign flip was not compensated and the result was negative-definite. It now negates before inverting, giving `(-H)⁻¹`. Verified against the closed-form Gaussian-product answer, for which the Laplace approximation is exact. `LaplaceApproximation` had no test coverage at all, which is why this went unnoticed ([#635](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/635))
- `LaplaceApproximation` now rejects a stationary point that is not a strict local maximum instead of returning an invalid Gaussian. `Optim.converged` only reports that the optimizer stopped moving, so for a non-log-concave integrand it could settle on a saddle point or flat region where the negated Hessian is not positive-definite. The error names the offending matrix and suggests approximation methods that do not assume local concavity ([#635](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/635))
- A zero-covariance inbound message no longer crashes the `DeltaFn(:ins)` joint marginal rules. `unscented_statistics`' zero-covariance fallback returned `nothing` for the cross-covariance — "not computed" rather than a degenerate value of the same kind as the zeros beside it — and the marginal rules feed that third return value straight into `smoothRTS`, failing with `MethodError: no method matching *(::Nothing, ::Float64)`. It now returns a genuine zero cross-covariance, which is both correct (a deterministic input has zero covariance with anything) and type-stable with the non-degenerate path ([#630](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/630))
- `smoothRTS` now short-circuits when the forward output covariance is singular or non-finite, returning the forward inbound statistics unchanged. A deterministic node output cannot be revised by the backward message, so that *is* the smoothed marginal. Previously `cholinv(V_tilde)` on a zero covariance returned `Inf` rather than raising, so `D_tilde = C_tilde * W_tilde` evaluated to `0 * Inf = NaN` and a silently corrupted marginal propagated. This affects both the `Unscented` and `Linearization` delta-node paths ([#630](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/630))
- Documented the buffer-reuse contract of the multivariate `getpoints` generators for `GaussHermiteCubature` and `SphericalRadialCubature`. Both write every cubature point into a single preallocated vector and yield that same object each iteration, so `collect(getpoints(...))` returns one buffer repeated — silently wrong cubature with no error — and `map(copy, getpoints(...))` is required to materialize independent points. The reuse is intentional and load-bearing: `approximate_meancov` mutates the yielded point in place rather than allocating, so the sharing runs in both directions. Behaviour is unchanged; the contract is now stated in docstrings and pinned by tests ([#633](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/633))
- Documented that `==` on `Message` and `Marginal` compares `data`, `is_clamped` and `is_initial` but deliberately **not** `annotations`, so two messages carrying the same distribution are equal even when their `:logscale` differs. Annotations describe how a message was computed rather than the belief it represents; callers needing annotation-sensitive equality should compare `getannotations` explicitly. Added to both docstrings with runnable doctests and to the message library page; behaviour is unchanged ([#632](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/632))
- The `GCV` node's effective noise precision `⟨e^{-(κz+ω)}⟩` is now computed by summing the two log-exponents instead of multiplying `A = ⟨e^{-ω}⟩` by `B ≈ ⟨e^{-κz}⟩`. Either factor can overflow or underflow *on its own* while the product is perfectly representable, and the failure mode is a silent `NaN` rather than a large number: with `log A = +800` and `log B = -800`, `A = Inf` and `B = 0`, so `A · B` is `NaN` where the true value is `1`. That `NaN` reached the `:y`/`:x` messages, the `:y_x` joint marginal's precision matrix, and both `@average_energy` methods — i.e. a corrupted Bethe free energy. Values in ordinary ranges are unchanged (the full GCV suite passes identically). A variance that genuinely exceeds `floatmax` still returns `Inf`, which is the correct answer ([#624](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/624))
- `InputArgumentsAnnotations` no longer records rule executions that never contributed to a message. `_merge_input_arguments` merged by `push!`/`append!`/`pushfirst!`-ing into one operand's `mappings` vector and returning that same object, but the operand is owned by a `Message` that `EqualityChain` caches and reuses across several all-but-one outbound products. The second product therefore saw a record that had already grown from the first, so the stored trace accumulated entries from unrelated products. Merging is now copy-on-write: it builds a fresh `ProductInputArgumentsRecord` and leaves both operands untouched. This affects only the diagnostic trace returned by `get_rule_input_arguments`, never the messages themselves, and only when `InputArgumentsAnnotations` is enabled ([#622](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/622))
- A `missing` message no longer crashes when `LogScaleAnnotations` is enabled. `MessageMapping` short-circuits to `missing` without running the rule when any input is `missing` (the mechanism behind `new_observation!(datavar, missing)`), but it still invoked the post-rule annotation processors afterwards. `LogScaleAnnotations.post_rule_annotations!` only defaults `:logscale` to `0` when *all* inputs are `PointMass`, and otherwise calls `error(...)` — so a deferred message from a node with non-`PointMass` inputs was turned into a hard failure, defeating the `missing` short-circuit entirely. Post-rule processors are now skipped when the rule was short-circuited, leaving the message genuinely deferred and annotation-free. Products involving such a message were already handled correctly by `post_product_annotations!`'s `::Missing` dispatches, which copy the other side's annotations through unchanged ([#623](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/623))
- The mean-field `GCV(:ω)` message rule (the `q_y`/`q_x` factorized method) was a copy-paste of the `:κ` rule and stamped `z`-dependent coefficients `(a, c, d) = (⟨z⟩, −⟨z⟩, Var(z))` onto the `ω` message. Since the `GCV` node is `p(y | x, z, κ, ω) = N(y | x, exp(κz + ω))`, `ω` enters the log-likelihood linearly with a *constant* coefficient of one and never inside the exponential's quadratic slot, so the correct coefficients are `(1, ψ·⟨e^{−κz}⟩, −1, 0)` — none of which depend on `z`. The bug silently corrupted the `ω` posterior, and everything downstream of it, whenever `GCV` ran under a mean-field factorization; it produced no error and no warning. The structured `q(y, x)` method and both `:κ` methods were and remain correct, so the two `:ω` methods disagreed with each other — an invariant now pinned by a regression test. `GCV` message rules previously had no test coverage at all, which is how this shipped undetected ([#621](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/621))

## [6.3.3] - 2026-07-14

### Fixed
- Structured VMP with 3+ mutually-dependent clusters no longer deadlocks when an initialized message caused the first outbound message computation to consume only provisional (`is_initial`) marginals: the marginal dependencies of a node now stay consumable while all of their recent values are `is_initial`, instead of `PushNew()` requiring every dependency to refresh before the next computation. The relaxation applies to marginal dependencies only — message dependencies keep strict `PushNew()` semantics, so message-update schedules (and hence free-energy trajectories) of unaffected models remain unchanged ([#344](https://github.com/ReactiveBayes/RxInfer.jl/issues/344), [#620](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/620))

## [6.3.2] - 2026-07-13

### Fixed
- Mean-field `@average_energy` for the `softdot` node no longer applies a spurious extra `mean(q_γ)` factor to the cross term `−2·m_y·m_θᵀm_x`, which biased the term by `mean(q_γ)²` instead of `mean(q_γ)`. Message rules were unaffected (they were and remain correct); only the Bethe free energy contribution of a `softdot` node under full mean-field factorization was wrong, and only when `mean(q_γ) ≠ 1`. The mean-field variant now agrees with the (already-correct) structured `q(y, x)` variant. This bug was present unchanged from at least v4.4.3 through v6.3.1, so any Bethe free energy values previously reported for mean-field `softdot` models were biased by `½·mean(q_γ)·(mean(q_γ)−1)·(−2·m_y·m_θᵀm_x)` ([#615](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/615))

### Changed
- CI: the `test` job now runs with a 60-minute timeout so a hung dependency fails fast instead of consuming GitHub's default 6-hour limit ([#618](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/618))

## [6.3.1] - 2026-07-06

### Fixed
- `InputArgumentsAnnotations`'s `post_product_annotations!` no longer throws `KeyError: key :rule_input_arguments not found` when one side of a message product is a clamped/constant message (e.g. a prior passed into a model as a `Distribution` object) that never went through a rule ([#600](https://github.com/ReactiveBayes/RxInfer.jl/issues/600), [#614](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/614))

## [6.3.0] - 2026-06-19

### Added

- `ConjugateAR` node for fully-conjugate variational inference of autoregressive models. It keeps the AR coefficients `θ` and the transition precision `γ` jointly on a single `MvNormalGamma`-distributed parameter edge `w` (rather than the mean-field `q(θ)q(γ)` split of `AR`). The `ConjugateAR(:w)` message implements the Normal-Gamma / Bayesian-linear-regression parameter update; the state messages (`:y`, `:x`), the `(y, x)` joint marginal, and the average energy delegate to the existing `AR` rules via the effective `(q_θ, q_γ)` moments ([#612](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/612)).
- `MvNormalGamma` registered as a factor node (`[out, μ, Λ, α, β]`) with its `:out` message rule and average energy, so a joint `(θ, γ)` prior can be placed on the `ConjugateAR` parameter edge ([#612](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/612)).

## [6.2.0] - 2026-06-18

### Added

- `MatrixNormal` node with belief-propagation and variational (mean-field) message rules for `:out`, `:M`, `:U`, `:V`, joint marginal rule, and mean-field `@average_energy` ([#610](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/610))
- `MatrixNormalWishart` conjugate-prior node with its `:out` construction rule and analytic `@average_energy` ([#610](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/610))

## [6.1.1] - 2026-05-22

### Changed
- Improved `AddonMemory` deprecation error message to include a before/after migration example and a direct link to the v5-to-v6 migration guide ([#600](https://github.com/ReactiveBayes/RxInfer.jl/issues/600), [#605](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/605))
- Improved `AddonLogScale` deprecation error message to include a before/after migration example and a direct link to the v5-to-v6 migration guide ([#605](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/605))

### Fixed
- Added missing `BayesBase` module prefix to `paramfloattype(::ManyOf)` method so the extension is correctly registered ([#606](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/606))

## [6.1.0] - 2026-05-04

### Added
- `Base.show` methods for every callback `Event` defined in `src/callbacks.jl` (`Before/AfterMessageRuleCallEvent`, `Before/AfterProductOfTwoMessagesEvent`, `Before/AfterProductOfMessagesEvent`, `Before/AfterFormConstraintAppliedEvent`, `Before/AfterMarginalComputationEvent`) so the RxInfer trace logger no longer dumps raw struct contents into TBLogger text summaries ([#599](https://github.com/ReactiveBayes/ReactiveMP.jl/issues/599), [RxInfer.jl#638](https://github.com/ReactiveBayes/RxInfer.jl/issues/638)). The methods honor the `IOContext` `:compact` flag: trace loggers pass `:compact => true` to get a one-line `nmsgs=N` / 4-char span summary, while REPL/Pluto/Jupyter sees the full form with actual messages and the full UUID span id.
- `Base.show` methods following the same `:compact` convention for the supporting types those events reference: `MessageMapping`, `MessageProductContext`, `FormConstraintCheckEach`, `FormConstraintCheckLast`
- `_show_span` internal helper that emits no field at all when the span id is `nothing` (callbacks disabled), a 4-char prefix in `:compact` contexts, and the full UUID otherwise

### Changed
- `Base.show(io, ::AnnotationDict)` now switches between the count summary `AnnotationDict(n=K)` and the full key/value listing based on `get(io, :compact, false)` rather than `MIME"text/plain"` dispatch, matching the convention used by the new event show methods

## [6.0.0] - 2026-04-17

### Added
- `AbstractStreamPostprocessor` abstraction unifying the old pipeline stages and the per-node `scheduler` argument under a single concept that postprocesses outbound message streams, marginal streams, and score streams uniformly
- `postprocess_stream_of_outbound_messages`, `postprocess_stream_of_marginals`, `postprocess_stream_of_scores` entry points with `::Nothing` pass-through fallbacks
- `CompositeStreamPostprocessor` for chaining multiple postprocessors
- `ScheduleOnStreamPostprocessor` — direct successor of `ScheduleOnPipelineStage` plus the per-node scheduler, applies a Rocket.jl scheduler to all three stream kinds
- Marginal streams and score streams now go through stream postprocessors (previously only outbound message streams did)
- Documentation page for stream postprocessors
- Callback/event system for hooking into message passing steps (rule calls, message products, form constraints, marginal computation)
- `MessageProductContext` struct to bundle product computation settings and callbacks
- Labels for variables (`RandomVariable`, `ConstVariable`, `DataVariable`)
- Docstrings for variable types, form constraints, and related functions
- Documentation page for callbacks
- `MethodError` hint for mismatched `handle_event` signatures
- New annotations system: `AnnotationDict`, `AbstractAnnotations`, `LogScaleAnnotations`, `InputArgumentsAnnotations`
- `post_rule_annotations!` and `post_product_annotations!` callbacks for annotation processors
- `@logscale value` macro for setting log-scale annotations inside `@rule` bodies
- `getannotations` function for `Message` and `Marginal`
- Migration guide for v5 to v6
- `skip_initial()`, `skip_clamped()`, `skip_clamped_and_initial()` filter operators replacing the `MarginalSkipStrategy` type hierarchy
- `new_observation!(datavar, value)` for pushing observed values into a `DataVariable`
- `get_stream_of_inbound_messages`, `get_stream_of_outbound_messages` accessors on `NodeInterface` and `IndexedNodeInterface`
- `get_stream_of_marginals`, `set_stream_of_marginals!` accessors on variables
- `get_stream_of_predictions`, `set_stream_of_predictions!` accessors on variables
- `set_initial_marginal!`, `set_initial_message!` for seeding variables before inference
- `create_new_stream_of_inbound_messages!` for allocating per-connection message streams
- Docstrings for `MessageObservable`, `MarginalObservable`, `FunctionalDependencies`, `collect_functional_dependencies`, `RandomVariableActivationOptions`, `DataVariableActivationOptions`, `FactorNodeActivationOptions`, and `activate!` methods
- Expanded documentation for variables (stream creation lifecycle per variable type), nodes (interfaces, activation), messages, and marginals

### Changed
- `FactorNodeActivationOptions` lost its `pipeline` and `scheduler` positional fields and gained a single `postprocessor` field
- `RandomVariableActivationOptions` renamed its `scheduler` field to `stream_postprocessor`; the default is now `nothing` (no-op) instead of `AsapScheduler()`
- `getpipeline(options)` and `getscheduler(options)` replaced by `getpostprocessor(options)`
- `EqualityChain` renamed its `pipeline` field to `postprocessor`
- Switched from `ReTestItems` to `TestItemRunner` for tests ([#584](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/584))
- Made formatting checks stricter
- Removed `variables/generic.jl`; generic variable interface moved into `variable.jl`
- Replaced hardcoded `DefaultMessageProdFn`/`DefaultMarginalProdFn` with `MessageProductContext`
- `Message{D, A}` → `Message{D}` (type parameter `A` removed)
- `Marginal{D, A}` → `Marginal{D}` (type parameter `A` removed)
- `Message` and `Marginal` now carry an `AnnotationDict` instead of a typed addons tuple
- Rules no longer return `(result, addons)` tuples — just the result
- `@call_rule` no longer supports `return_addons` option; use `annotations` keyword with `AnnotationDict`
- `MessageMapping.addons` field → `MessageMapping.annotations`
- `MessageProductContext` gained `annotations` field for product-time annotation processors
- `messagein(interface)` → `get_stream_of_inbound_messages(interface)`
- `messageout(interface)` → `get_stream_of_outbound_messages(interface)`
- `getmarginal(variable)` / `getmarginals` → `get_stream_of_marginals(variable)`
- `getprediction(variable)` / `getpredictions` → `get_stream_of_predictions(variable)`
- `setmarginal!(variable, value)` → `set_initial_marginal!(variable, value)`
- `setmessage!(variable, value)` → `set_initial_message!(variable, value)`
- `update!(datavar, value)` → `new_observation!(datavar, value)`

### Removed
- `AbstractPipelineStage`, `EmptyPipelineStage`, `CompositePipelineStage`, `ScheduleOnPipelineStage`, `apply_pipeline_stage`, `collect_pipeline`, `+` composition — replaced by the `AbstractStreamPostprocessor` abstraction (see migration guide)
- `LoggerPipelineStage` — equivalent behaviour can be implemented via callbacks
- `AsyncPipelineStage` — use `ScheduleOnStreamPostprocessor(AsyncScheduler())` instead
- `DiscontinuePipelineStage` — was unused; implement a custom `AbstractStreamPostprocessor` if needed
- `schedule_updates(vars; pipeline_stage = ...)` — construct a `ScheduleOnStreamPostprocessor` and pass it through the activation options instead
- `getaddons` — use `getannotations` instead
- `getlogscale(::Message)`, `getlogscale(::Marginal)` — use `getlogscale(getannotations(...))` instead
- `getmemory`, `getmemoryaddon` — use `get_rule_input_arguments(getannotations(...))` instead
- `AddonLogScale` — replaced by `LogScaleAnnotations` (calling `AddonLogScale()` throws a descriptive error)
- `AddonMemory` — replaced by `InputArgumentsAnnotations` (calling `AddonMemory()` throws a descriptive error)
- `AddonDebug` — use callbacks instead
- `AbstractAddon`, `multiply_addons`, `@invokeaddon`
- `message_mapping_addons`, `message_mapping_addon` helper functions
- `MarginalSkipStrategy` abstract type and `SkipClamped`, `SkipInitial`, `SkipClampedAndInitial`, `IncludeAll` subtypes — use `skip_clamped()`, `skip_initial()`, `skip_clamped_and_initial()` filter operators instead
- `apply_skip_filter`, `as_marginal_observable` — no longer part of the public API
- `messagein`, `messageout` — use `get_stream_of_inbound_messages`, `get_stream_of_outbound_messages`
- `getmarginal`, `getmarginals`, `getprediction`, `getpredictions` — use `get_stream_of_marginals`, `get_stream_of_predictions`
- `setmarginal!`, `setmarginals!`, `setmessage!`, `setmessages!` — use `set_initial_marginal!`, `set_initial_message!`
- `update!` — use `new_observation!`
- `create_messagein!` — use `create_new_stream_of_inbound_messages!`

## [5.6.6] - 2026-03-13

### Changed
- Added performance test for structured rule specialized for `MvNormalMeanScalePrecision`

### Fixed
- Implemented effective rules with specialized dispatch for `MvNormalMeanScalePrecision` ([#579](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/579))

## [5.6.5] - 2026-02-02

### Added
- Implemented `MvNormalWishart` node and `out` rule ([#565](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/565))
- Issue templates ([#558](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/558))
- Rule interface name checking for `@rule`, `@marginalrule`, and `@average_energy` macros ([#545](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/545))

### Changed
- Removed `Requires` dependency (used for Julia <1.9, no longer supported) ([#564](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/564))
- Removed vibe coded required fields from issue template ([#562](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/562))
- Bumped compat for Optim to 2 ([#574](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/574))
- Removed `Zygote` extension requirement for compatibility
- Pre-computed double loops in CT model ([#571](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/571))

### Fixed
- Fixed documentation build ([#567](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/567))

## [5.6.4] - 2025-11-18

### Changed
- Added `MessageMapping` documentation ([#550](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/550))

### Fixed
- Fixed bug in average energy of `Uninformative` type ([#553](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/553))
- Improved robustness of inverse precision matrix computation in `MvNormalMeanPrecision` rule ([#540](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/540))

## [5.6.3] - 2025-11-04

### Added
- Added `IntegrationTest.yml` workflow ([#525](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/525))
- Implemented missing marginal rule for multiplication node ([#531](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/531))

### Changed
- Changed dispatch to `AbstractVector` to allow other vector implementations ([#536](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/536))
- Improved code coverage with tests for BIFM, Autoregressive, Mixture, GammaMixture, Wishart, InverseWishart, DotProduct, Multiplication, and Uniform nodes ([#539](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/539))

### Fixed
- Renamed softdot marginal rules test file to include it in test runs ([#535](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/535))
- Avoided `Vararg` deprecation warnings ([#537](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/537))
- Defined `AverageEnergy` for `Mixture` node with warning ([#546](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/546))
- Allowed different numeric types for `GammaShapeLikelihood` constructor ([#544](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/544))

## [5.6.2] - 2025-10-21

### Fixed
- Fixed `isonehot` to use approximate comparison for categorical rules ([#527](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/527))

## [5.6.1] - 2025-10-21

### Added
- Categorical rules: check if probability vector of `q_out` is a one-hot encoded vector ([#510](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/510))
- Support for non-linear node (univariate -> multivariate) with Unscented transform ([#508](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/508))

### Changed
- Updated `ForwardDiff` to version 1 ([#521](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/521))
- Skip Aqua.jl checks during selective test runs ([#523](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/523))
- Makefile: fixed selective test runs with `test_args` argument ([#517](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/517))

### Fixed
- Updated documentation for `as_marginal` ([#516](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/516))
- Updated test cases for `GammaShapeScale`

## [5.6.0] - 2025-09-23

### Changed
- Use `MvNormalMeanScaleMatrixPrecision` from ExponentialFamily package ([#509](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/509))

## [5.5.12] - 2025-09-11

### Fixed
- Fixed `q_t1` dimensionality bug in delta node rules ([#504](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/504))

## [5.5.11] - 2025-09-10

### Added
- Implemented `MvNormalMeanScaleMatrixPrecision` rules ([#497](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/497))

## [5.5.10] - 2025-09-09

### Fixed
- Added new linearization method ([#500](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/500))

## [5.5.9] - 2025-08-14

### Changed
- Reverted "Don't check for proper in division of" ([#496](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/496))

## [5.5.8] - 2025-08-14

### Added
- Show meta suggestions in rule error printing ([#495](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/495))

### Changed
- Tightened dispatch for summation and other optimized rules ([#492](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/492), [#493](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/493))

### Fixed
- Don't check for proper in division of to accommodate inference ([#486](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/486))

## [5.5.7] - 2025-07-24

### Fixed
- Fixed infinite RxInfer documentation build by not using lazy string ([#490](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/490))

## [5.5.6] - 2025-07-23

### Fixed
- Fixed invalidations: removed bad `eltype` methods, `convert`, and `println` method ([#489](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/489))

## [5.5.5] - 2025-07-23

### Fixed
- Resolved Gaussian division with proper Multivariate vs Univariate handling ([#479](https://github.com/ReactiveBayes/ReactiveMP.jl/pull/479))

---

[Unreleased]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v7.2.0...HEAD
[7.2.0]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v7.1.2...v7.2.0
[7.1.2]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v7.1.1...v7.1.2
[7.1.1]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v7.1.0...v7.1.1
[7.1.0]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v7.0.3...v7.1.0
[7.0.3]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v7.0.2...v7.0.3
[7.0.2]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v7.0.1...v7.0.2
[7.0.1]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v7.0.0...v7.0.1
[7.0.0]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.6.0...v7.0.0
[6.6.0]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.5.0...v6.6.0
[6.5.0]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.4.1...v6.5.0
[6.4.1]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.4.0...v6.4.1
[6.4.0]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.3.3...v6.4.0
[6.3.3]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.3.2...v6.3.3
[6.3.2]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.3.1...v6.3.2
[6.3.1]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.3.0...v6.3.1
[6.3.0]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.2.0...v6.3.0
[6.2.0]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.1.1...v6.2.0
[6.1.1]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.1.0...v6.1.1
[6.1.0]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v6.0.0...v6.1.0
[6.0.0]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.6.6...v6.0.0
[5.6.6]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.6.5...v5.6.6
[5.6.5]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.6.4...v5.6.5
[5.6.4]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.6.3...v5.6.4
[5.6.3]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.6.2...v5.6.3
[5.6.2]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.6.1...v5.6.2
[5.6.1]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.6.0...v5.6.1
[5.6.0]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.5.12...v5.6.0
[5.5.12]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.5.11...v5.5.12
[5.5.11]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.5.10...v5.5.11
[5.5.10]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.5.9...v5.5.10
[5.5.9]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.5.8...v5.5.9
[5.5.8]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.5.7...v5.5.8
[5.5.7]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.5.6...v5.5.7
[5.5.6]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.5.5...v5.5.6
[5.5.5]: https://github.com/ReactiveBayes/ReactiveMP.jl/compare/v5.5.4...v5.5.5
