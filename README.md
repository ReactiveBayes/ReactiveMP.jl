<img src="docs/src/assets/logo.svg?raw=true&sanitize=true" width="50%">

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://reactivebayes.github.io/ReactiveMP.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://reactivebayes.github.io/ReactiveMP.jl/dev)
[![Build Status](https://github.com/reactivebayes/ReactiveMP.jl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/reactivebayes/ReactiveMP.jl/actions)
[![Coverage](https://codecov.io/gh/reactivebayes/ReactiveMP.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/reactivebayes/ReactiveMP.jl)
[![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.8381133.svg)](https://zenodo.org/doi/10.5281/zenodo.5913616)
[![Code style: Runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)

# Overview

`ReactiveMP.jl` is a Julia package that provides an efficient reactive message passing based Bayesian inference engine on a factor graph. The package is a part of the bigger and user-friendly ecosystem for automatic Bayesian inference called [RxInfer](https://github.com/reactivebayes/RxInfer.jl). While ReactiveMP.jl exports only the inference engine, RxInfer provides convenient tools for model and inference constraints specification as well as routines for running efficient inference both for static and dynamic datasets.

ReactiveMP.jl is designed for advanced users who need fine-grained control over message passing, custom factor nodes, and custom update rules. It does not create a specific message passing schedule in advance, but rather _reacts_ on changes in the data source (hence _reactive_ in the name of the package).

The engine holds no update rules of its own. Nodes and rules are declared with [`MessagePassingRulesBase`](https://github.com/ReactiveBayes/MessagePassingRulesBase.jl), and the rules live in packages of their own, each in its repository `ReactiveBayes/<Package>.jl`: `StandardMessagePassingRules` for the standard distributions, arithmetic, logic and mixtures, and a package for each other node (Delta, GaussianCoupling, Autoregressive, SoftDot, ContinuousTransition, Polya, BIFM, Flow, DiscreteTransition and GCV). Loading a rule package is enough for the engine to find its rules. A new rule package starts from [MessagePassingRulesTemplate.jl](https://github.com/ReactiveBayes/MessagePassingRulesTemplate.jl).

# Installation

Most users want [RxInfer](https://github.com/reactivebayes/RxInfer.jl), which installs ReactiveMP together with every rule package. To use the engine directly, add it from Julia's General registry:

```julia
import Pkg
Pkg.add("ReactiveMP")
```

The engine on its own runs your nodes and rules. To use the standard distributions, arithmetic and logic nodes, also add their rules, and any other rule package your model needs:

```julia
Pkg.add("StandardMessagePassingRules")
```

Version 7 changed how nodes and rules are defined; the [migration guide](https://reactivebayes.github.io/ReactiveMP.jl/stable/migration-guides/v6-to-v7/) explains how to port code written for version 6.

# Documentation

For more information about `ReactiveMP.jl` please refer to the [documentation](https://reactivebayes.github.io/ReactiveMP.jl/stable).

# Examples and tutorials

The ReactiveMP.jl package is intended for advanced users with a deep understanding of message passing principles. Accessible tutorials and examples are available in the [RxInfer documentation](https://reactivebayes.github.io/RxInfer.jl/stable/).

# Ecosystem

The `RxInfer` framework consists of five *core* packages developed by [ReactiveBayes](https://github.com/reactivebayes/):

- [`ReactiveMP.jl`](https://github.com/reactivebayes/ReactiveMP.jl) - the underlying message passing-based inference engine (this package)
- [`RxInfer.jl`](https://github.com/reactivebayes/RxInfer.jl) - user-friendly modeling and inference layer
- [`GraphPPL.jl`](https://github.com/reactivebayes/GraphPPL.jl) - model and constraints specification package
- [`ExponentialFamily.jl`](https://github.com/reactivebayes/ExponentialFamily.jl) - package for exponential family distributions
- [`Rocket.jl`](https://github.com/reactivebayes/Rocket.jl) - reactive extensions package for Julia

# References

- [A Julia package for reactive variational Bayesian inference](https://doi.org/10.1016/j.simpa.2022.100299) - a reference paper for the `ReactiveMP.jl` package.
- [Reactive Probabilistic Programming for Scalable Bayesian Inference](https://pure.tue.nl/ws/portalfiles/portal/313860204/20231219_Bagaev_hf.pdf) - a PhD dissertation outlining core ideas and principles behind ReactiveMP ([link2](https://research.tue.nl/p/en/research-outputs/reactive-probabilistic-programming-for-scalable-bayesian-inferenc), [link3](https://github.com/bvdmitri/phdthesis)).
- [Variational Message Passing and Local Constraint Manipulation in Factor Graphs](https://doi.org/10.3390/e23070807) - describes theoretical aspects of the underlying Bayesian inference method.
- [Reactive Message Passing for Scalable Bayesian Inference](https://doi.org/10.48550/arXiv.2112.13251) - describes implementation aspects of the Bayesian inference engine and performs benchmarks and accuracy comparison on various models.

# License

MIT License Copyright (c) 2021-2024 BIASlab, 2024-present ReactiveBayes
