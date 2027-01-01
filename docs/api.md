# API reference

Each class has a page with its attributes and methods, and the function `sample` has a
page. Each module listed here has a page with the rest of its public names, its functions
and, for `telescopic.plotting`, its three colors, and a table of its classes.

## Running

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   ~telescopic.sample
   ~telescopic.CoupledSampler
```

## Results

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   ~telescopic.Result
   ~telescopic.Estimate
   ~telescopic.Summary
   ~telescopic.Configuration
   ~telescopic.SignedMeasure
```

## Targets and initial distributions

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   ~telescopic.Target
   telescopic.initial
   ~telescopic.initial.Normal
   ~telescopic.initial.Uniform
   ~telescopic.initial.Empirical
```

## Kernels and couplings

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   telescopic.kernels
   ~telescopic.kernels.Kernel
   ~telescopic.kernels.State
   ~telescopic.kernels.Draws
   ~telescopic.kernels.RandomWalk
   ~telescopic.kernels.MALA
   ~telescopic.kernels.TamedMALA
   ~telescopic.kernels.HMC
   ~telescopic.kernels.Independence
   ~telescopic.kernels.MultivariateT
   ~telescopic.kernels.MixtureStudentT
   ~telescopic.kernels.Gibbs
   ~telescopic.kernels.Mixture
   ~telescopic.kernels.MetropolisHastings
   ~telescopic.kernels.Proposal
   ~telescopic.kernels.RandomWalkProposal
   ~telescopic.kernels.LangevinProposal
   ~telescopic.kernels.IndependenceProposal
   telescopic.couplings
   ~telescopic.couplings.Coupling
   ~telescopic.couplings.CoupledProposals
   ~telescopic.couplings.Reflection
   ~telescopic.couplings.Maximal
   ~telescopic.couplings.Shared
```

## Warps

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   telescopic.warps
   ~telescopic.warps.Warp
   ~telescopic.warps.BoxWarp
   ~telescopic.warps.ExponentialScaleWarp
   ~telescopic.warps.GaussianBlockWarp
   ~telescopic.warps.LaplaceBlockWarp
   ~telescopic.warps.PolynomialShearWarp
   ~telescopic.warps.Pullback
```

## Automatic mode

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   telescopic.auto
   ~telescopic.auto.Auto
```

## Diagnostics, plots and checks

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   telescopic.diagnostics
   ~telescopic.diagnostics.GradientCheck
   ~telescopic.diagnostics.Issue
   ~telescopic.diagnostics.LineCheck
   telescopic.plotting
   telescopic.testing
   ~telescopic.testing.CouplingReport
   ~telescopic.testing.WarpReport
```

## Test suite and examples

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   telescopic.testsuite
   ~telescopic.testsuite.Problem
   ~telescopic.testsuite.Reference
   ~telescopic.testsuite.Comparison
   ~telescopic.testsuite.Report
   telescopic.examples
```

## Building blocks

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   telescopic.control_variates
   telescopic.engine
   ~telescopic.engine.Replicates
   ~telescopic.engine.Settings
   ~telescopic.engine.Status
   telescopic.estimators
   telescopic.tuning
   ~telescopic.tuning.PilotRun
   ~telescopic.tuning.TuningReport
```

## Warnings

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   telescopic.warnings
   ~telescopic.warnings.TelescopicWarning
   ~telescopic.warnings.ConvergenceWarning
   ~telescopic.warnings.InputWarning
```
