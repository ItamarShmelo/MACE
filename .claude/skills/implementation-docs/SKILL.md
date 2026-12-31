---
name: implementation-docs
description: Update MACE documentation when changing quadrature, precision, solver dispatch, convergence criteria, error estimates, or multigroup integration. Skip changes that leave numerical decisions intact.
---

# Document numerical decisions

Find the existing discussion of the method or threshold. Update it with the
new behavior, its applicable regime, and the reason for the change. Identify
the previous choice and explain why it was superseded. For a new technique or
fallback, add a subsection explaining when it runs and why it was chosen over
the alternatives.

Choose the document that covers the decision, using paths from the project root.

- Use `known_limitations.md` for accuracy limits, quadrature settings, and
  workarounds. Keep `todo.md` consistent when a planned fix lands.
- Use `benchmarks/COMPTON_KERNEL_APPROXIMATE_REPORT.md` on the
  `performance-analysis` branch for approximate solver methods and dispatch.
  Keep historical measurements tied to their original settings and distinguish
  them from any new results.
- Use `README.md` for user-facing behavior. If `IMPLEMENTATION.md` is present,
  keep its corresponding design discussion current.

Check documented defaults and conditions against the implementation. When
citing accuracy or performance, identify the test or benchmark and its settings.
