# MACE

MACE implements thermal Compton scattering in C++23 under `src/`. The Python
package is `python/compton_matrix/`, with bindings in the C++ modules' `bind/`
directories. Use `just setup` to install, `just test` for pytest, and `just check`
for lint, tests, and a package build.

## C++ conventions

- Prefer east const, as in `T const gamma_t = static_cast<T>(gamma);`.
  Make variables const when they are never reassigned and doing so improves clarity.
- Keep declarations consistent within the code you edit. Apply these conventions
  incrementally and leave unrelated formatting alone.
- For long signatures, prefer one parameter per line, following
  `ComptonKernelQuadrature::sigma_E`.

## Numerical changes

When a change in `src/` affects a numerical decision, use the
`implementation-docs` skill to update the relevant documentation in the same
change. Explain why the method or value was chosen and what it replaces.
