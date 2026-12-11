# HANDOFF: mtsolve

Read first: `~/Codes/new_repo/claude_research_starter.md` (contract), then this file.

## State now (2026-12-11)

- Split out of `~/Codes/lcvi` (its `lcvi/dataset/mt2d.py` and `mt2d_gpu.py`) on Ali's word:
  "makea repo ... that publishes this solver both in 2d and 3d. keep it simple".
- 2-D: SuperLU or cuDSS. With cuDSS, `MT2D.misfit` runs every step on the GPU
  (`mtsolve/mt2d/gpu.py`). On the Curnamona survey mesh (lcvi), one value and gradient takes
  7.1 s on the RTX 2000 Ada, against 87 s for SuperLU on two threads; the gradients agree to
  2e-12. Record: `~/Codes/lcvi/docs/design/mt2d-gpu-e2e-2026-12-11.json`.
- 2-D precision: complex64 factors are not accurate enough alone (TE 4 to 20 % error). TM
  reaches 1e-11 after 1 to 5 steps of refinement in double; TE needs about 30 steps, slower than
  the double factorization. Solves stay double. Record:
  `~/Codes/lcvi/docs/design/mt2d-gpu-mixed-2026-12-11.json`.
- 3-D: tested on small grids only.
  - It has the 1-D limit at second order.
  - It passes the adjoint identity and finite differences.
  - cuDSS and BiCGStab with the divergence correction match SuperLU, to 1e-8 and 1e-7.
  - Against the 2-D solver on a strike-invariant model, TE agrees to about 1 %. TM differs
    by up to 50 % near a buried body's edge on 1 km cells, and the gap shrinks on refinement.
- Examples: `scripts/{layered_earth,inversion_2d,block_3d}.py` with their configs; all three run
  locally on CPU in under two minutes each.
- Remote: github.com/alisiahkoohi/mtsolve (private, created on Ali's word 2026-12-11).

## Next

1. Run the GPU timings on Delta's A100 once access arrives.
2. Batch the periods of a mode in one cuDSS call (2-D).
3. Have lcvi's Curnamona posterior use `mtsolve.MT2D(solver="cudss")`.
4. 3-D boundary values from 2-D solutions on the side faces, as ModEM does, for models that
   are not layered near the boundary.
