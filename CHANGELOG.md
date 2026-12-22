# Changelog

The changes of each version of kpfm-bem, newest first.

## Unreleased

- A finished image, profile or spectroscopy deletes its checkpoints once its results
  are written; `convergence` and `benchmark` delete theirs too. An interrupted run
  keeps them, so `RESUME = True` still continues it.
- Saved kernels (`SAVE_POINT_KERNELS`) go during the run to their own files,
  `checkpoints/kernel_*.npz`, and at the end to one file of the run folder,
  `kernels.npz`, with the tip positions and the kernel grid.

## 1.0.0 (2026-12-21)

First public release.
