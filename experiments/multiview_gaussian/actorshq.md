# ActorsHQ · PartMM

Use the [Table 3 commands](../README.md#table-3-human-novel-pose-rendering).
Set `GA_ACTORSHQ_SMPLX_MODEL` to the licensed `SMPLX_NEUTRAL.npz` and
regenerate motion in a fresh run directory. These commands use the
`standard` renderer.

The first release applied SMPL-X shape coefficients to an SMPL skeleton
and used EasyMocap's `Th` directly. This could shift the body as the root
rotated. The [updated exporter](human_pose.py) uses SMPL-X joints and
accounts for rotation around the pelvis when converting `Th`.

| Version · 10 sequences | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Initial public release | 18.03 | 0.7645 | 0.2437 |
| Fixed version (guided) | 23.21 | 0.8203 | 0.2147 |

The guided run used retrained isotropic Gaussians with `sigmoid_rgb`.
Only Actor01 Sequence2 triggered a refit with [`--track-motion`](ssdr_cache.py)
and separate leg controls with [`--split-leg-support`](paper_partmm.py).

The [guided renderer](partmm_eval.py) combines the primary prediction
with a [local prediction](local_partmm.py) using `--articulation-residual`.
For `--render-mode guided`, supply `--local-prediction-dir`, `--guide-dir`,
`--guide-weights`, `--surface-color-dir` and `--shape-blend-dir`.
The per-sequence weights and caches are separate inputs.
