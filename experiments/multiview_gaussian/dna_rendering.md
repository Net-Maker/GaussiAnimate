# DNA-Rendering · PartMM

Use the [Table 3 commands](../README.md#table-3-human-novel-pose-rendering).
The default run uses the original motion export and the `standard` renderer.

The first release applied SMPL-X shape coefficients to the SMPL template.
This could shift the joint centers used to animate the Gaussians.
The optional [registration step](register_dna.py) estimates joint centers
on the neutral SMPL-X template from training tracks. It preserves the
recorded rotations and root translations.

| Version · 8 sequences | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Initial public release | 24.83 | 0.9475 | 0.0493 |
| Fixed version (guided) | 28.06 | 0.9553 | 0.0461 |

The guided run used retrained anisotropic Gaussians with `color_bound_mode`
set to `sigmoid_rgb`. The [DNA reconstruction config](reconstruction.yaml)
defaults to `none`. Use the registered motion for both PartMM predictions
and enable `--articulation-residual --carry-drift` for the
[local prediction](local_partmm.py).

For [`--render-mode guided`](partmm_eval.py), supply `--local-prediction-dir`,
`--guide-dir`, `--guide-weights` and `--dna-support-dir`.
The per-sequence weights and caches are separate inputs.
