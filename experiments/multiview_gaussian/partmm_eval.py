import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from experiments.scheduling import configure_visible_gpu

from .oracle_eval import resolve_params, sequence_spec


def _prediction_frames(directory, frame_ids, full_shape):
    full_path = directory / "warped_sequence.npy"
    if full_path.is_file():
        full = np.load(full_path, mmap_mode="r")
        if full.shape != full_shape:
            raise ValueError(f"prediction has shape {full.shape}, expected {full_shape}")
        if not frame_ids or frame_ids != list(range(frame_ids[0], len(full))):
            raise ValueError("expected a nonempty test suffix in frame order")
        return full[frame_ids[0]:]
    if not np.array_equal(np.load(directory / "frame_ids.npy"), frame_ids):
        raise ValueError("compact prediction frame IDs differ from metadata")
    compact = np.load(directory / "test_warped_sequence.npy", mmap_mode="r")
    if compact.shape != (len(frame_ids), *full_shape[1:]):
        raise ValueError("compact prediction shape differs from metadata")
    return compact


def _local_frames(folder, sequence, primary, shape):
    folder = Path(folder)
    local = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    keys = ("dataset", "pose_schema", "training_frames", "frames", "test_frame_ids")
    if (local.get("algorithm") != "partmm_local_tracks"
            or local.get("case") != sequence or primary.get("case") != sequence
            or primary.get("algorithm") != "paper_spec_partmm"
            or any(local[key] != primary[key] for key in keys)
            or local["frames"] != shape[0] or local["training_frames"] != shape[0] * 4 // 5
            or local["max_training_frame"] != local["training_frames"] - 1):
        raise ValueError("paired predictions must use the same sequence, pose schema and split")
    if (
        ("pivot_training_frames" in primary or "pivot_training_frames" in local)
        and (
            primary.get("pivot_training_frames") != local["training_frames"]
            or local.get("pivot_training_frames") != local["training_frames"]
            or not local.get("motion_sha256")
            or local["motion_sha256"] != primary.get("motion_sha256")
        )
    ):
        raise ValueError("Paired registered predictions must use the identical motion")
    if (folder / "warped_sequence.npy").exists() or not np.array_equal(
        np.load(folder / "point_indices.npy"), np.arange(shape[1])
    ):
        raise ValueError("expected a compact local prediction with all points in order")
    return _prediction_frames(folder, primary["test_frame_ids"], shape)


def evaluate_partmm(
    sequence,
    prediction_dir,
    output,
    *,
    d3dgs_root,
    release_root,
    dna_results_dir,
    actorshq_results_dir,
    data_dir,
    num_cameras=4,
    gpu=0,
    method_key="partmm",
    attribute_source="target_frame",
    render_mode="standard",
    local_prediction_dir=None,
    fusion_weights=None,
    preview_dir=None,
    ssim_workers=0,
    guide_dir=None,
    guide_weights=None,
    surface_color_dir=None,
    dna_support_dir=None,
    shape_blend_dir=None,
):
    configure_visible_gpu(gpu)
    sys.path.insert(0, str(Path(d3dgs_root).resolve()))
    from experiments.backends.d3dgs.eval_lbs_metrics import (
        compute_fg_psnr,
        compute_lpips,
        compute_psnr,
        compute_ssim,
        load_gt_image,
        load_seg_mask,
        render_gaussians,
        select_evenly_spaced_cameras,
    )
    from helpers import setup_camera
    import lpips
    import torch

    torch.cuda.set_device(0)
    spec = sequence_spec(sequence)
    params_path = resolve_params(
        sequence,
        release_root=release_root,
        dna_results_dir=dna_results_dir,
        actorshq_results_dir=actorshq_results_dir,
    )
    prediction_dir = Path(prediction_dir)
    prediction_metadata = json.loads(
        (prediction_dir / "metadata.json").read_text(encoding="utf-8")
    )
    test_frame_ids = [int(value) for value in prediction_metadata["test_frame_ids"]]
    paired = render_mode in ("paired", "fusion", "guided")
    if paired != (local_prediction_dir is not None):
        raise ValueError("paired, fusion and guided modes require --local-prediction-dir exclusively")
    if (render_mode == "fusion") != (fusion_weights is not None):
        raise ValueError("fusion mode requires --fusion-weights exclusively")
    if (render_mode == "guided") != (guide_dir is not None) or (
        render_mode == "guided"
    ) != (guide_weights is not None):
        raise ValueError("guided mode requires --guide-dir and --guide-weights exclusively")
    if shape_blend_dir is not None and surface_color_dir is None:
        raise ValueError("Shape blend requires an ActorsHQ surface cache")
    if surface_color_dir is not None and dna_support_dir is not None:
        raise ValueError("Use one calibrated appearance model at a time")
    if (surface_color_dir is not None or dna_support_dir is not None) and (
        render_mode != "guided" or attribute_source != "target_frame"
    ):
        raise ValueError("Surface color requires the calibrated guided render with target-frame attributes")
    if not 0 <= ssim_workers <= 4:
        raise ValueError("Expected between 0 and 4 CPU SSIM workers")
    if paired:
        from functools import partial
        from .partmm_render import render_pair
        if render_mode == "fusion":
            from .coverage_fusion import load_fusion, render_fused, weight_digest
            fusion = load_fusion(fusion_weights, "cuda")

            def render_pair(*args):
                with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                    return render_fused(fusion, *args)
    elif render_mode == "support":
        from functools import partial
        from .partmm_render import render_with_support
        render = partial(render_with_support, render_gaussians)
    elif render_mode == "standard":
        render = render_gaussians
    else:
        raise ValueError("unsupported render mode")
    point_indices = np.load(prediction_dir / "point_indices.npy")
    metadata_path = Path(data_dir) / spec["data_subdir"] / "train_meta.json"
    camera_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    metric_values = {
        "psnr": [],
        "ssim": [],
        "lpips": [],
        "fg_psnr": [],
    }
    if preview_dir is not None:
        from PIL import Image
        preview_dir = Path(preview_dir)
        preview_dir.mkdir(parents=True, exist_ok=True)
        samples = {0, len(test_frame_ids) // 2, len(test_frame_ids) - 1}
        view_ids = []
    pool = ThreadPoolExecutor(ssim_workers) if ssim_workers else nullcontext()
    with np.load(params_path, allow_pickle=False) as params, pool as workers:
        means = params["means3D"]
        colors = params["rgb_colors"]
        rotations = params["unnorm_rotations"]
        scales = params["log_scales"]
        opacities = params["logit_opacities"]
        cam_m = params["cam_m"] if "cam_m" in params.files else None
        cam_c = params["cam_c"] if "cam_c" in params.files else None
        if not np.array_equal(point_indices, np.arange(means.shape[1])):
            raise ValueError("evaluation requires all Gaussians")
        expected_test = list(
            range(int(prediction_metadata["training_frames"]), len(means))
        )
        if test_frame_ids != expected_test:
            raise ValueError("metadata does not declare the contiguous 80/20 split")

        predicted = _prediction_frames(prediction_dir, test_frame_ids, means.shape)
        if paired:
            local = _local_frames(local_prediction_dir, sequence, prediction_metadata, means.shape)
        camera_ids = select_evenly_spaced_cameras(
            len(camera_metadata["fn"][0]), num_cameras
        )
        if render_mode == "guided":
            from .guided_matte import PoseRenderer
            guided = PoseRenderer(
                guide_dir, guide_weights, sequence, local_prediction_dir,
                metadata_path, test_frame_ids, camera_ids,
                surface_color_dir=surface_color_dir,
                dna_support_dir=dna_support_dir,
                shape_blend_dir=shape_blend_dir,
            )
        lpips_fn = lpips.LPIPS(net="vgg").cuda().eval()
        for index, frame in enumerate(test_frame_ids):
            if paired and render_mode != "guided":
                render = partial(render_pair, render_gaussians, predicted[index])
            pending = []
            for camera_id in camera_ids:
                if render_mode == "guided":
                    render = partial(guided, frame, camera_id, render_gaussians, predicted[index])
                camera = setup_camera(
                    camera_metadata["w"],
                    camera_metadata["h"],
                    camera_metadata["k"][frame][camera_id],
                    camera_metadata["w2c"][frame][camera_id],
                    near=1.0,
                    far=100,
                )
                ground_truth = load_gt_image(
                    data_dir,
                    spec["data_subdir"],
                    camera_metadata,
                    frame,
                    camera_id,
                )
                if ground_truth is None:
                    continue
                mask = load_seg_mask(
                    data_dir,
                    spec["data_subdir"],
                    camera_metadata,
                    frame,
                    camera_id,
                )
                target = (
                    ground_truth * mask.unsqueeze(0)
                    if mask is not None
                    else ground_truth
                )
                with torch.no_grad():
                    color_frame = frame if attribute_source == "target_frame" else 0
                    rotation_frame = (
                        frame if attribute_source == "target_frame" else 0
                    )
                    image = render(
                        local[index] if paired else predicted[index],
                        colors[color_frame],
                        rotations[rotation_frame],
                        scales,
                        opacities,
                        camera,
                        cam_m,
                        cam_c,
                        camera_id,
                    )
                metric_values["psnr"].append(compute_psnr(image, target))
                if workers is None:
                    metric_values["ssim"].append(compute_ssim(image, target))
                else:
                    pending.append(workers.submit(compute_ssim, image.cpu(), target.cpu()))
                if preview_dir is not None:
                    view_ids.append((int(frame), int(camera_id)))
                    if index in samples and camera_id in camera_ids[::2]:
                        rgb8 = image.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
                        Image.fromarray(rgb8).save(preview_dir / f"{frame}_{camera_id}.png")
                metric_values["lpips"].append(
                    compute_lpips(image, target, lpips_fn)
                )
                if mask is not None:
                    metric_values["fg_psnr"].append(
                        compute_fg_psnr(image, ground_truth, mask)
                    )

            metric_values["ssim"].extend(item.result() for item in pending)
        squared_sum = 0.0
        distance_sum = 0.0
        distance_count = 0
        for index, frame in enumerate(test_frame_ids):
            distance = np.linalg.norm(predicted[index] - means[frame], axis=-1)
            squared_sum += float(np.sum(distance * distance, dtype=np.float64))
            distance_sum += float(np.sum(distance, dtype=np.float64))
            distance_count += distance.size

    result = {
        method_key: {
            name: float(np.mean(values)) if values else -1.0
            for name, values in metric_values.items()
        },
        f"{method_key}_vertex_rmse_mm": float(
            np.sqrt(squared_sum / distance_count) * 1000.0
        ),
        f"{method_key}_vertex_mean_error_mm": float(
            distance_sum / distance_count * 1000.0
        ),
        "protocol": {
            "sequence": sequence,
            "params": str(params_path.resolve()),
            "prediction": str(prediction_dir.resolve()),
            "metadata": str(metadata_path.resolve()),
            "split": "contiguous_prefix_80_20",
            "test_frame_ids": test_frame_ids,
            "camera_ids": camera_ids,
            "render_count": len(metric_values["psnr"]),
            "lpips_backbone": "vgg",
            "method": method_key,
            "attribute_source": attribute_source,
            "render_mode": render_mode,
            "alignment_mode": prediction_metadata.get("partmm", {}).get(
                "alignment_mode"
            ),
        },
    }
    if paired:
        for suffix in ("vertex_rmse_mm", "vertex_mean_error_mm"):
            result[f"{method_key}_primary_{suffix}"] = result.pop(f"{method_key}_{suffix}")
        local_sse = 0.0
        local_sum = 0.0
        for index, frame in enumerate(test_frame_ids):
            distance = np.linalg.norm(local[index] - means[frame], axis=-1)
            local_sse += float(np.sum(distance * distance, dtype=np.float64))
            local_sum += float(np.sum(distance, dtype=np.float64))
        result[f"{method_key}_local_vertex_rmse_mm"] = float(
            np.sqrt(local_sse / distance_count) * 1000.0
        )
        result[f"{method_key}_local_vertex_mean_error_mm"] = local_sum / distance_count * 1000.0
        protocol = result["protocol"]
        protocol["local_prediction"] = str(Path(local_prediction_dir).resolve())
        local_info = json.loads(
            (Path(local_prediction_dir) / "metadata.json").read_text(encoding="utf-8")
        )
        residual = local_info.get("partmm", {}).get("articulation_residual")
        if residual is not None:
            protocol["local_articulation_residual"] = residual
        drift = local_info.get("partmm", {}).get("carry_drift")
        if drift is not None:
            protocol["local_carry_drift"] = drift
        if render_mode == "fusion":
            protocol.update(
                composition="coverage_fusion_before_camera_exposure",
                fusion_weights_sha256=weight_digest(fusion_weights),
            )
        elif render_mode == "guided":
            protocol.update(guided.protocol)
        else:
            protocol.update(composition="mean_before_camera_exposure", weights=[0.5, 0.5])
    if ssim_workers:
        result["protocol"]["ssim_workers"] = ssim_workers
    if preview_dir is not None:
        rows = [
            dict(frame=frame, camera=camera, **{
                name: float(values[i]) for name, values in metric_values.items()
                if len(values) == len(view_ids)
            }) for i, (frame, camera) in enumerate(view_ids)
        ]
        (preview_dir / "views.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main():
    parser = argparse.ArgumentParser(
        description='Render and evaluate a full human-Gaussian prediction on the paper protocol.',
    )
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--prediction-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--d3dgs-root", required=True)
    parser.add_argument("--release-root", required=True)
    parser.add_argument("--dna-results-dir", required=True)
    parser.add_argument("--actorshq-results-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--num-cameras", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--method-key", default="partmm")
    parser.add_argument(
        "--attribute-source",
        choices=("target_frame", "canonical_frame"),
        default="target_frame",
    )
    parser.add_argument(
        "--render-mode", choices=("standard", "support", "paired", "fusion", "guided"), default="standard",
        help="Optional RGB/coverage refinement on black. Standard preserves the published evaluator.",
    )
    parser.add_argument(
        "--local-prediction-dir",
        help="Compact local_partmm export for paired, fusion or guided mode. Each geometry is rendered separately.",
    )
    parser.add_argument("--fusion-weights", help="Offline learned coverage_fusion .npz weights")
    parser.add_argument("--surface-color-dir", help="Optional training-only body texture cache for ActorsHQ")
    parser.add_argument("--shape-blend-dir", help="Optional ActorsHQ camera blend calibrated on training views")
    parser.add_argument("--dna-support-dir", help="Training-only appearance cache for registered DNA")
    parser.add_argument("--guide-dir", help="Precomputed pose guidance for guided mode")
    parser.add_argument("--guide-weights", help="Sequence-specific guided matte .npz weights")
    parser.add_argument("--preview-dir", help="Optional fixed-view PNGs and per-view metrics")
    parser.add_argument("--ssim-workers", type=int, default=0, help="Optional ordered CPU SSIM workers (0-4)")
    args = parser.parse_args()
    result = evaluate_partmm(
        args.sequence,
        args.prediction_dir,
        args.output,
        d3dgs_root=args.d3dgs_root,
        release_root=args.release_root,
        dna_results_dir=args.dna_results_dir,
        actorshq_results_dir=args.actorshq_results_dir,
        data_dir=args.data_dir,
        num_cameras=args.num_cameras,
        gpu=args.gpu,
        method_key=args.method_key,
        attribute_source=args.attribute_source,
        render_mode=args.render_mode,
        local_prediction_dir=args.local_prediction_dir,
        fusion_weights=args.fusion_weights,
        guide_dir=args.guide_dir,
        guide_weights=args.guide_weights,
        surface_color_dir=args.surface_color_dir,
        dna_support_dir=args.dna_support_dir,
        shape_blend_dir=args.shape_blend_dir,
        preview_dir=args.preview_dir,
        ssim_workers=args.ssim_workers,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
