"""WinCLIP score-calibration experiments."""

from __future__ import annotations

import argparse


def main() -> None:
    """Run an experiment command."""
    parser = argparse.ArgumentParser(prog="cnsr-net-post")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-data", help="check dataset layouts and counts")
    validate.add_argument("--datasets", nargs="+", default=["mvtec", "visa", "realiad"])
    validate.add_argument("--data-root", default="dataset")

    cache = commands.add_parser("cache", help="cache WinCLIP image and text features")
    cache.add_argument("--datasets", nargs="+", default=["mvtec", "visa"])
    cache.add_argument("--data-root", default="dataset")
    cache.add_argument("--weights", default="weights/clip/ViT-B-16.pt")
    cache.add_argument("--backbone", default="ViT-B-16")
    cache.add_argument("--output", default="artifacts/score_cache/winclip_vit_b16")
    cache.add_argument("--device", default="cuda")
    cache.add_argument("--batch-size", type=int, default=8)
    cache.add_argument("--limit", type=int)
    cache.add_argument("--categories", nargs="*")
    cache.add_argument("--resume", action="store_true")

    prior = commands.add_parser("imagenet-prior", help="estimate ImageNet validation embedding mean/covariance")
    prior.add_argument("--data-dir", default="dataset/imagenet-1k/data")
    prior.add_argument("--weights", default="weights/clip/ViT-B-16.pt")
    prior.add_argument("--backbone", default="ViT-B-16")
    prior.add_argument("--output", default="artifacts/priors/imagenet_vit_b16.npz")
    prior.add_argument("--device", default="cuda")
    prior.add_argument("--batch-size", type=int, default=64)
    prior.add_argument("--max-images", type=int)

    analyze = commands.add_parser("analyze", help="run leave-one-category-out FPR and global-logit analysis")
    analyze.add_argument("--cache", default="artifacts/score_cache/winclip_vit_b16")
    analyze.add_argument("--prior")
    analyze.add_argument("--fpr-only", action="store_true", help="run the first decision point without an ImageNet prior")
    analyze.add_argument("--output", default="artifacts/stage1")
    analyze.add_argument("--datasets", nargs="+", default=["mvtec", "visa"])
    analyze.add_argument("--bootstrap", type=int, default=1000)
    analyze.add_argument("--seed", type=int, default=2026)

    intervention = commands.add_parser("intervene", help="run fixed-image prompt interventions")
    intervention.add_argument("--cache", default="artifacts/score_cache/winclip_vit_b16")
    intervention.add_argument("--prior")
    intervention.add_argument("--weights", default="weights/clip/ViT-B-16.pt")
    intervention.add_argument("--backbone", default="ViT-B-16")
    intervention.add_argument("--output", default="artifacts/stage2")
    intervention.add_argument("--datasets", nargs="+", default=["mvtec", "visa"])
    intervention.add_argument("--categories", nargs="*")
    intervention.add_argument("--variants", default="configs/prompt_variants.yaml")
    intervention.add_argument("--device", default="cuda")
    intervention.add_argument("--bootstrap", type=int, default=200)
    intervention.add_argument("--fit-bootstrap", type=int, default=2000)
    intervention.add_argument("--seed", type=int, default=2026)

    sample_size = commands.add_parser(
        "sample-size",
        help="measure q95/q99 estimation stability versus the number of normal training images",
    )
    sample_size.add_argument("--cache", default="artifacts/score_cache/winclip_vit_b16_confirmed")
    sample_size.add_argument("--datasets", nargs="+", default=["mvtec", "visa"])
    sample_size.add_argument("--output", default="artifacts/sample_size_nogpu1")
    sample_size.add_argument(
        "--sample-sizes",
        nargs="+",
        type=int,
        default=[
            5,
            10,
            20,
            30,
            50,
            60,
            75,
            100,
            125,
            150,
            175,
            200,
            215,
            225,
            240,
            250,
            260,
            275,
            300,
            325,
            350,
            375,
            390,
            400,
            450,
            500,
            525,
            540,
            550,
            600,
            650,
            700,
            750,
            800,
            850,
            900,
        ],
    )
    sample_size.add_argument("--bootstrap", type=int, default=1000)
    sample_size.add_argument("--seed", type=int, default=2026)

    normal_shift = commands.add_parser(
        "audit-normal-shift",
        help="compare train/good and test/good score distributions and verify cached preprocessing",
    )
    normal_shift.add_argument("--cache", default="artifacts/score_cache/winclip_vit_b16_confirmed")
    normal_shift.add_argument("--data-root", default="dataset")
    normal_shift.add_argument("--datasets", nargs="+", default=["mvtec", "visa"])
    normal_shift.add_argument("--weights", default="weights/clip/ViT-B-16.pt")
    normal_shift.add_argument("--backbone", default="ViT-B-16")
    normal_shift.add_argument("--device", default="cuda")
    normal_shift.add_argument("--output", default="artifacts/normal_split_audit_nogpu1")
    normal_shift.add_argument("--verify-images-per-split", type=int, default=2)
    normal_shift.add_argument("--calibration-sample-size", type=int, default=200)
    normal_shift.add_argument("--null-replicates", type=int, default=5000)
    normal_shift.add_argument("--exchangeability-replicates", type=int, default=10000)
    normal_shift.add_argument("--seed", type=int, default=2026)

    source_prior = commands.add_parser(
        "industrial-prior",
        help="compare leave-one-category-out industrial means with ImageNet centering",
    )
    source_prior.add_argument("--cache", default="artifacts/score_cache/winclip_vit_b16_confirmed")
    source_prior.add_argument("--imagenet-stage1", default="artifacts/stage1_nogpu1/stage1_summary.json")
    source_prior.add_argument("--datasets", nargs="+", default=["mvtec", "visa"])
    source_prior.add_argument("--output", default="artifacts/industrial_prior_nogpu1")

    args = parser.parse_args()
    if args.command == "validate-data":
        from .data import validate_datasets

        validate_datasets(args.data_root, args.datasets)
        return
    if args.command == "cache":
        from .cache import run_cache

        run_cache(args)
        return
    if args.command == "imagenet-prior":
        from .imagenet import run_imagenet_prior

        run_imagenet_prior(args)
        return
    if args.command == "analyze":
        from .analysis import run_stage1_analysis

        run_stage1_analysis(args)
        return
    if args.command == "intervene":
        from .intervention import run_intervention

        run_intervention(args)
        return
    if args.command == "sample-size":
        from .sample_size import run_sample_size_analysis

        run_sample_size_analysis(args)
        return
    if args.command == "audit-normal-shift":
        from .normal_shift import run_normal_shift_audit

        run_normal_shift_audit(args)
        return
    if args.command == "industrial-prior":
        from .source_prior import run_industrial_prior_analysis

        run_industrial_prior_analysis(args)
        return
    parser.error(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
