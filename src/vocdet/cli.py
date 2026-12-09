"""Command-line entry point `vocdet`. Subcommands are added as their phases are implemented."""

import argparse
import logging
from pathlib import Path

from vocdet import __version__

logger = logging.getLogger(__name__)

# The test split is deliberately absent: only scripts/final_test_eval.py may score it, once per
# model and with a logged reason for any rerun (hard rule 4).
CLI_SPLITS = ("train", "val")


def add_data_dir_arguments(parser: argparse.ArgumentParser) -> None:
    """--data-dir, --data-config, --resolve-only: shared by commands that read prepared data."""
    parser.add_argument(
        "--data-dir",
        default="kaggle",
        help="voc_prepared/ path, or 'kaggle' (search /kaggle/input for the configured prep run).",
    )
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/voc2012.yaml"))
    parser.add_argument(
        "--resolve-only", action="store_true", help="Print the data path and exit (CPU check)."
    )


def resolve_data_dir(args: argparse.Namespace) -> Path:
    if args.data_dir != "kaggle":
        return Path(args.data_dir)
    from vocdet.config import DataConfig, load_job_config
    from vocdet.data.prepare import find_prepared_dir

    return find_prepared_dir(load_job_config(args.data_config, DataConfig).prep_run_id)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch.

    Plain argparse on purpose: the CLI has no hidden framework magic to explain.
    """
    parser = argparse.ArgumentParser(prog="vocdet", description=__doc__)
    parser.add_argument("--version", action="version", version=f"vocdet {__version__}")
    sub = parser.add_subparsers(dest="command")

    download = sub.add_parser("download", help="Download, verify, and extract VOC2012 trainval.")
    download.add_argument("--root", type=Path, default=Path("data"), help="Data root folder.")

    parse = sub.add_parser("parse", help="Parse VOC XML annotations into a parquet table.")
    parse.add_argument("--voc-dir", type=Path, default=Path("data/VOCdevkit/VOC2012"))
    parse.add_argument("--out", type=Path, default=Path("data/processed/annotations.parquet"))

    splits = sub.add_parser("splits", help="Write the frozen train/val/test ID lists.")
    splits.add_argument("--voc-dir", type=Path, default=Path("data/VOCdevkit/VOC2012"))
    splits.add_argument("--out-dir", type=Path, default=Path("splits"))

    export = sub.add_parser("export", help="Export YOLO layout and COCO JSON for every split.")
    export.add_argument(
        "--annotations", type=Path, default=Path("data/processed/annotations.parquet")
    )
    export.add_argument("--voc-dir", type=Path, default=Path("data/VOCdevkit/VOC2012"))
    export.add_argument("--splits-dir", type=Path, default=Path("splits"))
    export.add_argument("--out-dir", type=Path, default=Path("data/prepared"))
    export.add_argument("--mode", choices=["symlink", "copy"], default="symlink")

    integrity = sub.add_parser("integrity", help="Check counts, files, boxes; log class counts.")
    integrity.add_argument(
        "--annotations", type=Path, default=Path("data/processed/annotations.parquet")
    )
    integrity.add_argument("--voc-dir", type=Path, default=Path("data/VOCdevkit/VOC2012"))
    integrity.add_argument("--splits-dir", type=Path, default=Path("splits"))

    eda = sub.add_parser("eda", help="EDA tables (results/eda), figures, and reports/EDA.md.")
    eda.add_argument("--annotations", type=Path, default=Path("data/processed/annotations.parquet"))
    eda.add_argument("--voc-dir", type=Path, default=Path("data/VOCdevkit/VOC2012"))
    eda.add_argument("--splits-dir", type=Path, default=Path("splits"))
    eda.add_argument("--results-dir", type=Path, default=Path("results/eda"))
    eda.add_argument("--report", type=Path, default=Path("reports/EDA.md"))

    prepare = sub.add_parser(
        "prepare", help="Full data pipeline (the Kaggle prep kernel runs this)."
    )
    prepare.add_argument("--download-root", type=Path, default=Path("data"))
    prepare.add_argument("--splits-dir", type=Path, default=Path("splits"))
    prepare.add_argument("--out-dir", type=Path, default=Path("data/voc_prepared"))
    prepare.add_argument("--mode", choices=["symlink", "copy"], default="copy")

    ev = sub.add_parser("eval", help="Evaluate a predictions JSON on a split (the one evaluator).")
    ev.add_argument("--pred", type=Path, required=True, help="Predictions JSON (eval/schema.py).")
    ev.add_argument("--split", choices=CLI_SPLITS, default="val")
    ev.add_argument("--annotations", type=Path, default=Path("data/processed/annotations.parquet"))
    ev.add_argument("--splits-dir", type=Path, default=Path("splits"))
    ev.add_argument("--out", type=Path, help="Write metrics JSON here (default: print only).")

    errors = sub.add_parser("errors", help="TIDE-lite error analysis of a predictions JSON.")
    errors.add_argument("--pred", type=Path, required=True)
    errors.add_argument("--split", choices=CLI_SPLITS, default="val")
    errors.add_argument("--threshold", type=float, default=0.5, help="Minimum detection score.")
    errors.add_argument(
        "--annotations", type=Path, default=Path("data/processed/annotations.parquet")
    )
    errors.add_argument("--splits-dir", type=Path, default=Path("splits"))
    errors.add_argument("--out-dir", type=Path, required=True)

    zs = sub.add_parser("zero-shot", help="E0b: evaluate a COCO-pretrained YOLO on VOC val.")
    zs.add_argument("--config", type=Path, required=True)
    add_data_dir_arguments(zs)
    zs.add_argument("--out-dir", type=Path, help="Run folder (default: runs/<run_id>).")
    zs.add_argument("--limit", type=int, help="Only the first N images (local smoke test).")
    zs.add_argument("--device", help="e.g. cpu or 0 (default: Ultralytics picks).")

    tf = sub.add_parser("train-frcnn", help="Train Faster R-CNN (E0a-frcnn, E1).")
    tf.add_argument("--config", type=Path, required=True)
    add_data_dir_arguments(tf)
    tf.add_argument("--out-dir", type=Path, help="Run folder (default: runs/<run_id>).")
    resume = tf.add_mutually_exclusive_group()
    resume.add_argument("--resume", type=Path, help="last.pt of an interrupted run.")
    resume.add_argument(
        "--resume-run",
        help="Run ID of an interrupted run attached as a kernel source: resume from its "
        "<run_id>/weights/last.pt under /kaggle/input (ADR-012).",
    )

    pr = sub.add_parser("predict", help="Detect objects in a folder of images (deployed model).")
    pr.add_argument("--images", type=Path, required=True, help="Folder of JPEG/PNG/WebP images.")
    pr.add_argument(
        "--out", type=Path, required=True, help="Writes annotated/, detections.{json,csv}."
    )
    pr.add_argument("--backend", choices=["onnx", "pytorch"], default="onnx")
    pr.add_argument("--weights", type=Path, help="Default: runs/<run_id>/weights/best.{onnx,pt}.")
    pr.add_argument("--conf", type=float, help="Default: the operating threshold (val F1-optimal).")
    pr.add_argument("--classes", help="Comma-separated VOC class names to keep (default: all).")
    pr.add_argument("--deploy-config", type=Path, default=Path("configs/deploy.yaml"))
    pr.add_argument("--results-dir", type=Path, default=Path("results"))

    ty = sub.add_parser("train-yolo", help="Fine-tune YOLO26 with Ultralytics (E0a-yolo, E2-E5).")
    ty.add_argument("--config", type=Path, required=True)
    add_data_dir_arguments(ty)
    ty.add_argument("--out-dir", type=Path, help="Run folder (default: runs/<run_id>).")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    if args.command == "download":
        from vocdet.data.download import download_voc2012

        voc_dir = download_voc2012(args.root)
        logger.info("VOC2012 ready at %s", voc_dir)
        return 0
    if args.command == "parse":
        from vocdet.data.parse_voc import build_annotations

        build_annotations(args.voc_dir, args.out)
        return 0
    if args.command == "splits":
        from vocdet.data.splits import build_splits

        build_splits(args.voc_dir, args.out_dir)
        return 0
    if args.command == "export":
        import pandas as pd

        from vocdet.data.export_coco import export_coco
        from vocdet.data.export_yolo import export_yolo
        from vocdet.data.splits import load_splits

        annotations = pd.read_parquet(args.annotations)
        split_ids = load_splits(args.splits_dir)
        image_dir = args.voc_dir / "JPEGImages"
        export_yolo(annotations, split_ids, image_dir, args.out_dir / "yolo", mode=args.mode)
        export_coco(annotations, split_ids, args.out_dir / "coco")
        return 0
    if args.command == "integrity":
        import pandas as pd

        from vocdet.data.integrity import check_integrity
        from vocdet.data.splits import load_splits

        annotations = pd.read_parquet(args.annotations)
        check_integrity(annotations, load_splits(args.splits_dir), args.voc_dir)
        return 0
    if args.command == "eda":
        import pandas as pd

        from vocdet.data.eda import run_eda
        from vocdet.data.splits import load_splits

        annotations = pd.read_parquet(args.annotations)
        splits_ = load_splits(args.splits_dir)
        run_eda(annotations, splits_, args.voc_dir, args.results_dir, args.report)
        return 0
    if args.command == "prepare":
        from vocdet.data.download import download_voc2012
        from vocdet.data.prepare import prepare_all

        voc_dir = download_voc2012(args.download_root)
        prepare_all(voc_dir, args.splits_dir, args.out_dir, image_mode=args.mode)
        return 0
    if args.command == "eval":
        import json

        import pandas as pd

        from vocdet.data.splits import load_splits
        from vocdet.eval.evaluator import evaluate, write_metrics
        from vocdet.eval.schema import ground_truth_from_annotations, read_predictions

        image_ids = load_splits(args.splits_dir)[args.split]
        gt = ground_truth_from_annotations(pd.read_parquet(args.annotations), image_ids)
        metrics = evaluate(read_predictions(args.pred), gt)
        if args.out:
            write_metrics(metrics, args.out)
        print(json.dumps(metrics, indent=2))  # noqa: T201  (CLI output)
        return 0
    if args.command == "errors":
        import pandas as pd

        from vocdet.data.splits import load_splits
        from vocdet.eval.error_analysis import analyze, write_error_analysis
        from vocdet.eval.schema import ground_truth_from_annotations, read_predictions

        image_ids = load_splits(args.splits_dir)[args.split]
        gt = ground_truth_from_annotations(pd.read_parquet(args.annotations), image_ids)
        result = analyze(read_predictions(args.pred), gt, score_threshold=args.threshold)
        write_error_analysis(result, args.out_dir)
        return 0
    if args.command == "zero-shot":
        from vocdet.config import ZeroShotConfig, load_job_config
        from vocdet.eval.zero_shot import run_zero_shot
        from vocdet.utils.run_meta import resolve_run_id

        cfg = load_job_config(args.config, ZeroShotConfig)
        data_dir = resolve_data_dir(args)
        if args.resolve_only:
            print(f"Prepared data: {data_dir}")  # noqa: T201  (CLI output)
            return 0
        out_dir = args.out_dir or Path("runs") / resolve_run_id(cfg.exp_id)
        run_zero_shot(cfg, args.config, data_dir, out_dir, limit=args.limit, device=args.device)
        return 0
    if args.command == "train-frcnn":
        from vocdet.config import FrcnnConfig, load_job_config
        from vocdet.train.train_frcnn import train_frcnn
        from vocdet.utils.run_meta import resolve_run_id

        cfg = load_job_config(args.config, FrcnnConfig)
        data_dir = resolve_data_dir(args)
        resume = args.resume
        if args.resume_run:
            from vocdet.utils.kaggle_input import find_run_file

            resume = find_run_file(args.resume_run, "weights/last.pt")
        if args.resolve_only:
            print(f"Prepared data: {data_dir}")  # noqa: T201  (CLI output)
            print(f"Resume from: {resume}")  # noqa: T201
            return 0
        out_dir = args.out_dir or Path("runs") / resolve_run_id(cfg.exp_id)
        train_frcnn(cfg, args.config, data_dir, out_dir, resume=resume)
        return 0
    if args.command == "predict":
        from vocdet.config import DeployConfig, load_job_config
        from vocdet.constants import VOC_CLASSES
        from vocdet.inference.batch import predict_folder
        from vocdet.inference.service import default_weights, load_detector, operating_threshold

        cfg = load_job_config(args.deploy_config, DeployConfig)
        classes = None
        if args.classes:
            names = [c.strip() for c in args.classes.split(",") if c.strip()]
            unknown = sorted(set(names) - set(VOC_CLASSES))
            if unknown:
                parser.error(f"unknown classes {unknown}; valid: {', '.join(VOC_CLASSES)}")
            classes = {VOC_CLASSES.index(c) for c in names}
        weights = args.weights or default_weights(cfg, args.backend, Path.cwd())
        detector = load_detector(cfg, args.backend, weights)
        conf = args.conf if args.conf is not None else operating_threshold(cfg, args.results_dir)
        predict_folder(detector, args.images, args.out, conf, classes, model=cfg.run_id)
        return 0
    if args.command == "train-yolo":
        from vocdet.config import YoloConfig, load_job_config
        from vocdet.train.train_yolo import train_yolo
        from vocdet.utils.run_meta import resolve_run_id

        cfg = load_job_config(args.config, YoloConfig)
        data_dir = resolve_data_dir(args)
        if args.resolve_only:
            print(f"Prepared data: {data_dir}")  # noqa: T201  (CLI output)
            return 0
        out_dir = args.out_dir or Path("runs") / resolve_run_id(cfg.exp_id)
        train_yolo(cfg, args.config, data_dir, out_dir)
        return 0
    parser.print_help()
    return 0
