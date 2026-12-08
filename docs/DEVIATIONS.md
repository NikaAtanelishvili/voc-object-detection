# Deviations from PLAN.md

Every departure from `PLAN.md` is logged here at the moment it happens (CLAUDE.md work loop).

## Entry template

```
### YYYY-MM-DD — P<x>.<y> — <short title>
- **Planned:** what PLAN.md says
- **Actual:** what was done instead
- **Reason:** why
- **Impact:** effect on scope, schedule, results, or other tasks
- **ADR:** link, or "none"
```

## Entries

### 2026-10-28 — P0.1 — Repo created by the agent, not the human
- **Planned:** [MANUAL] the human creates the GitHub repo, clones it, copies `CLAUDE.md`/`PLAN.md` in.
- **Actual:** the agent ran `git init` in the existing local folder and `gh repo create voc-object-detection --public`,
  then pushed. No clone step because the folder already held the plan files.
- **Reason:** the owner explicitly asked the agent to do it (`gh` is installed and authenticated).
- **Impact:** none on deliverables. Same public repo, same first commit.
- **ADR:** none

### 2026-10-28 — P0.1 — Minimal `.gitignore` committed before P0.2
- **Planned:** `.gitignore` is created in P0.2.
- **Actual:** a one-line `.gitignore` (`.env`) is part of the first commit; P0.2 extends it.
- **Reason:** a real `.env` with tokens already exists in the folder; it must be ignored before the first `git add`.
- **Impact:** none.
- **ADR:** none

### 2026-10-28 — P0.6 — Extra folders `configs/kaggle/` and `results/env/`
- **Planned:** `PLAN.md` §2 lists `configs/data/` and `configs/experiments/` only; smoke-kernel output only
  feeds `docs/ENVIRONMENT.md`.
- **Actual:** non-experiment kernel configs (starting with `env_check.yaml`) live in `configs/kaggle/`. The
  smoke kernel's `env.json` and `kaggle_run.json` (≈3 KB total) are committed under `results/env/`.
- **Reason:** `kaggle_run.py` needs a validated config for every kernel, and `env_check` is not an
  experiment. Committing the raw JSON means every fact in `ENVIRONMENT.md` has a checked-in source
  (hard rule 3 spirit), since `runs/` is gitignored.
- **Impact:** none on experiments; two small extra folders.
- **ADR:** none

### 2026-10-28 — P0.6 — `src/vocdet/config.py` started early
- **Planned:** `config.py` is in the layout but no task creates it before experiment configs exist.
- **Actual:** created in P0.6 with `JobConfig`/`KaggleSettings` only (`extra="allow"` at the top level until
  experiment sections get their own models).
- **Reason:** CLAUDE.md requires YAML configs validated by pydantic, and `kaggle_run.py --config` is the
  first consumer.
- **Impact:** later phases extend this module instead of creating it.
- **ADR:** none

### 2026-10-28 — P0.3 — CI matrix on Python 3.11 and 3.13
- **Planned:** CI on Python 3.11.
- **Actual:** CI runs `make check` on both 3.11 and 3.13 (`fail-fast: false`).
- **Reason:** the `env_check` kernel showed that Kaggle runs Python 3.13.15 (`docs/ENVIRONMENT.md`), so code
  that runs on Kaggle must be tested on 3.13. The owner approved this at the Phase 0 gate.
- **Impact:** about 15 s more CI time per push. Code must pass on both versions.
- **ADR:** none

### 2026-10-28 — P0.3 — CI runner pinned to `ubuntu-24.04`
- **Planned:** "Ubuntu" (implemented as `ubuntu-latest`).
- **Actual:** `runs-on: ubuntu-24.04`.
- **Reason:** GitHub warned that `ubuntu-latest` is migrating to Ubuntu 26. Pinning avoids a surprise image
  change mid-project. The owner approved this at the Phase 0 gate.
- **Impact:** none functionally. Revisit after the project ends.
- **ADR:** none

### 2026-10-28 — P7.4 — App Docker image on Python 3.13
- **Planned:** "python slim" (no version given).
- **Actual:** the Dockerfile will use a Python **3.13** slim base. PLAN.md P7.4 is updated to match.
- **Reason:** Kaggle trains on 3.13, so serving on the same minor version avoids version skew between
  training and serving. The owner approved this at the Phase 0 gate. ultralytics, onnxruntime, openvino,
  and onnx all ship 3.13-compatible Linux wheels (`docs/ENVIRONMENT.md`).
- **Impact:** CI already tests 3.13. No other change.
- **ADR:** none (ADR-004 will reference it)

### 2026-10-28 — P4.1 — Added acceptance criterion: Kaggle torch must stay untouched
- **Planned:** P4.1 maps configs onto Ultralytics `train()`; it said nothing about install side effects.
- **Actual:** P4.1 now also requires that installing the pinned ultralytics on Kaggle leaves the
  preinstalled torch/torchvision unchanged. The runner records their versions before and after the
  install and fails the run if they differ. PLAN.md P4.1 is updated to match.
- **Reason:** owner request. A pip resolver upgrade of torch would break the CUDA build and waste GPU
  quota. ultralytics 8.4.191 only requires `torch>=1.8.0`, so no change is expected, but it must be
  proven, not assumed.
- **Impact:** a small change to `kaggle/templates/runner.py.j2` plus a test, done in P4.1.
- **ADR:** none

### 2026-10-28 — P1.1 — Python floor raised from 3.10 to 3.11
- **Planned:** Python ≥3.10 (PLAN.md §1, CLAUDE.md code style, ADR-001).
- **Actual:** `requires-python = ">=3.11"`, ruff target `py311`. PLAN.md §1 and CLAUDE.md are updated to match.
- **Reason:** Kaggle runs 3.13, CI tests 3.11 and 3.13, and kaggle, pre-commit, and onnxruntime all need ≥3.11.
  Owner decision.
- **Impact:** removes the version markers from the dev dependencies. Python 3.10 is no longer supported.
- **ADR:** [ADR-005](DECISIONS.md#adr-005-python-311-floor)

### 2026-10-28 — P1.1 — Fallback mirror is pjreddie.com, not the Ultralytics assets mirror
- **Planned:** fallback = Ultralytics assets mirror, verified with torchvision's MD5 (PLAN.md §3).
- **Actual:** fallback = `https://pjreddie.com/media/files/VOCtrainval_11-May-2012.tar`, verified with the
  same torchvision MD5.
- **Reason:** the Ultralytics mirror serves a `.zip` (1,950,180,009 bytes), not the official `.tar`
  (1,999,639,040 bytes), so the MD5 check in the plan cannot apply to it. pjreddie.com serves a tar of the
  identical size. Reported under hard rule 8; the owner chose this option.
- **Impact:** none on data, provided the MD5 matches. pjreddie.com is a personal site and the MD5 is the
  only integrity guarantee (ADR-006).
- **ADR:** [ADR-006](DECISIONS.md#adr-006-voc2012-download-source-and-integrity-check)

### 2026-10-28 — P1.2 — `VOC_CLASSES` created before P1.3; only trainval XMLs parsed
- **Planned:** `constants.py` belongs to P1.3. P1.2 parses `Annotations/*.xml`.
- **Actual:** P1.2 creates `constants.py` with `VOC_CLASSES` only, because `class_id` needs it. P1.3 adds
  `COCO_TO_VOC` and its tests. P1.2 parses the images listed in `ImageSets/Main/trainval.txt`, not every
  XML in `Annotations/`.
- **Reason:** the parser cannot assign `class_id` without the class list. `Annotations/` also contains
  action- and layout-only images that are not part of the detection task, and the expected counts in §3
  refer to the Main lists.
- **Impact:** none on later tasks. P1.7 still checks the counts against §3.
- **ADR:** [ADR-007](DECISIONS.md#adr-007-canonical-annotation-table-and-coordinate-convention)

### 2026-10-28 — P1.8 — Sample grid saved as JPEG
- **Planned:** `reports/figures/eda_*.png`.
- **Actual:** the 12-image sample grid is `eda_samples.jpg` (quality 80). The other six figures are PNG.
- **Reason:** as PNG the photo grid is 2.67 MB, over the 500 KB figure limit (hard rule 2) and the
  1 MB pre-commit guard. As JPEG it is about 360 KB.
- **Impact:** none.
- **ADR:** none

### 2026-10-28 — P1.9 — Prep output under the run folder; `prepare.py` and `pull_pattern` added
- **Planned:** the kernel writes `/kaggle/working/voc_prepared/`. The layout (§2) has no `prepare.py`.
- **Actual:**
  - Output goes to `/kaggle/working/<run_id>/voc_prepared/`, so training kernels mount it at
    `/kaggle/input/vocdet-prepare-data/<run_id>/voc_prepared` (to be verified by the first GPU kernel and
    recorded in `configs/data/voc2012.yaml`).
  - The pipeline is one function, `src/vocdet/data/prepare.py::prepare_all`, exposed as `vocdet prepare`.
  - `KaggleSettings.pull_pattern` (a regex) limits what `kaggle_pull.py` downloads. `kaggle_run.py` saves
    the config into the kernel folder so the pull can read it.
- **Reason:** keeping every output under `<run_id>/` keeps the runner contract from P0.6, where
  `kaggle_pull.py` uses `<run_id>/kaggle_run.json` to tell runs apart. The run ID in the mount path also
  pins which data version a training run used. Without a pull filter, the pull would download about 2 GB
  of copied images.
- **Impact:** training configs reference a path containing the prep run ID. A new prep run means updating
  `configs/data/voc2012.yaml`.
- **ADR:** none

### 2026-10-28 — P1.4/P1.9 — Full VOC2012 download and pipeline run locally
- **Planned:** data preparation runs on a Kaggle CPU kernel (P1.9). Local work uses small fixtures.
- **Actual:** the 2 GB trainval tar was also downloaded locally with `vocdet download` (MD5 verified from
  the Oxford host). The full pipeline was then run locally: parse, splits, integrity, export (symlink
  mode), EDA, and `vocdet prepare` into the scratchpad. Local disk use on 2026-10-28: `data/` = 3.9 GB
  (`downloads/` 1.9 GB tar, `VOCdevkit/` 2.0 GB extracted, `prepared/` 96 MB, `processed/` 336 KB), plus
  97 MB of symlinks and labels in the session scratchpad.
- **Reason:** P1.4 needs the official `ImageSets/Main` lists, which exist only inside the tar. Running
  locally also caught issues before spending a Kaggle session: it validated every real box, revealed the
  2.67 MB sample figure, and gave a reference to compare the Kaggle outputs against byte for byte.
- **Impact:** about 4 GB of local disk; `data/` is gitignored. It can be deleted with `rm -rf data/` and
  rebuilt with `vocdet download` + `vocdet prepare --mode symlink`. The committed EDA outputs come from
  the local run, and the Kaggle run reproduced them byte for byte (`docs/ENVIRONMENT.md`). The owner was
  not told before the download; this entry was added at the owner's request at the Phase 1 gate.
- **ADR:** none

### 2026-10-28 — P5.1 — Bootstrap confidence intervals added (owner decision)
- **Planned:** the P5.1 comparison tables report point estimates only.
- **Actual:** P5.1 also reports a bootstrap 95% CI on val mAP50 (images resampled with replacement,
  ~200 iterations, fixed seed). PLAN.md P5.1 is updated.
- **Reason:** val has only 572 images, so differences between runs need an uncertainty estimate before
  they are interpreted. Owner request at the Phase 1 gate.
- **Impact:** extra CPU time in P5.1 (about 200 evaluator calls per run) and one more tested module. Runs
  must keep `predictions_val.json`, which the run artifact contract already requires.
- **ADR:** none (P5.1 may add one if the resampling scheme needs a decision)

### 2026-10-28 — P4.1 — Writable YOLO dataset root on Kaggle: symlinked images, copied labels (owner decision)
- **Planned:** P4.1 says nothing about where Ultralytics reads the dataset on Kaggle.
- **Actual:** P4.1 now builds a writable dataset root in `/kaggle/working/`. It symlinks the images from
  the read-only `/kaggle/input` mount, copies only the label files, and writes a fresh `voc_yolo.yaml`.
  PLAN.md P4.1 is updated.
- **Reason:** resolves Phase 1 open issue 2. The prep kernel's yaml points at its own `/kaggle/working`,
  and Ultralytics writes label `.cache` files next to the labels, which fails on the read-only mount.
  Symlinks avoid copying 2 GB of images per run.
- **Impact:** a few seconds of setup per YOLO run. It must be verified that Ultralytics maps image paths to
  label paths without resolving the symlinks.
- **ADR:** none

### 2026-10-28 — P2.6 — torch guard in the runner implemented before P4.1; new `eval/zero_shot.py`
- **Planned:** the torch/torchvision install guard is a P4.1 acceptance criterion. The layout (§2) has no
  zero-shot module.
- **Actual:** `kaggle/templates/runner.py.j2` now installs `kaggle.pip` packages under a constraints file
  that pins the preinstalled torch/torchvision. It records their versions before and after the install
  (`kaggle_run.json`) and exits if they changed. The E0b flow lives in `src/vocdet/eval/zero_shot.py`,
  exposed as `vocdet zero-shot`. `find_prepared_dir` (in `data/prepare.py`) locates the mounted data.
- **Reason:** E0b is the first kernel that installs ultralytics, so the owner's requirement applies now.
  The zero-shot flow (predict, evaluate, write the run artifacts) is not a model adapter, so it does not
  belong in `predict.py`.
- **Impact:** P4.1 only has to confirm the guard on the training kernel.
- **ADR:** [ADR-010](DECISIONS.md#adr-010-linux-only-lock-resolution-and-the-ultralytics-pin)

### 2026-10-29 — P0.3 (found in P3.2) — CPU torch index mapping was lost for Phases 1–2
- **Planned:** P0.3: CI and local installs use CPU-only torch/torchvision wheels, via
  `[tool.uv.sources]` mapping them to the `pytorch-cpu` index.
- **Actual:** commit `f2ded7a` (P1.1) ran `uv remove torch torchvision` to keep the Python-floor commit
  separate. That command also deletes the packages' `[tool.uv.sources]` entries. The following `uv add`
  then resolved CUDA builds from PyPI (`2.11.0` with `nvidia-*` dependencies). From `f2ded7a` until this
  fix, CI and the local environment ran CUDA torch on CPU machines. It was noticed when the installed
  version printed `2.11.0+cu130`.
- **Reason:** a side effect of `uv remove` that was not checked at the time.
- **Impact:** no effect on any result. Kaggle installs our package with `--no-deps` and uses its own
  `2.11.0+cu128`, and E0b ran there. CI downloaded much larger wheels (cached after the first run). The
  sources table is restored, and `uv.lock` again pins `torch==2.11.0+cpu` / `torchvision==0.26.0+cpu`;
  all tests pass on them. Lesson: after `uv remove`, check the `[tool.uv.sources]` table.
- **ADR:** none

### 2026-10-29 — P3.3 before P3.2; explicit LR function instead of `MultiStepLR`
- **Planned:** task order P3.2 (training loop) → P3.3 (`predict_frcnn`). P3.2 uses `MultiStepLR` at
  epochs [8, 11] plus a 500-iteration linear warm-up.
- **Actual:**
  - P3.3 is implemented and committed first, because the training loop's validation step calls
    `predict_frcnn`.
  - The learning rate comes from one explicit function, `lr_at(step, epoch)`: linear warm-up over the
    first `warmup_iters` iterations, multiplied by 0.1 for each milestone epoch reached. This is the same
    schedule as `MultiStepLR` (gamma 0.1) combined with a warm-up, without two interacting scheduler
    objects.
- **Reason:** a dependency between tasks. And chaining a per-iteration warm-up with a per-epoch
  `MultiStepLR` has subtle ordering rules (each multiplies the current LR); one pure function is easier
  to test, explain, and resume (no scheduler state to save).
- **Impact:** identical schedule. Unit tests pin the LR at the warm-up start, at warm-up end, and after
  each milestone.
- **ADR:** ADR-012 (Faster R-CNN training loop)

### 2026-10-29 — P3.4: E1 config committed early; a CPU resume check added
- **Planned:** P3.4 is the E0a-frcnn smoke run. P3.6 commits "the E1 config and results".
- **Actual:**
  - `configs/experiments/E1.yaml` is committed now, together with `E0a_frcnn.yaml`, in one `exp` commit.
    Its results are still committed in P3.6.
  - After the GPU smoke run, P3.4 adds one **CPU** kernel (no GPU quota). It resumes the finished E0a run
    with `kaggle_run.py --resume-from <E0a run> --cpu`. No epochs are left, so it only loads `last.pt`
    and `best.pt` from the mounted output and re-evaluates.
- **Reason:** Kaggle kernels run only a pushed commit (hard rule 6), so a config must be committed before
  its run. The cross-session resume procedure in ADR-012 would otherwise be untested until a real failure
  happened during E1.
- **Impact:** a few CPU minutes. The E1 config can still change before P3.5, in a new commit.
- **ADR:** ADR-012

### 2026-10-29 — P3.4: an extra GPU timing run before the E1 estimate
- **Planned:** P3.4 measures s/iter from the 64-image, 1-epoch smoke run (8 iterations).
- **Actual:** the smoke run `E0a_frcnn_20261029-0548_0256862` completed. Its step times alternate
  between fast and very slow with near-zero `data_s` (see its `train_log.csv`). Eight steps cannot tell a
  one-off per-shape cost from a persistent one, and the two cases differ by hours for E1. One extra GPU
  run, `configs/experiments/E0a_frcnn_timing.yaml` (256 images × 2 epochs = 64 steps), measures the
  steady state. The §5 E1 estimate is updated from that run's `median_iter_s`.
- **Reason:** the E1 estimate must not rest on 8 noisy steps (CLAUDE.md GPU budget rule).
- **Impact:** about 0.1 GPU h from the 5 h buffer. It has its own kernel, so the E0a kernel output stays
  in place for the CPU resume check.
- **ADR:** none
- **Update (same day, after the run):** the median is not a usable estimate, because about 105 of
  E1's steps are slow and the rest are fast. A shape replay confirmed this (64/64 steps predicted). The
  §5 estimate therefore comes from `scripts/estimate_frcnn_time.py` → `results/estimates/E1.json`,
  not from `median_iter_s` alone.

### 2026-10-29 — P3.6: the experiment table of `build_report_tables.py` written before P5.1
- **Planned:** `scripts/build_report_tables.py` is created in P5.1. P3.6 already asks for "generated
  tables" in `reports/EXPERIMENTS.md`.
- **Actual:** P3.6 creates the script with one table, the experiment comparison from
  `results/experiments.csv`, written between `<!-- BEGIN/END:experiments -->` markers, and wires up
  `make report`. P5.1 adds the per-class, size-bucket, and error tables, the bootstrap CIs, and the figures
  to the same script.
- **Reason:** P3.6 cannot meet its "generated tables, no typed numbers" criterion without the generator.
- **Impact:** P5.1 shrinks by one table. No change to any result.
- **ADR:** none

### 2026-10-29 — before P4.1: results are collected from a canonical-run manifest
- **Planned:** PLAN.md §2: `scripts/collect_results.py` copies each run's small files into
  `results/runs/<run_id>/` and appends one row per run to `results/experiments.csv`. With no arguments
  it collected every finished run in `runs/`.
- **Actual:** `results/canonical_runs.yaml` (committed) maps each experiment ID to its one canonical
  run_id. The collector reads only this manifest (the positional run_id arguments are gone), and
  `experiments.csv` holds exactly one row per manifest entry. It checks that each run's `exp_id` matches
  its key. When `runs/` lacks a run, as in a fresh clone, it uses the committed `results/runs/` copy.
  ADR-012 step 6 now says to list the resumed run in the manifest.
- **Reason:** re-verifying the Phase 3 gate showed that a bare `make results` also collected three
  superseded runs still in `runs/` (E0a 0544, the 0552 resume check, E0b 0318). A superseded flag would
  require editing pulled run folders. The owner chose a committed manifest, which states the choice once
  and in git.
- **Impact:** no change to any result. `make results && make report` reproduce the committed
  `experiments.csv`, `results/runs/` and `reports/EXPERIMENTS.md` byte for byte. From Phase 4 on, every
  accepted run gets a manifest line in its `exp` commit.
- **ADR:** none (ADR-012 step 6 updated)

### 2026-10-29 — before P4.1: HF model repo created early (private) for the E1 weight backup
- **Planned:** P7.5 [MANUAL]: the owner creates the public model repo `<user>/vocdet-models`, and weights
  are uploaded there in Phase 7.
- **Actual:** at the owner's request, the agent created `nikaata007/vocdet-models` as a **private** repo
  with the existing `HF_TOKEN`, and uploaded `E1_20261029-0602_da4e489/weights/best.pt`. The sha256 of
  the upload matches the local copy (`docs/ENVIRONMENT.md` → Weight backups).
- **Reason:** the E1 weights existed only in the `vocdet-e1` kernel output, which a rerun would replace,
  and P5.2 needs them.
- **Impact:** P7.5 shrinks to switching the repo to public and adding the model card. From now on, every
  run used later is backed up before its kernel is relaunched.
- **ADR:** none

### 2026-10-29 — P4.1: dataset root inside the run folder and removed after training
- **Planned:** build a writable dataset root in `/kaggle/working/` (symlinked images, copied labels, fresh
  `voc_yolo.yaml`), and have the runner record torch/torchvision before and after the install.
- **Actual:**
  - The root is `<run_dir>/dataset/`, built only from the frozen train/val ID lists (the test split never
    reaches Ultralytics, and `limit_*_images` cuts the lists for smoke runs). It is deleted once training
    ends.
  - Ultralytics writes into `<run_dir>/ultralytics/`. Its `results.csv` is copied to `train_log.csv`, and
    `weights/` is moved up to `<run_dir>/weights/`, the same layout as the Faster R-CNN runs.
  - The torch guard needed no new code. `kaggle/templates/runner.py.j2` (P2.6) already pins
    torch/torchvision with a pip constraints file, records them before and after, and exits if they differ.
- **Reason:** without the deletion, every run would save ~11k symlinks and labels as kernel output. That
  slows the output listing, which already hits HTTP 429 on the prep kernel (`kaggle_pull.py`). The root
  is rebuilt in seconds.
- **Impact:** none on results. A 1-epoch, 8-image CPU run with real Ultralytics found every label
  through the symlinks ("8 images, 0 backgrounds, 0 corrupt").
- **ADR:** none

### 2026-10-29 — P4.3: two full-data YOLO timing runs for the §5 estimates
- **Planned:** P4.3 is the E0a-yolo smoke run (64 images, 1 epoch), and the §5 estimates are updated from it.
- **Actual:** the smoke run `E0a_yolo_20261029-1534_6a64129` passed, but it has 4 iterations, too few to
  extrapolate. Ultralytics also warned about slow image reads from the `/kaggle/input` mount, so the
  epoch time on the full data may be I/O-bound and cannot be scaled from a small subset.
  - Two GPU runs, `E0a_yolo_timing_n` and `E0a_yolo_timing_s`, train 3 epochs on the full train split
    with full val.
  - `close_mosaic: 1` (a new optional `YoloTrainSettings` field, None by default) makes epoch 2 a warm
    mosaic epoch and epoch 3 a no-mosaic epoch. Otherwise a 3-epoch run never uses mosaic, because
    Ultralytics closes it from epoch `epochs − close_mosaic`.
- **Reason:** the estimates for E2 (1.5 h) and E3 (3.0 h) must rest on measured epochs (CLAUDE.md GPU
  budget rule). This mirrors the P3.4 timing run.
- **Impact:** about 0.4 GPU h from the 5 h buffer. No change to E2–E5 configs.
- **ADR:** none

### 2026-10-29 — P4.3: dataset root built with a thread pool
- **Planned:** P4.1's dataset root (symlinked images, copied labels). It was built one file at a time.
- **Actual:** the kernel log of `E0a_yolo_timing_n_20261029-1539_860a6b4` shows ~655 s spent building the
  root for 5717 images (~0.1 s per file operation on the `/kaggle/input` mount), before training started.
  Ultralytics' own label scan then took another ~315 s. `build_dataset_root` now resolves each source
  folder once and runs the per-image symlink and label copy in a 32-thread pool. Each step waits on the
  mount, not the CPU. The build time is logged.
- **Reason:** about 0.18 GPU h per YOLO kernel, spent while the GPU sat idle. Five more YOLO kernels are
  planned (E3 timing, E2–E5).
- **Impact:** same files, same results. The E2 estimate keeps the slower timing-n overhead, so it stays
  an upper bound. The Ultralytics label scan is unchanged.
- **ADR:** none

### 2026-10-31 — P5.1: paired bootstrap of differences replaces per-run CI comparison
- **Planned:** P5.1: a bootstrap 95% CI on val mAP50 for every run, reported in the comparison table.
- **Actual:** at the owner's request, `scripts/bootstrap_ci.py` re-scores every run on the same resamples
  and also on mAP50-95. `results/paired_deltas.csv` holds the 95% CI of the difference for each pair
  (E2−E0b, E3−E0b, E2−E1, E3−E2, and E4/E5 once they exist). Per-run CIs stay in
  `results/runs/<run_id>/bootstrap_ci.json`. All reports compare runs through the delta CIs. The planned
  tests still hold, with added tests for pairing.
- **Reason:** two models on the same images share most of their resampling noise, so "inside the other
  model's CI" does not test a difference.
- **Impact:** earlier statements that E2 sits inside the E0b or E1 CI are superseded. The new table
  covers them.
- **ADR:** ADR-014

### 2026-10-31 — P4.4: head-initialisation checks added before E4/E5
- **Planned:** E4 and E5 follow E2 and E3 directly.
- **Actual:** at the owner's request, `scripts/finetune_vs_zeroshot.py` checks the head initialisation and
  class order and computes per-class AP50 deltas against E0b (`results/diagnostics/finetune_vs_zeroshot.json`).
- **Reason:** fine-tuned E2 and E3 did not beat the zero-shot model.
- **Impact:** no GPU. It found that Ultralytics already copies 14 of the 20 COCO head rows (ADR-015).
- **ADR:** ADR-015

### 2026-11-01 — P4.5: E6 gentle fine-tune added (E6s, E6n)
- **Planned:** §5 ends at E5.
- **Actual:** at the owner's request, two extra runs: yolo26s and yolo26n with all 20 COCO head rows, AdamW
  lr0 0.0002, 8 epochs, no mosaic for the last 3. New optional config fields: `optimizer`, `lr0`, `momentum`,
  `warmup_epochs`, `full_coco_head`. They replace the earlier E6 "head transplant" proposal, because
  Ultralytics already copies 14 of the 20 rows.
- **Reason:** the 3-epoch timing run beat E3 and E0b. See the hypothesis in ADR-015.
- **Impact:** estimate 0.73 GPU h (`results/estimates/E6s.json`, `E6n.json`), within the owner's 1.5 h
  pre-approval. Model selection in P4.6 now covers E6. Designed after seeing val, so its val score is
  optimistic; the test split stays untouched.
- **ADR:** ADR-015

### 2026-11-02 — P4.5: E6 estimates corrected before launch
- **Planned:** the 2026-11-01 entry estimated E6s at 0.224 h and E6n at 0.504 h, so the bigger model looked
  cheaper.
- **Actual:** that was an error. E6n inherited timing-n's 1092 s outside training, which still contained
  the ~655 s serial dataset-root build fixed in P4.3. E6s inherited timing-s's warm mount. Ultralytics'
  label scan took ~25 s in the two warm sessions and ~270 s in E2, E4 and E5, before any model work, so
  this one-time cost is not tied to the model. `estimate_yolo_time.py --startup-run` now takes one-time
  costs from a recent cold run (E4) and epoch costs from the model's timing run.
- **Reason:** the owner questioned the inverted estimates.
- **Impact:** E6s 0.363 h and E6n 0.305 h, 0.668 h in total, still within the 1.5 h pre-approval. Why some
  sessions find the mount warm is unknown.
- **ADR:** none

### 2026-11-06 — Phases 5–8: reordered to Phase 5 core → 7 → 8 → 6, with owner adjustments
- **Planned:** Phases 5, 6, 7, 8 in order. P5.2 tests E1, E2, E3 and the selected model. P5.1 uses ~200
  bootstrap iterations.
- **Actual** (owner approval at the Phase 4 gate):
  - **Order:** P5.2 → Phase 7 with a PyTorch-only `Detector` (the P6.2 interface pulled forward;
    `--backend openvino-int8` waits for Phase 6) → Phase 8, with the rest of P5.1 and P5.3 feeding it →
    Phase 6 last, which then swaps the Space to the fastest backend.
  - **P5.2 models:** E0b, E1, E2, E3, E6s and E6n on test. E0b is required by ADR-003's revisit condition,
    and E6n is the fallback. Paired test delta CIs for E6s−E0b, E6s−E3, E6s−E6n and E6s−E1.
  - **Resamples:** final reported comparisons, on val and test, use at least 1000 bootstrap resamples.
  - **Seed spread:** an extra GPU run, `E6s_seed43` (~0.4 h), evaluated on val only. Its seed-to-seed spread
    is reported in the Phase 5 report. It does not replace E6s.
  - **Reporting:** the README and the technical report describe E6 as post-hoc, designed after viewing
    val, and let the test results carry the claim.
- **Reason:** the project may be reviewed soon, so the live demo and README come first. 200 resamples give
  unstable 95% CI endpoints.
- **Impact:** the optimization results and the deployed backend change once more at the end. GPU +0.4 h.
- **ADR:** ADR-003 and ADR-014 (resample count)

### 2026-12-08 — Phase 7 start: test split removed from the `eval` and `errors` CLIs
- **Planned:** P2.x made `vocdet eval` and `vocdet errors` accept `--split train|val|test`.
- **Actual:** `--split` now accepts only train and val (`cli.py::CLI_SPLITS`), and a test checks that
  `test` is rejected. The test split is reachable only through `scripts/final_test_eval.py`, with its
  once-only guard.
- **Reason:** the Phase 5 gate found that the CLIs could score test without that guard. Hard rule 4 is
  now enforced in code (owner approval at the Phase 5 gate).
- **Impact:** none on results. No committed result used these CLIs on test.
- **ADR:** none
