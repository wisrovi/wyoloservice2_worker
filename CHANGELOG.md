# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [2.2.53] - 2026-12-18
### Added
- **Tailored Python Inference Examples (`extras/inference_examples/`):** Added `generate_inference_examples` (`inference_examples_generator.py`) inside `finalize_extras_and_report` to export ready-to-run `infer_wyolo.py`, `infer_wpipe_microservice.py`, and `infer_ultralytics.py` scripts customized to the trained `best.pt`, `imgsz`, `task`, and dataset classes.

## [2.2.52] - 2026-12-18
### Added
- **Strict EDA Gate & Slack Alerts (`data_quality_step.py`):** Added optional `STRICT_EDA_GATE` pre-train abort (`dataset_status: 0`) when corporate EDA returns `CRITICAL`, plus `SlackNotifier` alert dispatch when `SLACK_WEBHOOK_URL` is configured.

## [2.2.51] - 2026-12-18
### Added
- **Corporate Pre-Train EDA Integration (`data_quality_step.py`, `requirements.txt`):** Integrated `wyoloservice-data-prep>=0.4.0` inside `audit_data_quality` (controlled by `ENABLE_CORPORATE_EDA`, default `true`) to generate `eda.docx`, `eda.pdf`, `eda.html`, and `eda.json` inside `/wyolo/worker/train_service_results/extras/report/` for automatic MLflow upload.

## [2.2.50] - 2026-12-15
### Added
- **Pre-Train Data Quality Audit (`audit_data_quality`):** Non-destructive pre-train check generating `extras/data_quality/quality_report.json` and `quality_summary.png` for corrupt, sub-64px, and duplicate images.
- **NeuralForge AI Branded Extras Charts (`extras_charts.py`):** Automated PNG bar-chart generation across all `extras/` subdirectories (`adversarial`, `bootstrap`, `complexity`, `cross_domain`, `failures`, `feature_space`, `quantitative_xai`, `robustness`, `uncertainty`, `data_quality`) using the official NeuralForge AI palette.
- **Offline Local VLM & Automated Technical Reports (`extras/report/`):** Generates `<study_name>_report.docx`, rendered PDF via headless LibreOffice, interactive `report.html`, and suggested `config_train.yaml` with VLM (`ollama-svc` `moondream`) interpretations, explained XAI heatmaps, formatted metric tables (no raw JSON), and complete extras visual appendices, syncing `config/train_config.yaml` and `extras/` to the study MLflow run.
- **Zero-Internet Weight Pre-Cache (`Dockerfile`):** Pre-cached YOLO base weights (`yolo26n*.pt`, `yolov8n*.pt`) and installed `libreoffice-writer` for air-gapped execution.

### Fixed
- **Clean Runtime Warning Guards (`wyolo_patches.py`):** Prevented `ModelFocusDescriber` `IsADirectoryError` and noisy `OutlierFailureAnalyzer` exceptions on classification datasets.
- **WPipe QA Modularization (`env_resolver.py`, `config_manager.py`):** Split `config_manager.py` under 200 lines; full `wpipe-mcp` `validate_wpipe_project` compliance (0 errors).

## [2.2.49] - 2026-12-02
### Fixed
- **Executor Watchdog Timer (`main.py`):** Changed `TaskTimer("wtrain_TaskTimer", timeout_seconds=900)` to `int(os.getenv("EXECUTOR_TIMEOUT_SECONDS", "56160"))` so multi-hour YOLO training runs complete without premature 15-minute timeout termination.
- **MLflow & MinIO S3 Environment Precedence (`config_manager.py`):** Honored explicit `MLFLOW_TRACKING_URI`, `MLFLOW_S3_ENDPOINT_URL`, `MINIO_PORT`, `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY` environment variables before falling back to `CIFS_USER`/`CIFS_PASS` or `config.yaml` defaults.
- **Call-Time Redis Endpoint & Second-Precision Keys (`publish_results.py`, `error_capture.py`):** Resolved `REDIS_HOST` (`REDIS_HOST` or `CONTROL_HOST`) and `REDIS_PORT` dynamically at call time and included `%H-%M-%S` plus `task_id[:8]` suffixes in `wyolo:results:*` and `wyolo:errors:*` keys so fast trials completing within the same minute never overwrite each other.
- **Dynamic Trial Number (`train.py`):** Parsed `TRIAL_ID` env var (when integer-convertible) or `config.get("trial_number", 1)` for `create_trainer` instead of hardcoding `1`.
- **Application Coverage Target (`coverage.sh`):** Updated `--cov` target from `--cov=tests` to `--cov=executor_v2.0/wtrain/app`.
- Bumped worker/executor version to `2.2.49`.

## [2.2.48] - 2026-12-01
### Fixed
- **Task Identifier Preservation (`config_manager.py`):** Fixed `get_complete_config` so `user_dict.get("task_id")`, `TASK_ID` env var, or `base_config.get("task_id")` is preserved instead of overwriting every run's `task_id` with hardcoded `"test_training_001"`.
- **Redis Broker Port Default (`config.yaml`):** Corrected fallback `REDIS_PORT` from `23438` (Redis Commander UI) to `23437` (Redis server port).
- **Hardened CIFS Mount & Credential Masking (`mount-cifs.sh`):** Masked plaintext `CIFS_PASS` in container startup banners (`********`), added SMB protocol negotiation fallback (`vers=3.0` → `vers=2.1` → default) with resilient options (`noserverino,soft,timeo=150,retrans=3`), fixed DVC remote header (`[remote "minio"]` on `http://${CONTROL_HOST}:${MINIO_PORT}` port `23439`), and verified real `/proc/mounts` status before touch-probing `/wyolo/control_server/datasets`.
- **Pipeline Error Diagnostics Publishing (`error_capture.py`):** Upgraded `error_capture` (`v1.1`) to publish uncaught step exceptions directly to `wyolo:errors:{yy-mm-dd}:{study_id}:{HH-MM}` in Redis via `wredis.hash.RedisHashManager` so Cluster Control Diagnostics surfaces real worker failures immediately.
- Bumped worker/executor version to `2.2.48`.

## [2.2.46] - 2026-11-16
### Fixed
- **Residual Artifact Prevention in extras:** Removed the directory preservation exception `if item == "extras"` in `main.py`, guaranteeing complete purging of `/wyolo/worker/train_service_results` and `extras/` prior to every new training session. Prevents heatmaps and predictions from prior runs from persisting into subsequent experiments.
- Bumped worker/executor version to `2.2.46`.

## [2.2.45] - 2026-11-16
### Changed
- **Flexible Floating Dependency for wyolo:** Updated `wyolo` dependency from fixed pinning (`==2.2.16`) to floating requirement (`wyolo>=2.2.18`) in `Dockerfile` and `requirements.txt`.
- **Always Latest Library Usage:** Ensures the worker executor automatically installs and utilizes the newest release of `wyolo` upon build without pinning barriers.
- Bumped worker/executor version to `2.2.45`.

## [2.2.44] - 2026-11-13
### Changed
- **Official wyolo Library Migration:** Decoupled worker executor completely from vendored code by removing internal `lib/` and `_trainer/` directories.
- **Dependency Standardization:** Worker executor now officially depends on and installs `wyolo==2.2.16` from PyPI.
- **Architecture Governance:** Added persistent agent governance rule (`.agents/rules/use_wyolo_library.md`) strictly enforcing usage of the official corporate `wyolo` library without local code duplication.
- Bumped worker/executor version to `2.2.44`.

## [2.2.43] - 2026-11-09
### Added
- **XAI Metadata Manifest Generation (`xai_manifest.json`):** In `ModelFocusDescriber`, automatically inspects all generated Eigen-CAM heatmaps in `extras/model_focus/`, correlates them with clean test images in `extras/post_train_results/`, extracts class mappings from the dataset configuration, and generates a structured `xai_manifest.json`. This provides frontends and analytical consumers with a standardized, dataset-agnostic contract for visual explainability.

### Changed
- Bumped worker/executor version to `2.2.43`.

## [2.2.40] - 2026-11-06
### Added
- **WPipe Architecture & Quality Compliance:** Fully migrated `executor_v2.0/wtrain` to standard WPipe microservice architecture:
  - Created declarative `app/pipelines.py` with multi-DAG compliant `worker_wtrain_pipeline`.
  - Established typed Data Transfer Objects under `app/dto/` (`training_context.py`) for all pipeline steps.
  - Decomposed legacy monolith `dataset_analyzer.py` (798 lines) into dedicated Single Responsibility Principle modules under `app/utils/` (`data_quality_analyzer.py`, `classification_analyzer.py`, `detection_analyzer.py`, `segmentation_analyzer.py`, `eda_plotter.py`, `eda_report_generator.py`, `config_manager.py`).
  - Achieved 100% strict English documentation and complete Google-style docstrings across all modules and functions.
  - Eliminated forbidden dynamic reflection (`getattr`/`hasattr`) and enforced typed Pydantic models.
  - Isolated vendored legacy wpipe library outside runtime application directory.
- **Dockerized Verification Suite:** Integrated `PYTHONDONTWRITEBYTECODE=1` in test harnesses and verified 100% test pass rate with 97% code coverage in Docker.

## [2.2.39] - 2026-11-03
### Fixed
- **FiftyOne Dataset Path & YAML Resolution:** In `OutlierFailureAnalyzer`, dynamically resolved dataset directory and dataset YAML path (`yaml_path`), detecting whether `images_test_path` is a direct YAML file (`data.yaml` / `dataset.yaml`) or a directory containing them. Resolves `FileNotFoundError: dataset.yaml` when loading YOLOv5/YOLOv8 datasets into FiftyOne.

## [2.2.38] - 2026-11-03
### Added
- **Smart Fitness Fallback Resolution:** In `train.py`, replaced the hard `ValueError` on missing `sweeper.fitness` with an automatic task/style/model inferrer, ensuring standalone minimal YAML runs seamlessly map to the appropriate metric (`detect` → `mAP50-95(B)`, `segment` → `mAP50-95(M)`, `classify` → `accuracy_top1`).
- **Defensive Batch Resolution:** In `trainer_wrapper.py`, preserved explicit positive integer user batch settings while defaulting omitted, `<=0`, or `-1` batch values to AutoBatch fraction based on `MAX_GPU / 100`.

### Changed
- Bumped worker/executor version to `2.2.38`.

## [2.2.37] - 2026-10-29
### Fixed
- **PyLaTeX Table Rule Construction in LatexExporter:** Fixed PyLaTeX `TableError` ("Number of cells added to table (8) did not match table width (5)") caused by using `tabular.add_row(NoEscape(r"\toprule"))`, which iterated string characters into individual table cells. Replaced with `tabular.append(...)` and wrapped table generation in defensive error handling.
- **Robust SafeStep Wrapper in PostTrain Pipeline:** Replaced duck-typed monkey-patching of instance `__call__` (which Python ignores during type-level dunder resolution) with a proper callable `SafeStep` proxy wrapper class. Prevents any unhandled exception in secondary post-training evaluation steps from aborting the pipeline before heatmaps, LaTeX exports, and LLM analysis are completed.
- **Image Data Context Propagation in PostTrain:** Updated `PostTrain` state return dictionary to pass `image_data`, `model_path`, `images_test_path`, `project_path`, and `output_dir` so downstream steps (`ImageECamYOLO`, `ModelFocusDescriber`, etc.) reliably receive the required dataset paths and weights.

### Changed
- Bumped worker/executor version to `2.2.37`.

## [2.2.36] - 2026-10-29
### Added
- **PyTorch Per-Process VRAM Fraction Ceiling:** Invokes `torch.cuda.set_per_process_memory_fraction(MAX_GPU / 100.0)` across available CUDA devices during trainer initialization, enforcing a strict driver-level ceiling. This stops PyTorch and Ultralytics AutoBatch from probing or allocating 100% of GPU VRAM, preventing PCIe bus starvation and desktop display freezes on single-GPU developer machines.
- **Defensive DataLoader Workers Cap:** Enforces `workers = min(2, train_params['workers'])` to prevent Ultralytics from launching up to 16 concurrent DataLoader worker processes, eliminating host CPU lockup and swap thrashing.

### Changed
- Bumped worker/executor version to `2.2.36`.

## [2.2.35] - 2026-10-26
### Fixed
- **Post-train resilience & safe steps:** Wrapped `ImageECamYOLO` and `LlmAnalyzer` steps in `safe_step(...)` within `post_train_pipeline.py` to prevent visualization or LLM exceptions from crashing the training pipeline.
- **Fail-safe MLflow artifact logging:** Wrapped `pipeline_post_train.run(...)` execution inside a `try...except` block in `trainer_wrapper.py` (`on_train_end` callback), guaranteeing that trained weights (`best.pt`, `last.pt`), metrics (`results.csv`), and plots are always logged to MLflow/MinIO even if a post-training analysis step fails.
- **Dependency upgrade:** Updated `wyolo` dependency to `wpipe-plugins>=0.1.3` incorporating the `targets=None` fix for `grad-cam 1.5.7+` and PyTorch hook cleanup.

### Changed
- Bumped worker/executor version to `2.2.35`.
- Bumped `wyolo` library version to `2.2.16`.

## [2.2.33] - 2026-10-20
### Fixed
- **Provisional results prevention:** `mlflow_setup.py` no longer writes a preliminary `results.json` with `accuracy: 0.0` during directory organization, avoiding false metric consumption.
- **Results completion contract:** `public_results.py` emits `results.json` with explicit `status: completed` and epoch timestamp for strict verification by the invoker.

### Changed
- Bumped executor version to `2.2.33`.

## [2.2.32] - 2026-08-25
### Fixed
- **Fitness key auto-detection:** `train()` function now auto-detects the correct metric key based on task type (`classify` → `metrics/accuracy`, `detect` → `metrics/mAP50(B)`, `segment` → `metrics/mAP50(B)`). Prevents returning 0.0 when user-specified fitness key doesn't exist in results_dict.

### Changed
- Bumped executor version to `2.2.32`.

## [2.2.31] - 2026-08-25
### Fixed
- **Batch default:** `on_train_start` callback no longer crashes with `KeyError` when `batch` is not in user config (`.pop("batch")` → `.pop("batch", None)`).
- **Batch auto-derivation:** `create_trainer` now defaults `batch` to `MAX_GPU / 100` (e.g. `MAX_GPU=50` → `batch=0.5` = auto-batch at 50% VRAM) when not explicitly set by user.

### Changed
- Bumped executor version to `2.2.31`.

## [2.2.30] - 2026-08-25
### Fixed
- **LLM analyzer model:** replaced dead `opencode/deepseek-v4-flash-free` with `opencode/nemotron-3.5-lightning-free` in both `training_report_analyzer.py` and `llm_analyzer.py`. Model is now configurable via `LLM_MODEL` env var.
- **Research states fallback:** `_explain_research_states` now writes a minimal `GLOBAL_RESEARCH_EXPLANATION.md` when OpenCode is unavailable, instead of silently failing.

### Changed
- Bumped executor version to `2.2.30`.

## [2.2.29] - 2026-08-24
### Fixed
- Invalid YOLO argument sanitization in `trainer_wrapper`: user-supplied hyperparameters not supported by Ultralytics (e.g. `seg`) are now dropped with a warning before `model.train()`, instead of aborting the trial with `SyntaxError: '<key>' is not a valid YOLO argument`.

### Changed
- Bumped executor version to `2.2.29`.

## [Unreleased]
### Added
- Standardized testing infrastructure (tests folder, run_tests.sh, coverage.sh via Docker).
- GitHub issue and PR templates.
- This CHANGELOG file to replace in-README changelogs.
## [v2.2.27] - 2026-08-11

### Fixed
- Resolved `ImportError` in `CleanFolderExtra` by correctly importing `PostTrainContext` instead of the non-existent `CleanFolderObj`.

## [v2.2.26] - 2026-08-10

### Fixed
- Fixed PostTrain `_find_images` throwing `KeyError` when missing `test` or `val` splits in detection datasets, causing Grad-CAM inference to be completely skipped.
- Made `_resolve_image_dirs` correctly handle relative paths and `path:` root from detection dataset configurations, ensuring the post-training pipeline can correctly resolve and load the image sets.

## [2.2.25] - 2026-08-10
### Docs
- Expanded XAI and Grad-CAM documentation in the README for stronger I+D context.
## [2.2.24] - 2026-08-10
### Fixed
- Wipe out `model_focus` directory in `PostTrain` to prevent mixing old artifacts with new data.
## [2.2.23] - 2026-08-10
### Fixed
- Fixed `_find_images` in `post_train.py` failing to find image files in classification datasets by supporting `test/*/*` patterns.
## [2.2.22] - 2026-08-10
### Changed
- Modify `post_train_results` output directory in `post_train.py` to be saved inside `extras/post_train_results`.
## [2.2.21] - 2026-08-10
### Changed
- Modify `model_focus` output directory in `trainer_wrapper.py` to be saved inside `extras/model_focus`.
## [2.2.20] - 2026-08-10
### Changed
- Integration of `ImageECamYOLO` step in `pipeline_post_train` with required context mapping logic in `PostTrainContext`.
## [2.2.19] - 2026-08-10
### Changed
- Update `trainer_wrapper.py` and `post_train.py` to use `model_path` instead of `model` directly for post training.
