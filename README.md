<p align="center">
  <a href="https://linkedin.com/in/wisrovi-rodriguez"><img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" /></a>
  <a href="https://wisrovi.dev"><img src="https://img.shields.io/badge/Author-wisrovi.dev-111827?style=for-the-badge&logo=google-chrome&logoColor=white" alt="Portal" /></a>
  <a href="https://orcid.org/0009-0005-0710-1861"><img src="https://img.shields.io/badge/ORCID-0009--0005--0710--1861-A6CE39?style=for-the-badge&logo=orcid&logoColor=white" alt="ORCID" /></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge" alt="License" /></a>
</p>

# Worker Executor v2.0 - YOLO Distributed Training Container

This component is the high-performance **ephemeral execution container** where the actual training of YOLO models (classification, detection, and segmentation) is performed. It is launched dynamically by the Invoker, processes configurations through the `wpipe` pipeline engine, and reports results to MLflow, MinIO, and Redis.

---

## 1. 🚶 Process Flowchart (Pipeline Stack)

The Executor runs a sequential pipeline based on the corporate `wpipe` library, ensuring that each intermediate life-cycle step is validated and recorded.

```mermaid
flowchart TD
    subgraph Worker_Container [Worker Container]
        M[main.py Entry] -->|1. Clean Directory| C[Clean /wyolo/worker/train_service_results]
        C -->|2. Load YAML| L[load_yaml]
        L -->|3. Publish to Redis| PR[publish_request_redis]
        PR -->|4. Validate MinIO| MIN[check_minio_buckets]
        MIN -->|5. Allocate GPU| GPU[check_gpu_available]
        GPU -->|6. Validate Data| DS[check_dataset]
        
        DS --> Dec{Is Everything Ready?}
        Dec -->|Yes| T[train_model]
        Dec -->|No| NT[not_train]
        
        T -->|7. Clean Extras| PT0[CleanFolderExtra]
        PT0 -->|8. Predictions| PT1[PostTrain]
        PT1 -->|9. Visual AI| PT2[ImageECamYOLO]
        PT2 -->|10. Focus Describer| PT20[ModelFocusDescriber]
        PT20 -->|11. XAI Val| PT2A[QuantitativeXAIValidator]
        PT2A -->|12. Eval| PT4[BootstrapEvaluator]
        PT4 -->|13. Profile| PT5[ModelComplexityProfiler]
        PT5 -->|14. Failures| PT6[OutlierFailureAnalyzer]
        PT6 -->|15. Noise| PT7[RobustnessNoiseEvaluator]
        PT7 -->|16. Attack| PT8[AdversarialAttackTester]
        PT8 -->|17. Domain| PT9[CrossDomainGeneralizer]
        PT9 -->|18. Latent| PT10[FeatureRepresentationAnalyzer]
        PT10 -->|19. Uncertain| PT11[UncertaintyQuantifier]
        PT11 -->|20. LaTeX| PT12[LatexExporter]
        PT12 -->|21. Global Analysis| PT3[LlmAnalyzer]
        
        PT3 -->|22. Register in S3| PML[publish_results_mlflow]
        PML --> End((Exit))
        NT --> End
        End -->|23. Close in Redis| RED[publish_results_redis]
    end

    subgraph Host_and_Services [External Infrastructure]
        SM[Samba CIFS] -.->|Mounted on| DS
        RED -->|Metrics| R[(Redis)]
        PML -->|Artifacts and results.json| MINIO[(MinIO S3 / MLflow)]
    end
```

---

## 2. 🛡️ Key Features
*   **YOLO26 Native Support:** Fully validated for classic architectures and the new `yolo26` architectures (e.g., `yolo26n.pt`, `yolo26n-cls.pt`, `yolo26n-seg.pt`).
*   **Absolute Experiment Isolation:** The pipeline entrypoint cleans the host-mounted directories to prevent carryover artifacts from prior runs. Additionally, the post-training pipeline strictly isolates its context with `CleanFolderExtra`, scrubbing old prediction and LLM outputs to guarantee unpolluted artifacts.
*   **Eigen-CAM / Grad-CAM Visualizations (Post-Train):** Automatically evaluates the trained model against test datasets to generate class activation maps (heatmaps). This provides **Explainable AI (XAI)** insights by highlighting the spatial regions of the image that maximally activated the convolutional layers, directly exposing the network's internal focus for its predictions. Based on the widely adopted Grad-CAM (Gradient-weighted Class Activation Mapping) technique (inspired by [xaviercanche/Grad-CAM](https://github.com/xaviercanche/Grad-CAM)), this allows researchers and developers to intuitively debug model bias, verify feature learning, and elevate the project from a simple training pipeline to a transparent, R&D-focused AI platform.
*   **Fuzzy Metrics Extraction:** Robust translation between generic metrics names and task-specific names (e.g. mapping `metrics/mAP50` to `metrics/mAP50(B)` for detection or `metrics/mAP50(M)` for segmentation).
*   **Preventative Samba Check:** Runs write touch tests at startup on `/wyolo/control_server/...` to detect mount issues immediately.

---

## 3. 🛠️ Key Technologies and Libraries

This component heavily relies on the following key technologies to orchestrate the pipeline and provide Explainable AI (XAI):

*   **WPipe:** Corporate library used to define and execute the sequential training and validation pipeline dynamically.
*   **WYolo:** Official corporate library (`wyolo>=2.2.16`) providing core training wrappers, dataset configurations, and post-training R&D analytical pipeline states.
*   **PyTorch & CUDA Runtime:** Core deep learning framework with driver-level memory fraction management (`set_per_process_memory_fraction`) ensuring non-disruptive execution alongside developer desktops.
*   **Ultralytics YOLO:** Core engine for object detection, classification, and segmentation.
*   **Grad-CAM / Eigen-CAM:** Used in the `ImageECamYOLO` step for Explainable AI (XAI) heatmaps. The implementation is heavily inspired by and based on [xaviercanche/Grad-CAM](https://github.com/xaviercanche/Grad-CAM), allowing visual debugging of the convolutional layers' focus.
*   **OpenCode (Local LLM):** Used for automated, private post-training analysis and report generation based on empirical CSV metrics and XAI outputs.
*   **MLflow & MinIO:** For artifacts and metrics tracking.
*   **Pytest & Docker:** Used for isolated unit testing and code coverage verification.

---

## 🧪 Running Unit Tests & Coverage (Docker)

All unit tests are executed inside an isolated Docker container using `pytest`:

```bash
# Run unit tests inside Docker
bash run_tests.sh

# Calculate code coverage inside Docker
bash coverage.sh
```

---

## 4. 🏗️ MinIO S3 Artifacts Tree Layout

Upon successful completion, artifacts are streamed to S3 under the following hierarchy:

*   `results.json` (At the root of the run: e.g. `{"accuracy": 0.6635}`).
*   `model_weights/` (`best.pt` and `last.pt`).
*   `evaluation_metrics/` (Confusion matrices, F1/PR curves, CSV logs).
*   `training_examples/` (Batch predictions and control training samples).
*   `validation_examples/` (Batch validation visual outputs).
*   `training_artifacts/` (Copies of the config YAML files).

> **💡 Important MLflow upload behavior:**
> Any files or custom folders placed in the root directory `/wyolo/worker/train_service_results` (like a `/eda/` folder) will be automatically uploaded to MLflow as part of the run artifacts! 
> This happens because the `artifacts_organice` function (in `wtrain/lib/src/wyolo/trainer/utils/mlflow_setup.py`) copies and categorizes all YOLO outputs directly into this root directory, and then the system uploads the entire root directory via `mlflow.log_artifacts(self.ARTIFACTS_PATH)` in `trainer_wrapper.py` (around line 142).

---

## 5. ⚙️ Configuration Templates

### Input Configuration (`base_config.yaml`)

```yaml
model: "yolo26n.pt"  # or yolo26n-cls.pt, yolo26n-seg.pt
type: "yolo"
train:
  batch: -1
  data: "/examples/Deteksi komponen elektronik.v1i.yolov8/data.yaml"
  epochs: 2
  # time: 30  # Optional max training time in hours (if omitted, trains by epochs; if > 0, overrides epochs and stops cleanly at time limit)
  imgsz: 640
  plots: true
sweeper:
  version: 1
  algorithm: optuna
  direction: maximize
  study_name: "component_detection"
  fitness: "metrics/mAP50"
  tune: false
  sampler: "TPESampler"
  n_trials: 1
  search_space:
    model: [ "choice", "yolov8n.pt" ]
    train:
      imgsz: [ "choice", 416 ]
      lr0: [ "loguniform", 1e-5, 1e-2 ]
extras:
  gpu:
    id: 0
    limit: 0.95
metadata:
  content: "Electronic component detection experiment."
  author: "William Rodriguez"
  documentation: "Model trained using YOLO26 weights."
```

### Output Results (`results.json`)

```json
{
  "accuracy": 0.6635
}
```

---

## 🐳 Building and Deployment

To compile the image locally and include the latest example datasets:

```bash
# Navigate to the wtrain subproject root
cd executor_v2.0/wtrain

# Compile without cache to prevent mount issues
DOCKER_BUILDKIT=0 docker build --no-cache -t wisrovi/train_service:worker_executor_v1.0.0 -f Dockerfile .

# Push image to Docker Hub
docker push wisrovi/train_service:worker_executor_v1.0.0
```

---

## 📜 Changelog & Version History

### Version 2.2.47 (Current Release) - 2026-11-16
*   **Permission-Unlocking Result Directory Purge:** Implemented recursive permission unlocking (`os.chmod(path, 0o777)`) and robust cleanup `_force_remove_item` in `main.py` entrypoint. Guarantees that write-protected or root-owned files from prior executions on mounted volumes (`/wyolo/worker/train_service_results`) are purged completely before pipeline initialization.
*   **Upgraded `wyolo` Dependency:** Upgraded to `wyolo>=2.3.3` with defensive `CleanFolderExtra` directory purge, ensuring zero leftover artifacts in `extras/model_focus/`.
*   **Version Update:** Bumped executor version to v2.2.47.

### Version 2.2.43 - 2026-11-09
*   **XAI Metadata Manifest Generation (`xai_manifest.json`):** In `ModelFocusDescriber`, automatically inspects all generated Eigen-CAM heatmaps in `extras/model_focus/`, correlates them with clean test images in `extras/post_train_results/`, extracts class mappings from the dataset configuration, and generates a structured `xai_manifest.json`. This provides frontends and analytical consumers with a standardized, dataset-agnostic contract for visual explainability.
*   **Version Update:** Bumped executor version to v2.2.43.

### Version 2.2.42 - 2026-11-09
*   **YOLO Architecture Fallback for Unreleased Weights:** In `trainer_wrapper.py`, added graceful fallback to `.yaml` model architecture definition when downloading non-existent remote `.pt` weight files (such as `yolo26*.pt`) fails.
*   **Version Update:** Bumped executor version to v2.2.42.

### Version 2.2.41 - 2026-11-09
*   **CUDA Initialization Active Retry:** In `check_gpu.py`, implemented active retry loop (3 attempts with 2s delay) during container start to allow the NVIDIA driver and CUDA runtime to fully initialize if previous pod GPU teardown was in progress.
*   **Version Update:** Bumped executor version to v2.2.41.

### Version 2.2.40 - 2026-11-06
*   **WPipe Architecture Compliance:** Upgraded `executor_v2.0/wtrain` to standard WPipe microservice architecture with declarative `pipelines.py`, typed `dto/` packages, and modularized SRP utilities in `utils/`.
*   **Zero Reflection and Type Safety:** Removed dynamic `getattr`/`hasattr` usage and enforced Google-style docstrings, strict 100% English, and 200-line file modularity limit.
*   **Docker Test Suite & Coverage:** Ensured 100% dockerized test pass rate with 97% code coverage and isolated legacy vendoring.
*   **Version Update:** Bumped executor version to v2.2.40.

### Version 2.2.38 - 2026-11-03
*   **Smart Fitness Fallback Resolution:** In `train.py`, replaced the hard `ValueError` on missing `sweeper.fitness` with automatic task/style/model inferrer, ensuring standalone minimal YAML runs seamlessly map to the appropriate metric (`detect` → `mAP50-95(B)`, `segment` → `mAP50-95(M)`, `classify` → `accuracy_top1`).
*   **Defensive Batch Resolution:** In `trainer_wrapper.py`, preserved explicit positive integer user batch settings while defaulting omitted, `<=0`, or `-1` batch values to AutoBatch fraction based on `MAX_GPU / 100`.
*   **Version Update:** Bumped executor version to v2.2.38.

### Version 2.2.37 - 2026-10-29
*   **PyLaTeX Table Rule Construction Fix:** Fixed PyLaTeX `TableError` ("Number of cells added to table (8) did not match table width (5)") in `latex_exporter.py` by appending rule commands rather than row-adding them, preventing post-training pipeline termination.
*   **Defensive Post-Train Step Execution:** Replaced instance-level monkey-patching in `safe_step` with a callable wrapper class `SafeStep` in `post_train_pipeline.py`, guaranteeing that step exceptions do not prevent subsequent XAI, LaTeX, or LLM reporting.
*   **Context Propagation:** Extended `PostTrain` state return contract to pass `image_data`, `model_path`, `images_test_path`, and paths required by `ImageECamYOLO` and downstream research modules.
*   **Version Update:** Bumped executor version to v2.2.37.

### Version 2.2.36 - 2026-10-29
*   **PyTorch Per-Process VRAM Fraction Ceiling:** Enforces `torch.cuda.set_per_process_memory_fraction(MAX_GPU / 100.0)` in `create_trainer` across all CUDA devices, preventing PyTorch and Ultralytics AutoBatch from probing or allocating 100% of GPU VRAM and eliminating PCIe bus saturation and desktop freezes.
*   **Defensive DataLoader Workers Cap:** Caps `train_params['workers']` to at most 2, preventing multi-process CPU lockup and swap thrashing on workstation machines.
*   **Version Update:** Bumped executor version to v2.2.36.

### Version 2.2.35 - 2026-10-26
*   **Defensive GPU Check in Kubernetes:** `check_gpu_available` now safely wraps `nvidia-smi` calls with fallback to PyTorch `torch.cuda.get_device_name(0)` when running in Kubernetes containerd environments where the host `nvidia-smi` CLI is not injected into the container filesystem.
*   **Version Update:** Bumped executor version to v2.2.34.

### Version 2.2.33 - 2026-10-20
*   **Provisional Results Prevention:** `mlflow_setup.py` no longer writes a preliminary `results.json` with `accuracy: 0.0` during directory organization, eliminating premature zero-accuracy pollution in downstream orchestrators.
*   **Results Completion Contract:** `public_results.py` emits `results.json` with explicit `status: completed` and epoch timestamp for strict verification by the invoker.
*   **Version Update:** Bumped executor version to v2.2.33.

### Version 2.2.32 - 2026-08-25
*   **Fitness Key Auto-Detection:** `train()` function now auto-detects the correct metric key based on task type (`classify` → `metrics/accuracy`, `detect` → `metrics/mAP50(B)`, `segment` → `metrics/mAP50(B)`). Prevents returning 0.0 when user-specified fitness key doesn't exist in results_dict.
*   **Version Update:** Bumped executor version to v2.2.32.

### Version 2.2.31 - 2026-08-25
*   **Batch Default Fix:** `on_train_start` callback no longer crashes with `KeyError` when `batch` is not in user config.
*   **Batch Auto-Derivation:** `create_trainer` defaults `batch` to `MAX_GPU / 100` (e.g. `MAX_GPU=50` → `batch=0.5` = auto-batch at 50% VRAM) when not explicitly set by user.
*   **Version Update:** Bumped executor version to v2.2.31.

### Version 2.2.30 - 2026-08-25
*   **LLM Model Fix:** Replaced dead `opencode/deepseek-v4-flash-free` with `opencode/nemotron-3.5-lightning-free` in training report analyzer and LLM analyzer. Model configurable via `LLM_MODEL` env var.
*   **Research Fallback:** Added minimal fallback report generation when LLM service is unavailable.
*   **Version Update:** Bumped executor version to v2.2.30.

### Version 2.2.29 - 2026-08-24
*   **Invalid YOLO argument sanitization:** `trainer_wrapper` now drops hyperparameters that are not valid Ultralytics arguments (validated against `ultralytics.cfg.DEFAULT_CFG_DICT`) before calling `model.train()`, logging a warning for each dropped key. This fixes trainings whose user config contains custom keys such as `seg: 12.0`, which previously aborted every trial with `SyntaxError: 'seg' is not a valid YOLO argument` and silently reported a 0.0 metric.
*   **Version Update:** Bumped executor version to v2.2.29.

### Version 2.2.27 - 2026-08-11
*   **Fix:** Resolved `ImportError` in `CleanFolderExtra` by importing `PostTrainContext` properly.

### Version 2.2.26 - 2026-08-10
*   **Corporate Branding Media Assets:** Added the actual branding images (`wtrain.jpg`, `wpipe.jpg`, and `logo.jpg`) under `wtrain/app/media/` so the DOCX reports generated by the EDA and LLM analyzers resolve their `/app/media` references at runtime. The images are now part of the Docker build context.
*   **LLM Analyzer Refactor:** Moved the `python-docx` imports to module level in `llm_analyzer.py`, eliminating per-run import overhead and keeping the DOCX generation logic consistent with the EDA analyzer.
*   **Code Formatting:** Reflowed `dataset_analyzer.py` and `llm_analyzer.py` with Black to standardize line lengths and whitespace, with no behavior changes.
*   **Version Update:** Bumped executor version to v2.2.18.

### Version 2.2.17 - 2026-08-06
*   **Corporate Branding in Reports:** Injected corporate assets (`wtrain.jpg`, `wpipe.jpg`, and `logo.jpg`) with contextual descriptions directly into the generated DOCX reports for both the Exploratory Data Analysis (EDA) and Post-training LLM Analysis. This highlights the Wisrovi Suit ecosystem and the underlying WPipe engine in professional documentation.
*   **Version Update:** Bumped executor version to v2.2.17.

### Version 2.2.16 - 2026-08-06
*   **Advanced EDA Report:** Dramatically improved the EDA reporting logic within `dataset_analyzer.py`. The report now includes data quality checks (finding duplicates via hash, corrupt images, tiny images), generates comprehensive dataset metric graphs (including BBox correlations and aspects), creates a properly formatted DOCX with indexes, and applies automatic heuristic conclusions (interpreting imbalance thresholds and size variance).
*   **EDA Artifact Cleanup:** The `EDAReportGenerator` now explicitly destroys the entire old EDA results directory before writing the new report, preventing out-of-date plots from contaminating the newest runs.
*   **Version Update:** Bumped executor version to v2.2.16.

### Version 2.2.15 - 2026-08-06
*   **LLM Analyzer Improvements:** Added docx and markdown generation directly from the executor state to match EDA structure.
*   **Log Persistence:** Fixed main.py cleanup logic to preserve logs_*.txt files for easier debugging.
*   **Version Update:** Bumped executor version to v2.2.15.

### Version 2.2.14 - 2026-08-06
*   **General Cleanup:** The executor cleans the entire `train_service_results` directory at the start of a new training session to avoid conflicts or overlaps with previous runs.
*   **Preserve Extras Artifacts:** Adjusted `wtrain/app/main.py` and `wtrain/lib/src/wyolo/trainer/trainer_wrapper.py` to skip the `extras/` directory when cleaning up the artifacts directory at the start of a training run. Inside this `extras` folder, subfolders like `eda/` (for pre-training reports) and `llm/` (for post-training LLM analysis) are generated and safely preserved.
*   **Version Update to v2.2.14:** Bumped executor version to `v2.2.14`.

### Version 2.2.13 - 2026-08-05
*   **WPipe-compliant post-train layout:** Reorganized the post-training pipeline into the WPipe standard structure: `dto/post_train_context.py` (shared `PostTrainContext`), `states/post_train.py` (`PostTrain`) and `states/llm_analyzer.py` (`LlmAnalyzer`) exported via `states/__init__.py`, with `post_train.py` acting as the pipeline orchestrator. `trainer_wrapper` imports remain unchanged.
*   **Version Update to v2.2.13:** Bumped executor version to `v2.2.13`.

### Version 2.2.12 - 2026-08-05
*   **PostTrain train-image fallback:** `PostTrain._find_images` now falls back to `train/images` when the dataset has no images in `test/`, `val/`, or `valid/`, so `post_train_results` is always populated with prediction images (previously empty for datasets without a test split, e.g. `Deteksi_komponen_elektronik`).
*   **Decluttered post-train logging:** Removed excessive prints from `PostTrain` and `TrainingReportAnalyzer` (full OpenCode stdout/stderr dump, per-image processing lines); only concise summary lines remain.
*   **Robust CSV fallback report:** `_generate_fallback_report` handles real YOLO column names (`train/box_loss`, `val/box_loss`, `metrics/precision(B)`, ...) and protects all float conversions, so `llm.md` is always written even when OpenCode fails.
*   **Version Update to v2.2.12:** Bumped executor version to `v2.2.12`.

### Version 2.2.11 - 2026-08-05
*   **LLM Report Generation in Executor:** Added `LlmAnalyzer` step to `pipeline_post_train.set_steps` in `lib/src/wyolo/trainer/post_train.py`. It runs the ported `TrainingReportAnalyzer` (OpenCode with 180s timeout + CSV fallback) on `evaluation_metrics/results.csv` and writes `llm.md` into the shared results directory (`/wyolo/worker/train_service_results`). Because `mlflow.log_artifacts(ARTIFACTS_PATH)` runs after `pipeline_post_train.run` in `on_train_end`, `llm.md` is automatically uploaded to MLflow as an artifact. The invoker no longer calls OpenCode itself — it reads the generated `llm.md` and its Gradio renders it directly.
*   **OpenCode Installed in Executor Image:** Added `curl` and `RUN curl -fsSL https://opencode.ai/install | bash` to the executor Dockerfile so the LLM analysis runs natively inside the executor container.
*   **Version Update to v2.2.11:** Bumped executor version to `v2.2.11`.

### Version 2.2.10 - 2026-08-05
*   **Version Update to v2.2.10:** Bumped executor version to `v2.2.10`.
*   **Host env snapshot refresh:** Updated `config/user.env` with the current worker host date/time snapshot.

### Version 2.2.9 - 2026-08-04
*   **Restore Deleted MLflow Experiments Before Training:** `Mlflow_setup.set_config_vars` now checks the target MLflow experiment by name; if it exists with `lifecycle_stage == "deleted"` it is restored (or created if missing). Previously the ultralytics MLflow callback raised a REST exception on `set_experiment` for deleted experiments (e.g. `color_ball_v2`), which aborted `on_train_end` before `artifacts_organice` could publish `evaluation_metrics/results.csv` and the other artifacts, leaving the invoker's LLM analyzer unable to find the results and flagging the run as `failed`.
*   **Disable Inherited Healthcheck in Executor Image:** Added `HEALTHCHECK NONE` to the executor Dockerfile to override the base image healthcheck (`(opencode --version && nvidia-smi) || exit 1`), which failed because `opencode` is not installed in the container, leaving the executor permanently `unhealthy`.
*   **Version Update to v2.2.9:** Bumped executor version to `v2.2.9`.

### Version 2.2.8 - 2026-08-04
*   **Fix get_base_config Missing /config Directory:** `get_base_config` in `app/states/utils/util.py` now creates the `/config` directory before writing `final_config.yaml`. The `check_minio_buckets` step called `read_base_config` early in the pipeline and crashed with `[Error Code: 502] No such file or directory: '/config/final_config.yaml'` (captured as a pipeline error, leaving the run flagged as `failed` even though training completed and `results.json` was written).
*   **Version Update to v2.2.8:** Bumped executor version to `v2.2.8`.

### Version 2.2.7 - 2026-08-03
*   **Dataset Analyzer Integration:** Embedded `DatasetAnalyzer` directly into `app/states/utils/dataset_analyzer.py` inside the executor container. This allows the invoker's EDA state to run analysis natively via the executor container environment without transferring scripts.

### Version 2.2.6 - 2026-07-31
*   **Support valid/ Dataset Folder & Debug Info:** Integrated support for scanning the `valid/images/` folder (Roboflow notation) and added print statements detailing the number of found images and verification examples.
*   **Exclude results.png Plot:** Added the `"results"` prefix to the image filter to completely ignore training progress graphs like `results.png` or `results.txt`.

### Version 2.2.5 - 2026-07-31
*   **Precision Filtering for YOLO Metric Plots:** Replaced the broad folder keyword filter with a highly specific filename prefix/suffix check (targeting `confusion_matrix`, `curve`, `train_batch`, `val_batch`, `labels.jpg`), ensuring Roboflow dataset images with `val_` or `train_` filename prefixes are processed correctly and uploaded to MLflow.

### Version 2.2.4 - 2026-07-31
*   **Permit Dataset Subfolders in Filter:** Patched the image filter in `post_train.py` to allow image paths containing `train/` and `val/` directories, preventing valid test dataset images from being discarded.

### Version 2.2.3 - 2026-07-31
*   **Filter Training Results Artifacts:** Added advanced filtering in `post_train.py` to exclude training artifacts (confusion matrices, curves, batches) from being processed and drawn with bounding boxes during validation.

### Version 2.2.2 - 2026-07-31
*   **Wipe-out Previous Predictions:** Added automatic folder cleanup for `post_train_results/` using `shutil.rmtree` before executing new trials, preventing prediction outputs from overlapping across runs.
*   **Refactor Pipeline Steps:** Renamed the wpipe step `StepClass` to `PostTrain` for cleaner code naming conventions.
*   **Bump Version:** Bumped version to `2.2.2` in `main.py`.

### Version 2.2.1 - 2026-07-31
*   **Checkpoint Optimization:** Increased `EPOCH_TO_SAVE` limit to 25 epochs to minimize intermediate metric logging and artifact uploads to MLflow during long runs.
*   **Version and Imports Saneation:** Bumped internal version to `2.2.1` in `main.py` and removed unused Tkinter/NumPy imports in `post_train.py`.
*   **Massive Docker Broadcast Pull Command:** Registered a new custom Celery remote control handler (`force_docker_pull`) inside the worker invoker to enable fast, massive cluster-wide image pulling.
*   **AI Agent Workflows Sync:** Added rules in `AGENTS.md` to require AI agents to propose massive node updates using the MCP tool `trigger_broadcast_docker_pull` after any docker image push.

### Version 2.2.0 - 2026-07-31
*   **Robust Preview Predictions:** Patched prediction execution in `post_train.py` and `trainer_wrapper.py` by instantiating the high-level `YOLO` wrapper with final best weights (resolving the missing `.predict()` method error), and recursive image subfolder scanning.
*   **MLflow Artifact Path Correction:** Routed the post-training predictions output directory to `self.ARTIFACTS_PATH`, ensuring that the generated `post_train_results/` preview images are uploaded as runs artifacts.

### Version 2.1.1 - 2026-07-31
*   **Intermediate Checkpoint Optimization:** Optimized MLflow artifact upload intervals in `on_epoch_end`. The trainer now saves and logs metrics only during the first epoch and then at every 10-epoch interval (`EPOCH_TO_SAVE = 10`), reducing runtime bandwidth and disk consumption.

### Version 2.1.0 - 2026-07-31
*   **Post-Train Preview Predictions:** Added a new post-training preview execution step to the pipeline. It reads test images from the dataset and executes YOLO preview predictions, saving outputs to the project temp directory.
*   **Cleaned Imports and Core Bump:** Upgraded the internal version to `v2.1.0` in `main.py` and consolidated trainer imports.

### Version 2.0.0 - 2026-07-03
*   **YOLO26 & /examples/ Re-structuring:** Migrated dataset examples directory from `/examples/clasifier` to clean `/examples` path and updated all 3 training YAML models.
*   **Fuzzy Metrics Matching:** Integrated regex parsing to automatically extract validation metrics (`mAP50(B)` / `mAP50(M)`) for MLflow logs.
*   **Pre-execution Mount Cleanups:** Shifted output directory wipe out to container startup in `main.py` to prevent metrics overlaps.
*   **CIFS Touch Validation Test:** Added hot touch write permissions verification to `/usr/local/bin/mount-cifs.sh`.

### Version 1.0.0 (Initial Release) - 2026-02-10
*   Ephemeral Docker execution layer using YOLOv8 classification.
*   Telemetry tracking with RAM and CPU consumption stats.

---

**William R.** - AI Leader & Solutions Architect

## Licensing and Usage

This project uses a **PolyForm Noncommercial License** model:
- **Community/Research**: Licensed under the PolyForm Noncommercial. See [LICENSE](LICENSE).
- **Commercial**: Requires a commercial license. See [COMMERCIAL.md](COMMERCIAL.md) for details.

### Academic Research
If you use this project in academic research, you are required to cite this repository using the provided `CITATION.cff` and notify the author with a link to your publication.


## Changelog
### Version 2.2.53 - 2026-12-18
- Added `inference_examples_generator.py` to `finalize_extras_and_report` (`extras_report_step.py`), generating tailored `infer_wyolo.py`, `infer_wpipe_microservice.py`, and `infer_ultralytics.py` scripts in `extras/inference_examples/` for the trained `best.pt` model.

### Version 2.2.52 - 2026-12-18
- Added `STRICT_EDA_GATE` pre-train blocking support and `SlackNotifier` alerts in `audit_data_quality` (`data_quality_step.py`).

### Version 2.2.51 - 2026-12-18
- Integrated `wyoloservice-data-prep>=0.4.0` in `audit_data_quality` (`data_quality_step.py`) to generate corporate `eda.docx`, `eda.pdf`, `eda.html`, and `eda.json` directly inside `extras/report/` for automatic MLflow artifact synchronization.

### Version 2.2.50 - 2026-12-15
*   **Pre-Train Data Quality Audit (`audit_data_quality`):** Added non-destructive dataset audit generating `extras/data_quality/quality_report.json` and `quality_summary.png`.
*   **NeuralForge AI Branded Extras Charts (`extras_charts.py`):** Automated PNG bar charts for all `extras/` analysis subdirectories.
*   **Offline Local VLM & Technical Reports (`extras/report/`):** Generates `<study_name>_report.docx`, rendered PDF via LibreOffice, `report.html`, and suggested `config_train.yaml` with VLM (`ollama-svc`) interpretations, explained XAI heatmaps, structured metric tables, and extras appendices, synced to the study MLflow run along with `config/train_config.yaml`.
*   **Air-Gapped Image Pre-Cache & Warning Guards:** Pre-cached base YOLO `.pt` weights in `Dockerfile`, added `libreoffice-writer`, and added `wyolo_patches.py` to prevent `ModelFocusDescriber` and `OutlierFailureAnalyzer` warnings on classification datasets.

### Version 2.2.49 - 2026-12-02
*   **Configurable Executor TaskTimer Ceiling (`main.py`):** Replaced the hardcoded `900s` (15-minute) `TaskTimer` ceiling with `int(os.getenv("EXECUTOR_TIMEOUT_SECONDS", "56160"))` (`15.6h` default) so multi-hour training runs are never prematurely aborted by the internal timer.
*   **Explicit MLflow & MinIO S3 Environment Precedence (`config_manager.py`):** Honored explicit `MLFLOW_TRACKING_URI`, `MLFLOW_S3_ENDPOINT_URL`, `MINIO_PORT`, `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY` environment variables instead of overwriting them with `CIFS_USER`/`CIFS_PASS` or hardcoded ports.
*   **Dynamic Call-Time Redis Resolution & Collision-Free Keys (`publish_results.py`, `error_capture.py`):** Resolved `REDIS_HOST` and `REDIS_PORT` at call time rather than import time, and included `%H-%M-%S` timestamps plus `task_id[:8]` suffixes in `wyolo:results:*`, `wyolo:errors:*`, and `wyolo:request:*` Redis keys.
*   **Trial Index Resolution (`train.py`):** Parsed integer-convertible `TRIAL_ID` environment variable or `config.get("trial_number", 1)` instead of hardcoding `trial_number=1`.
*   **Version Update:** Bumped worker/executor version to v2.2.49.

### Version 2.2.48 - 2026-12-01
*   **Task Identifier Preservation:** Updated `get_complete_config` in `config_manager.py` to preserve user/invoker `task_id` (`user_dict["task_id"]` or `TASK_ID` environment variable) instead of overwriting it with `"test_training_001"`.
*   **Redis Port Alignment:** Updated default `REDIS_PORT` in `config.yaml` from `23438` (Redis Commander UI) to `23437` (Redis server).
*   **CIFS Mount Hardening & Password Masking:** Masked Samba `CIFS_PASS` in container logs, added SMB `vers=3.0` / `vers=2.1` fallback with soft timeouts, aligned `.dvc/config` `[remote "minio"]` endpoint URL (`http://${CONTROL_HOST}:23439`), and verified real `/proc/mounts` mount status prior to write probes.
*   **Redis Error Diagnostics Publishing:** Upgraded `error_capture` (`v1.1`) to publish uncaught pipeline step tracebacks to `wyolo:errors:*` via `wredis.hash.RedisHashManager`.
*   **Version Update:** Bumped worker/executor version to v2.2.48.

### Version 2.2.46 - 2026-11-16
*   **Residual Artifact Prevention in extras:** Removed the directory preservation exception `if item == "extras"` in `main.py`, guaranteeing complete purging of `/wyolo/worker/train_service_results` and `extras/` prior to every new training session. Prevents heatmaps and predictions from prior runs from persisting into subsequent experiments.
*   **Version Update:** Bumped worker/executor version to v2.2.46.

### Version 2.2.45 - 2026-11-16
*   **Flexible Floating Dependency for wyolo:** Updated `wyolo` dependency from fixed pinning (`==2.2.16`) to floating requirement (`wyolo>=2.2.18`) in `Dockerfile` and `requirements.txt`.
*   **Always Latest Library Consumption:** Configured the executor container to pull the newest version of `wyolo` available on PyPI automatically without pinning boundaries.
*   **Version Update:** Bumped worker/executor version to v2.2.45.

### Version 2.2.44 - 2026-11-13
*   **Official wyolo Library Migration:** Completely decoupled worker executor from vendored local code by removing internal `lib/` and `_trainer/` directories.
*   **Dependency Standardization:** Worker executor now officially depends on and installs `wyolo==2.2.16` from PyPI.
*   **Architecture Governance:** Added persistent agent governance rule (`.agents/rules/use_wyolo_library.md`) strictly enforcing usage of the official corporate `wyolo` library without local code duplication.
*   **Version Update:** Bumped worker/executor version to v2.2.44.

### Version 2.2.43 - 2026-11-09
*   **XAI Metadata Manifest Generation (`xai_manifest.json`):** In `ModelFocusDescriber`, automatically inspects all generated Eigen-CAM heatmaps in `extras/model_focus/`, correlates them with clean test images in `extras/post_train_results/`, extracts class mappings from the dataset configuration, and generates a structured `xai_manifest.json`.
*   **Version Update:** Bumped worker/executor version to v2.2.43.

### Version 2.2.40 - 2026-11-06
*   **WPipe Architecture Compliance:** Upgraded `executor_v2.0/wtrain` to standard WPipe microservice architecture with declarative `pipelines.py`, typed `dto/` packages, and modularized SRP utilities in `utils/`.
*   **Zero Reflection and Type Safety:** Removed dynamic `getattr`/`hasattr` usage and enforced Google-style docstrings, strict 100% English, and 200-line file modularity limit.
*   **Docker Test Suite & Coverage:** Ensured 100% dockerized test pass rate with 97% code coverage and isolated legacy vendoring.
*   **Version Update:** Bumped executor version to v2.2.40.

### Version 2.2.38 - 2026-11-03
*   **Smart Fitness Fallback Resolution:** Implemented auto-resolution of Optuna objective fitness metrics based on task/style/model name pattern.
*   **Defensive Batch Resolution:** Preserved explicit user positive integer batch parameters while defaulting omitted or negative batch to AutoBatch fraction based on `MAX_GPU`.
*   **Version Update:** Bumped executor version to v2.2.38.

### Version 2.2.37 - 2026-10-29
*   **PyLaTeX Table Rule Construction Fix:** Fixed PyLaTeX `TableError` in `latex_exporter.py` by appending rule commands rather than row-adding them.
*   **Defensive Post-Train Step Execution:** Replaced instance-level monkey-patching in `safe_step` with a callable wrapper class `SafeStep` in `post_train_pipeline.py`.
*   **Context Propagation:** Extended `PostTrain` state return contract to pass `image_data`, `model_path`, `images_test_path`, and paths required by `ImageECamYOLO`.
*   **Version Update:** Bumped executor version to v2.2.37.

### Version 2.2.36 - 2026-10-29
*   **PyTorch Per-Process VRAM Fraction Ceiling:** Enforces `torch.cuda.set_per_process_memory_fraction(MAX_GPU / 100.0)` in `create_trainer` across all CUDA devices, preventing PyTorch and Ultralytics AutoBatch from probing or allocating 100% of GPU VRAM.
*   **Defensive DataLoader Workers Cap:** Caps `train_params['workers']` to at most 2, preventing multi-process CPU lockup and swap thrashing.
*   **Version Update:** Bumped executor version to v2.2.36.

### Version 2.2.35 - 2026-10-26
### Version 2.3.4 - 2026-12-15
*   **Official Template Editorial Engine (`report_template_filler.py`, `report_appendices.py`, `report_generator.py`):** Populates all 88 paragraphs and 16 structured tables of `report_template.docx` (preserving the template file untouched on disk while injecting `paginas_intermedias_word.jpeg` in memory for intermediate-page backgrounds), enables automatic TOC updates (`w:updateFields`), formats Annex A as 2-column side-by-side (`Original | Eigen-CAM Heatmap`) comparison cards, formats Annex B with all `extras/` charts and tables, generates suggested `config_train.yaml` (Chapter 9.1), and renders `.pdf` via headless LibreOffice + offline Ollama VLM (`ollama-svc:11434`).

*   **Post-train resilience & safe steps:** Wrapped `ImageECamYOLO` and `LlmAnalyzer` in `safe_step(...)` in `post_train_pipeline.py`.
*   **Fail-safe MLflow artifact logging:** Wrapped `pipeline_post_train.run(...)` inside `try...except` in `trainer_wrapper.py` (`on_train_end` callback) ensuring weights (`best.pt`, `last.pt`) and metrics (`results.csv`) are always logged to MLflow/MinIO.
*   **Dependency upgrade:** Updated `wyolo` dependency to `wpipe-plugins>=0.1.3` (fixing `grad-cam 1.5.7+` signature mismatch with `targets=None` and hook memory leaks).

### Version 2.2.29 - 2026-10-20
*   **Defensive MAX_GPU float parsing:** Cast `MAX_GPU` environment variable through `float` before `int` in `trainer_wrapper.py` (both root and lib implementations) to prevent `ValueError: invalid literal for int() with base 10` when formatted as float strings (e.g. `'50.0'`).

### Version 2.2.28 - 2026-08-12
*   **Fix double replacement of dataset path:** Fixed a bug in `train.py` that caused dataset paths containing `/datasets/` to be replaced twice, resolving `os error 2` during training.
*   **Version Update to v2.2.28:** Bumped executor version to `v2.2.28`.

- Bumped version due to License update to PolyForm Noncommercial and Dual Licensing model.

---

## 👤 Author & Official Affiliation

* **William Steve Rodriguez Villamizar (Wisrovi)**
* **Role:** Principal AI Engineer & Applied AI Solutions Architect | Scientific Researcher
* 📧 **Email:** [wisrovi.rodriguez@gmail.com](mailto:wisrovi.rodriguez@gmail.com)
* 🌐 **Official Portal:** [wisrovi.dev](https://wisrovi.dev)
* 💼 **LinkedIn:** [wisrovi-rodriguez](https://www.linkedin.com/in/wisrovi-rodriguez/)
* 🆔 **ORCID:** [0009-0005-0710-1861](https://orcid.org/0009-0005-0710-1861)
* 📦 **PyPI:** [pypi.org/user/wisrovi/](https://pypi.org/user/wisrovi/)
* 🐙 **GitHub:** [@wisrovi](https://github.com/wisrovi)
