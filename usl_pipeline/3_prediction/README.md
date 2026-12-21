# Stage 3: Prediction

Predicts flood depth at the end of each of a study area's 9 rainfall scenarios on NYU Torch, and publishes one WGS84 mosaic per scenario for stage 4.

```
stage 2 / enqueue CLI ─▶ gs://<prefix>climateiq-prediction-jobs/requests/<area>/<request_id>/manifest.json
cron poller on Torch ─▶ prep (CPU) ─▶ pred[1-9] (GPU array) ─▶ publish (CPU) ─▶ predictions bucket ─▶ stage 4
```

- **prep** downloads the model, rainfall vectors and feature chunks, and builds each chunk's 12-channel input once.
- **pred** runs one scenario per array task and writes each chunk's depth at the rollout's last step.
- **publish** mosaics the scenarios, uploads mosaics 1 to 9 in order, and ends the request.

## Queue

A request's state is set by which of its objects exist. Each object is written once and never changed.

| Objects | State |
|---|---|
| `manifest.json` | queued |
| + `claim.json` | active (Torch run directory, model, code SHA) |
| + `final.json` | `published`, `failed`, `superseded` or `cancelled`, with a reason |

- The newest request of an area wins, and older ones are superseded.
- Request ids sort by time: `<UTC>-g<generation>` from stage 2, `<UTC>-manual` by hand.
- Failed jobs are resubmitted for the missing work only, up to 3 submissions.
- Slurm logs of finished requests are in `logs/<area>/<request_id>/`.
- `heartbeat.json` records the poller's last pass.

```
python -m usl_lib.prediction.enqueue AREA [--replace] [--config-group G] [--partial-grid] [--dry-run]
python -m prediction status [AREA] --queue-bucket test-climateiq-prediction-jobs
python -m prediction cancel AREA --queue-bucket test-climateiq-prediction-jobs
```

Stage 2 queues an area automatically when rescaling and its 9 rainfall configs are done, unless `PREDICTION_AUTO_ENQUEUE` is `false`. For older areas, use `--config-group` when their configs aren't under `<area>_config/`, and `--partial-grid` when they recorded only some grid chunks.

## Models

Models live in `gs://test-climateiq-flood-models/<YYYYMMDD>-<name>-<N>/`, where `N` is a version number from 0 to 100. Uploads never overwrite. `model.json` lists each file's sha256, and prep checks every file against it.

```
python -m prediction publish-model 20261119-physics-convlstm-p256-1 ./savedmodel_256 --source "<where it came from>"
```

Set `CIQ_MODEL_ID` in `torch.env` to switch models. A request uses the model that was set when it was claimed.

## Torch setup

1. Get a service account key with these roles:
   - `roles/storage.objectUser` on `test-climateiq-prediction-jobs` and `test-climateiq-predictions`
   - `roles/storage.objectViewer` on `test-climateiq-flood-models` and `test-climateiq-study-area-feature-chunks`
   - `roles/artifactregistry.reader` on the `usl-pipeline` image repository
2. On Torch, put these in `~/climateiq`:
   - the key, as `hpc-prediction-runner.json` with mode 600
   - `torch.env.example`, as `torch.env`, filled in
   - `cron/stage3-cron.sh`, as `bin/stage3-cron.sh`
3. Run `bash ~/climateiq/bin/stage3-cron.sh` and read `~/climateiq/cron.log`. This does exactly what cron does. The first pass submits a job that pulls the image, and requests wait for it.
4. Ask the HPC team to install the crontab line at the top of `cron/stage3-cron.sh` on one login node.

A pass claims queued requests, up to 2 active (based off SLURM limits), and submits each one's whole chain. Publish ends a request by itself. Run passes from the account that submitted the jobs. `touch ~/climateiq/PAUSE` stops new passes.

**Other commands:** `stage3-cron.sh ARGS...` runs `python -m prediction ARGS...`, for example `stage3-cron.sh status`.

**Dry run:** `stage3-cron.sh dry-run /path/to/manifest.json` submits a manifest's chain without the queue. The mosaics stay in `$CIQ_ROOT/dry-runs/<area>/<UTC time>/mosaic/`, and nothing is uploaded.

**Code updates:** each pass downloads the newest commit of `CIQ_REF`, which defaults to `main`. If that commit fails, the last commit that worked runs instead. Jobs keep the code they were submitted with.

**Image updates:** the image holds only dependencies (TensorFlow 2.22.0, rasterio, scipy, WhiteboxTools). Rebuild it with `gcloud builds submit --config=usl_pipeline/3_prediction/cloudbuild.yaml .`, then put its digest in `IMAGE_URI` in `config.py`.

**Monitoring:** the `Stage 3 health` workflow fails if the poller has stopped, the image is missing, or a request failed in the last day.

**GPUs:** jobs run on RTX Pro 6000, L40S, A100, H100 and H200 by default (`CIQ_GPU_CONSTRAINT`). The RTX Pro 6000s are the priority GPUs of `torch_pr_278_humanities`. Output bits differ slightly between GPU types.

## Outputs

Stage 4 reads this layout.

```
flood_predictions/<area>_Predictions/<area>%2FRainfall_Data_<N>.txt/<area>_Predictions_mosaic_peak_wgs84.tif
```

- Stage 4 starts once all 9 mosaics exist.
- Each mosaic carries the metadata `ciq-request` and `ciq-model`.
- Test requests publish to `test-climateiq-predictions`, and prod requests to `climateiq-predictions`.

**Re-predicting:** register the area again, or queue it with `--replace`. Without `--replace`, a manual request for an area that already has mosaics fails.

## Local runs and tests

`run-local` predicts from a manifest file without the queue and without uploading anything. Use it for parity checks:

```
python -m usl_lib.prediction.enqueue AREA --output manifest.json
python -m prediction run-local manifest.json --model-dir ./savedmodel_256 --work ./parity \
  --chunks chunk_3_4,chunk_0_0 --scenarios 1
```

Tests: `pytest usl_pipeline/3_prediction`. They use a local store and a numpy stand-in for the model.
