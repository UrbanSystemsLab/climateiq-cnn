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

Stage 2 queues an area automatically when rescaling and its 9 rainfall configs are done, if `PREDICTION_AUTO_ENQUEUE` is set. For older areas, use `--config-group` when their configs aren't under `<area>_config/`, and `--partial-grid` when they recorded only some grid chunks.

## Models

Models live in `gs://test-climateiq-flood-models/<YYYYMMDD>-<name>-<N>/`, where `N` is a version number from 0 to 100. Uploads never overwrite. `model.json` lists each file's sha256, and prep checks every file against it.

```
python -m prediction publish-model 20261119-physics-convlstm-p256-1 ./savedmodel_256 --source "<where it came from>"
```

Set `CIQ_MODEL_ID` in `torch.env` to switch models. A request uses the model that was set when it was claimed.

## Torch setup

1. Clone the repo to `$CIQ_CODE_DIR`, then create the poller venv: `python3 -m venv $CIQ_VENV && $CIQ_VENV/bin/pip install -r usl_pipeline/3_prediction/requirements-host.txt`. The venv needs Python 3.10 or newer.
2. Copy `torch.env.example` to `~/climateiq/torch.env`, fill it in, and put the `hpc-prediction-runner` key at `$GOOGLE_APPLICATION_CREDENTIALS`.
3. Pull the image:
   ```
   . ~/climateiq/torch.env
   APPTAINER_DOCKER_USERNAME=_json_key APPTAINER_DOCKER_PASSWORD="$(cat $GOOGLE_APPLICATION_CREDENTIALS)" \
     apptainer pull $CIQ_IMAGE docker://us-central1-docker.pkg.dev/climateiq-test/usl-pipeline/prediction:dev
   ```
4. Ask the HPC team to install `crontab.example` on one login node.

**Until the cron job exists**, run a pass by hand on a login node:

```
. ~/climateiq/torch.env && cd "$CIQ_ROOT" && "$CIQ_VENV/bin/python" -m prediction poll
```

A pass claims queued requests, up to 2 active (based off SLURM limits), and submits each one's whole chain. Publish ends a request by itself. Run another pass to start requests still queued, or after a job fails, to resubmit it or mark the request failed. Run passes from the account that submitted the jobs.

**Dry run:** `"$CIQ_VENV/bin/python" -m prediction dry-run manifest.json` submits a manifest's chain without the queue. The mosaics stay in `$CIQ_ROOT/dry-runs/<area>/<UTC time>/mosaic/`, and nothing is uploaded.

**Code updates:** jobs run the checkout in `$CIQ_CODE_DIR`. Pull only when `status` shows nothing active.

**Image updates:** the image holds only dependencies (TensorFlow 2.22.0, rasterio, scipy, WhiteboxTools). Rebuild it with `gcloud builds submit --config=usl_pipeline/3_prediction/cloudbuild.yaml .`, then pull it again.

**GPUs:** jobs run on L40S, A100, H100 and H200 by default (`CIQ_GPU_CONSTRAINT`). Output bits differ slightly between GPU types.

## Outputs

Stage 4 reads this layout.

```
flood_predictions/<area>_Predictions/<area>%2FRainfall_Data_<N>.txt/<area>_Predictions_mosaic_peak_wgs84.tif
```

- Stage 4 starts once all 9 mosaics exist.
- Each mosaic carries the metadata `ciq-request` and `ciq-model`.
- Test requests publish to `test-climateiq-predictions`, and prod requests to `climateiq-predictions`.

**Re-predicting:**
1. Delete `h3_csv_cache/<city>_max.csv` from `climateiq-h3-pipeline-1770319032`, or stage 4 skips the city.
2. Queue the area with `--replace`. Without it, a request for an area that already has mosaics fails.

## Local runs and tests

`run-local` predicts from a manifest file without the queue and without uploading anything. Use it for parity checks:

```
python -m usl_lib.prediction.enqueue AREA --output manifest.json
python -m prediction run-local manifest.json --model-dir ./savedmodel_256 --work ./parity \
  --chunks chunk_3_4,chunk_0_0 --scenarios 1
```

Tests: `pytest usl_pipeline/3_prediction`. They use a local store and a numpy stand-in for the model.
