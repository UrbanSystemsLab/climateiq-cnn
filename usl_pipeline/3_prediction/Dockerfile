# Environment-only image for the stage 3 Slurm jobs; slurm/in_image.sh binds the
# code in. Build from the repository root:
#   gcloud builds submit --config=usl_pipeline/3_prediction/cloudbuild.yaml .

FROM python:3.11-slim-bookworm

ENV PIP_ROOT_USER_ACTION=ignore
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONUNBUFFERED=1

# WhiteboxTools 2.4.0, pinned by checksum.
ARG WBT_URL=https://www.whiteboxgeo.com/WBT_Linux/WhiteboxTools_linux_amd64.zip
ARG WBT_SHA256=370493b569aaf84977fde95921f96d4a39c1820a2d36d907da9d53772295f440
RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends ca-certificates curl libexpat1 unzip \
    && curl -fsSL -o /tmp/wbt.zip "$WBT_URL" \
    && echo "$WBT_SHA256  /tmp/wbt.zip" | sha256sum -c - \
    && unzip -q /tmp/wbt.zip -d /tmp/wbt \
    && mv /tmp/wbt/WhiteboxTools_linux_amd64/WBT /opt/WBT \
    && rm -rf /tmp/wbt /tmp/wbt.zip \
    && /opt/WBT/whitebox_tools --version \
    && apt-get purge -y curl unzip \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*
ENV WBT_PATH=/opt/WBT

COPY usl_pipeline/3_prediction/requirements.txt /tmp/requirements.txt
RUN python -m pip install "tensorflow[and-cuda]==2.22.0" -r /tmp/requirements.txt \
    && python -c "import tensorflow, rasterio, scipy, whitebox, google.cloud.storage"
