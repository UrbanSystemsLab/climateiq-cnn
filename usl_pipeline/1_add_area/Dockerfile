# Cloud Run Job image for add_area.
#   podman build -f usl_pipeline/1_add_area/Dockerfile -t add-area .

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_ROOT_USER_ACTION=ignore
# Unbuffered so job logs stream rather than appearing only at exit.
ENV PYTHONUNBUFFERED=1

RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-gdal gdal-bin libgdal-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /usl_pipeline/1_add_area

# usl_lib is copied below rather than installed.
COPY usl_pipeline/1_add_area/requirements.txt .
RUN grep -v '^-e ' requirements.txt > /tmp/requirements.txt \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        --ignore-installed \
        -r /tmp/requirements.txt \
        --extra-index-url https://code.usgs.gov/api/v4/groups/859/-/packages/pypi/simple

# hdsc.nws.noaa.gov (NOAA Atlas 14 rainfall) doesn't send its intermediate
# certificate, so requests can't verify it unless certifi's bundle includes it.
COPY usl_pipeline/1_add_area/certs/digicert-global-g2-tls-rsa-sha256-2020-ca1.pem /tmp/
RUN cat /tmp/digicert-global-g2-tls-rsa-sha256-2020-ca1.pem >> "$(python3 -m certifi)"

COPY usl_pipeline/usl_lib/usl_lib ./usl_lib
COPY usl_pipeline/1_add_area .

ENTRYPOINT ["python3", "main.py"]
