"""tf.data.Datasets for training FloodML model on CityCAT data."""

import logging
import random
import pathlib
import numpy as np
from scipy.ndimage import uniform_filter
from typing import Any, Iterator, Tuple

from google.cloud import firestore  # type:ignore[attr-defined]
from google.cloud import storage  # type:ignore[attr-defined]
import tensorflow as tf

from usl_models.flood_ml import constants
from usl_models.flood_ml import metastore
from usl_models.flood_ml import model
from usl_models.shared import downloader

TEMPORAL_FILENAME = "temporal.npy"
FEATURE_DIRNAME = "geospatial"
LABEL_DIRNAME = "labels"


def compute_dem_sink_channel(geo_np: np.ndarray) -> np.ndarray:
    """Compute DEM sink depth as a 10th geospatial channel.

    Identifies pixels locally lower than their neighbourhood (DEM depressions)
    weighted by surrounding imperviousness — where water physically accumulates.
    This gives the model an explicit routing signal that raw elevation (ch0) only
    encodes implicitly, particularly important for flat cities (Phoenix PV).

    Channel layout (feature_raster_transformers.py):
        ch0 = elevation (normalised 0-1)   ch1 = valid mask   ch4 = K_s (0=impervious)

    Returns: (H, W, 1) float32, normalised [0, 1].  Append to geo_np to get (H, W, 10).
    """
    elev = geo_np[:, :, 0].astype(np.float64)
    valid = geo_np[:, :, 1].astype(np.float64)
    imperv = ((geo_np[:, :, 4] == 0) & (valid > 0)).astype(np.float64)

    neigh = 80  # ~160 m neighbourhood at 2 m/px resolution
    local_mean = uniform_filter(elev * valid, size=neigh) / np.maximum(
        uniform_filter(valid, size=neigh), 1e-9
    )
    sink = np.maximum(0.0, local_mean - elev) * valid
    local_imperv = uniform_filter(imperv, size=neigh) / np.maximum(
        uniform_filter(valid, size=neigh), 1e-9
    )
    potential = sink * (0.2 + 0.8 * local_imperv)

    max_pot = float(potential.max())
    ch = (
        (potential / max_pot).astype(np.float32)
        if max_pot > 1e-9
        else np.zeros(geo_np.shape[:2], dtype=np.float32)
    )
    return ch[:, :, np.newaxis]  # (H, W, 1)


def compute_flow_features(geo_np: np.ndarray, cell_size: float = 2.0) -> np.ndarray:
    """D8 flow direction + flow accumulation via whitebox on the chunk DEM.

    Per-chunk D8 hydrology (not stitched across chunks — water is routed within
    the chunk only). Pass ``cell_size`` in metres/pixel so flow accumulation
    scales correctly at 2 m / 5 m / 10 m resolution.

    Channel layout (appended after compute_dem_sink_channel):
        ch10: D8 flow direction — whitebox pointer codes (1,2,4,...,128)
              normalised to [0, 1] by dividing by 255.
        ch11: D8 flow accumulation — log1p-transformed upstream cell count,
              normalised to [0, 1].

    Returns: (H, W, 2) float32. Append to (H, W, 10) to get (H, W, 12).

    rasterio + whitebox are heavyweight optional deps not pinned in
    setup.py. If they aren't installed (e.g. CI test env), return a
    zero-filled placeholder so the rest of the pipeline still runs;
    real training / inference machines must have both installed.
    """
    H, W = geo_np.shape[:2]
    try:
        import tempfile
        import rasterio
        import whitebox
        from rasterio.transform import Affine
    except ImportError:
        return np.zeros((H, W, 2), dtype=np.float32)

    valid = geo_np[:, :, 1].astype(np.float32)
    elev = geo_np[:, :, 0].astype(np.float32) * valid  # zero-fill nodata

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        dem_tif = tmp_path / "dem.tif"
        tr = Affine(cell_size, 0, 0, 0, -cell_size, H * cell_size)
        with rasterio.open(
            dem_tif,
            "w",
            driver="GTiff",
            height=H,
            width=W,
            count=1,
            dtype="float32",
            transform=tr,
            crs="EPSG:3857",
        ) as f:
            f.write(elev[np.newaxis])

        wbt = whitebox.WhiteboxTools()
        wbt.set_working_dir(str(tmp_path))
        wbt.set_verbose_mode(False)

        fdir_tif = tmp_path / "fdir.tif"
        facc_tif = tmp_path / "facc.tif"
        wbt.d8_pointer(dem=str(dem_tif), output=str(fdir_tif), esri_pntr=False)
        wbt.d8_flow_accumulation(
            i=str(fdir_tif),
            output=str(facc_tif),
            out_type="cells",
            log=False,
            clip=False,
            pntr=True,
            esri_pntr=False,
        )

        with rasterio.open(fdir_tif) as f:
            fdir = f.read(1).astype(np.float32) / 255.0
        with rasterio.open(facc_tif) as f:
            facc_raw = f.read(1).astype(np.float32)
            facc_log = np.log1p(np.maximum(facc_raw, 0.0))
            facc = facc_log / max(float(facc_log.max()), 1e-9)

    return np.stack([fdir * valid, facc * valid], axis=-1).astype(np.float32)


def _compute_all_geo_features(geo_np: np.ndarray, cell_size: float = 2.0) -> np.ndarray:
    """Append DEM sink (ch9) and flow features (ch10-11) to raw geo (H,W,9).

    Returns (H, W, 12).
    """
    sink = compute_dem_sink_channel(geo_np)  # (H, W, 1)
    flow = compute_flow_features(geo_np, cell_size)  # (H, W, 2)
    return np.concatenate([geo_np, sink, flow], axis=-1)


def _load_geo_with_sink(path, cell_size: float = 2.0) -> np.ndarray:
    """Load geospatial .npy and append physics channels → (H, W, 12)."""
    geo = np.load(path).astype(np.float32)
    return _compute_all_geo_features(geo, cell_size)


def _append_dem_sink(geo_tensor: tf.Tensor, cell_size: float = 2.0) -> tf.Tensor:
    """Append physics channels to a (H, W, 9) geospatial tf.Tensor → (H, W, 12)."""
    geo_np = geo_tensor.numpy().astype(np.float32)
    geo12 = _compute_all_geo_features(geo_np, cell_size)
    return tf.constant(geo12, dtype=tf.float32)


def load_dataset(
    sim_names: list[str],
    dataset_split: str,
    batch_size: int = 4,
    n_flood_maps: int = constants.N_FLOOD_MAPS,
    m_rainfall: int = constants.M_RAINFALL,
    max_chunks: int | None = None,
    firestore_client: firestore.Client = None,
    storage_client: storage.Client | None = None,
) -> tf.data.Dataset:
    """Creates a dataset which generates chunks for the flood model.

    This dataset produces the input for `model.call_n`.
    For training with teacher-forcing, `load_dataset_windowed` should be used instead.
    The examples are generated from multiple simulations.
    The dataset iteratively yields examples read from Google Cloud Storage to avoid
    pulling all examples into memory at once.

    Args:
      sim_names:  The simulation names, e.g. ["Manhattan-config_v1/Rainfall_Data_1.txt"]
      dataset_split: Which dataset split to load: train, val, and/or test.
      batch_size: Size of batches yielded by the dataset. Approximate memory
                  usage is 10GB * batch_size during training.
      n_flood_maps: The number of flood maps in each example.
      m_rainfall: The width of the temporal rainfall tensor.
      max_chunks: The maximum number of examples to yield from the dataset.
                  If `None` (default) yields all examples from the simulations.
      firestore_client: The client to use when interacting with Firestore.
      storage_client: The client to use when interacting with Cloud Storage.
    """
    firestore_client = firestore_client or firestore.Client()
    storage_client = storage_client or storage.Client()

    def generator():
        """Generator for producing full inputs and labels."""
        for sim_name in sim_names:
            for model_input, labels in _iter_model_inputs(
                firestore_client,
                storage_client,
                sim_name,
                n_flood_maps,
                m_rainfall,
                max_chunks,
                dataset_split,
            ):
                yield model_input, labels

    # Create the dataset for this simulation
    dataset = tf.data.Dataset.from_generator(
        generator=generator,
        output_signature=(
            dict(
                geospatial=_geospatial_dataset_signature(),
                temporal=_temporal_dataset_signature(m_rainfall),
                spatiotemporal=_spatiotemporal_dataset_signature(n_flood_maps),
            ),
            tf.TensorSpec(
                shape=(None, constants.MAP_HEIGHT, constants.MAP_WIDTH),
                dtype=tf.float32,
            ),
        ),
    )
    # If no batch specified, do not batch the dataset, which is required
    # for generating data for batch prediction in VertexAI.
    if batch_size:
        dataset = dataset.batch(batch_size)
    return dataset


def load_dataset_windowed(
    sim_names: list[str],
    dataset_split: str,
    batch_size: int = 4,
    n_flood_maps: int = constants.N_FLOOD_MAPS,
    m_rainfall: int = constants.M_RAINFALL,
    max_chunks: int | None = None,
    firestore_client: firestore.Client | None = None,
    storage_client: storage.Client | None = None,
) -> tf.data.Dataset:
    """Creates a dataset which generates chunks for flood model training.

    This dataset produces the input for `model.call` and should only be used
    for training, since it uses labels.
    For getting data to input into `model.call_n`, use `load_dataset` instead.
    The examples are generated from multiple simulations.
    They are windowed for training on next-map prediction.
    The dataset iteratively yields examples read from Google Cloud Storage to avoid
    pulling all examples into memory at once.

    Args:
      sim_names: The simulation names, e.g. ["Manhattan-config_v1/Rainfall_Data_1.txt"]
      dataset_split: Which dataset split to load: train, val, and/or test.
      batch_size: Size of batches yielded by the dataset. Approximate memory
                  usage is 10GB * batch_size during training.
      n_flood_maps: The number of flood maps in each example.
      m_rainfall: The width of the temporal rainfall tensor.
      max_chunks: The maximum number of examples to yield from the dataset.
                  If `None` (default) yields all examples from the simulations.
      firestore_client: The client to use when interacting with Firestore.
      storage_client: The client to use when interacting with Cloud Storage.
    """
    firestore_client = firestore_client or firestore.Client()
    storage_client = storage_client or storage.Client()

    def generator():
        """Windowed generator for teacher-forcing training."""
        for sim_name in sim_names:
            for model_input, labels in _iter_model_inputs(
                firestore_client,
                storage_client,
                sim_name,
                n_flood_maps,
                m_rainfall,
                max_chunks,
                dataset_split,
            ):
                for window_input, window_label in _generate_windows(
                    model_input, labels, n_flood_maps
                ):
                    yield (window_input, window_label)

    dataset = tf.data.Dataset.from_generator(
        generator=generator,
        output_signature=(
            dict(
                geospatial=tf.TensorSpec(
                    shape=(
                        constants.MAP_HEIGHT,
                        constants.MAP_WIDTH,
                        constants.GEO_FEATURES,
                    ),
                    dtype=tf.float32,
                ),
                temporal=tf.TensorSpec(
                    shape=(n_flood_maps, m_rainfall),
                    dtype=tf.float32,
                ),
                spatiotemporal=tf.TensorSpec(
                    shape=(n_flood_maps, constants.MAP_HEIGHT, constants.MAP_WIDTH, 1),
                    dtype=tf.float32,
                ),
            ),
            tf.TensorSpec(
                shape=(constants.MAP_HEIGHT, constants.MAP_WIDTH), dtype=tf.float32
            ),
        ),
    )
    # If no batch specified, do not batch the dataset, which is required
    # for generating data for batch prediction in VertexAI.
    if batch_size:
        dataset = dataset.batch(batch_size)
    return dataset


def load_prediction_dataset(
    study_area: str,
    city_cat_config: str,
    batch_size: int = 4,
    n_flood_maps: int = constants.N_FLOOD_MAPS,
    m_rainfall: int = constants.M_RAINFALL,
    max_chunks: int | None = None,
    firestore_client: firestore.Client | None = None,
    storage_client: storage.Client | None = None,
) -> tf.data.Dataset:
    """Creates a prediction dataset which generates chunks for flood model prediction.

    This dataset produces the input for `model.call_n`.
    For training with teacher-forcing, `load_dataset_windowed` should be used instead.
    The examples are generated from multiple simulations.
    The dataset iteratively yields examples read from Google Cloud Storage to avoid
    pulling all examples into memory at once.

    Args:
      study_area: The study area to build geospatial tensors for.
      city_cat_config: The config to build a temporal tensors for.
      batch_size: Size of batches yielded by the dataset. Approximate memory
                  usage is 10GB * batch_size during training.
      n_flood_maps: The number of flood maps in each example.
      m_rainfall: The width of the temporal rainfall tensor.
      max_chunks: The maximum number of examples to yield from the dataset.
                  If `None` (default) yields all examples from the simulations.
      firestore_client: The client to use when interacting with Firestore.
      storage_client: The client to use when interacting with Cloud Storage.
    """
    firestore_client = firestore_client or firestore.Client()
    storage_client = storage_client or storage.Client()

    def generator():
        """Generator for producing full inputs from study area."""
        for model_input, metadata in _iter_model_inputs_for_prediction(
            firestore_client,
            storage_client,
            city_cat_config,
            study_area,
            n_flood_maps,
            m_rainfall,
            max_chunks,
        ):
            yield model_input, metadata

    # Create the dataset for this simulation
    prediction_dataset = tf.data.Dataset.from_generator(
        generator=generator,
        output_signature=(
            dict(
                geospatial=_geospatial_dataset_signature(),
                temporal=_temporal_dataset_signature(m_rainfall),
                spatiotemporal=_spatiotemporal_dataset_signature(n_flood_maps),
            ),
            dict(
                feature_chunk=tf.TensorSpec(shape=(), dtype=tf.string),
                rainfall=tf.TensorSpec(shape=(), dtype=tf.int32),
            ),
        ),
    )
    # If no batch specified, do not batch the dataset, which is required
    # for generating data for batch prediction in VertexAI.
    if batch_size:
        prediction_dataset = prediction_dataset.batch(batch_size)
    return prediction_dataset


def _generate_windows(
    model_input: model.FloodModel.Input, labels: tf.Tensor, n_flood_maps: int
) -> Iterator[Tuple[model.FloodModel.Input, tf.Tensor]]:
    """Generate inputs for a sliding time window of length n_flood_maps timesteps."""
    (T_max, H, W, *_) = labels.shape
    for t in range(T_max):
        window_input = model.FloodModel.Input(
            geospatial=model_input["geospatial"],
            temporal=_extract_temporal(t, n_flood_maps, model_input["temporal"]),
            spatiotemporal=_extract_spatiotemporal(t, n_flood_maps, labels),
        )
        yield window_input, labels[t]


def _extract_temporal(t: int, n: int, temporal: tf.Tensor) -> tf.Tensor:
    """Generate inputs for a sliding time window of length `n`."""
    (_, D) = temporal.shape
    zeros = tf.zeros(shape=(max(n - t, 0), D))
    data = temporal[max(t - n, 0) : t]
    return tf.concat([zeros, data], axis=0)


def _extract_spatiotemporal(t: int, n: int, labels: tf.Tensor) -> tf.Tensor:
    """Extracts spatiotemporal tensor from labeled data.

    Args:
      t: The current timestep.
      n: The window size.
      labels: The training labels.

    Returns:
      The slice labels[t-n: t] with zero padding so the output tensor is always
      of shape (n, H, W, 1).
    """
    (_, H, W, *_) = labels.shape
    zeros = tf.zeros(shape=(max(n - t, 0), H, W), dtype=tf.float32)
    data = labels[max(t - n, 0) : t]
    return tf.expand_dims(tf.concat([zeros, data], axis=0), axis=-1)


def _iter_model_inputs(
    firestore_client: firestore.Client,
    storage_client: storage.Client,
    sim_name: str,
    n_flood_maps: int,
    m_rainfall: int,
    max_chunks: int | None,
    dataset_split: str,
) -> Iterator[Tuple[model.FloodModel.Input, tf.Tensor]]:
    """Yields model inputs for each spatial chunk in the simulation."""
    temporal, _ = _generate_temporal_tensor(
        metastore.get_temporal_feature_metadata(firestore_client, sim_name),
        storage_client,
        sim_name,
        m_rainfall,
    )
    feature_label_gen = _iter_geo_feature_label_tensors(
        firestore_client, storage_client, sim_name, dataset_split
    )

    for i, (geospatial, labels) in enumerate(feature_label_gen):
        if max_chunks is not None and i >= max_chunks:
            return

        model_input = model.FloodModel.Input(
            temporal=temporal,
            geospatial=geospatial,
            spatiotemporal=tf.zeros(
                shape=(
                    n_flood_maps,
                    constants.MAP_HEIGHT,
                    constants.MAP_WIDTH,
                    1,
                )
            ),
        )
        yield model_input, labels


def _generate_temporal_tensor(
    temporal_metadata: dict[str, Any],
    storage_client: storage.Client,
    sim_name: str,
    m_rainfall: int,
) -> tuple[tf.Tensor, int]:
    """Creates a temporal tensor from the numpy array stored in GCS."""
    gcs_url = temporal_metadata["as_vector_gcs_uri"]
    logging.info("Retrieving temporal features from %s.", gcs_url)

    temporal_vector = downloader.download_as_tensor(storage_client, gcs_url)
    temporal_vector = tf.transpose(
        tf.tile(tf.reshape(temporal_vector, (1, len(temporal_vector))), [m_rainfall, 1])
    )
    return temporal_vector, temporal_metadata["rainfall_duration"]


def _iter_geo_feature_label_tensors(
    firestore_client: firestore.Client,
    storage_client: storage.Client,
    sim_name: str,
    dataset_split: str,
) -> Iterator[tuple[tf.Tensor, tf.Tensor]]:
    """Yields feature and label tensors from chunks stored in GCS."""
    feature_label_metadata = metastore.get_spatial_feature_and_label_chunk_metadata(
        firestore_client, sim_name, dataset_split
    )

    random.shuffle(feature_label_metadata)

    for feature_metadata, label_metadata in feature_label_metadata:
        feature_url = feature_metadata["feature_matrix_path"]
        label_url = label_metadata["gcs_uri"]

        logging.info(
            "Retrieving features from %s and labels from %s", feature_url, label_url
        )
        feature_tensor = _append_dem_sink(
            downloader.download_as_tensor(storage_client, feature_url)
        )
        label_tensor = downloader.download_as_tensor(storage_client, label_url)

        reshaped_label_tensor = tf.transpose(label_tensor, perm=[2, 0, 1])
        yield feature_tensor, reshaped_label_tensor


def _iter_model_inputs_for_prediction(
    firestore_client: firestore.Client,
    storage_client: storage.Client,
    city_cat_config: str,
    study_area_name: str,
    n_flood_maps: int,
    m_rainfall: int,
    max_chunks: int | None,
) -> Iterator[Tuple[model.FloodModel.Input, dict]]:
    """Yields model inputs for each spatial chunk in the simulation."""
    temporal, rainfall = _generate_temporal_tensor(
        metastore.get_temporal_feature_metadata_for_prediction(
            firestore_client, city_cat_config
        ),
        storage_client,
        city_cat_config,
        m_rainfall,
    )

    for feature_tensor, chunk_name in _iter_study_area_tensors(
        firestore_client, storage_client, study_area_name
    ):
        metadata = {"feature_chunk": chunk_name, "rainfall": rainfall}

        model_input = model.FloodModel.Input(
            temporal=temporal,
            geospatial=feature_tensor,
            spatiotemporal=tf.zeros(
                shape=(
                    n_flood_maps,
                    constants.MAP_HEIGHT,
                    constants.MAP_WIDTH,
                    1,
                )
            ),
        )
        yield model_input, metadata


def _iter_study_area_tensors(
    firestore_client: firestore.Client,
    storage_client: storage.Client,
    study_area_name: str,
) -> Iterator[Tuple[tf.Tensor, str]]:
    """Yields feature tensors from chunks stored in GCS."""
    all_feature_metadata = metastore.get_spatial_feature_chunk_metadata_for_prediction(
        firestore_client, study_area_name
    )

    random.shuffle(all_feature_metadata)

    for feature_metadata in all_feature_metadata:
        feature_url = feature_metadata["feature_matrix_path"]
        chunk_name = feature_url.split("/")[-1]

        logging.info("Retrieving features from %s ", feature_url)
        feature_tensor = _append_dem_sink(
            downloader.download_as_tensor(storage_client, feature_url)
        )
        yield feature_tensor, chunk_name


def _geospatial_dataset_signature() -> tf.TensorSpec:
    return tf.TensorSpec(
        shape=(
            constants.MAP_HEIGHT,
            constants.MAP_WIDTH,
            constants.GEO_FEATURES,
        ),
        dtype=tf.float32,
    )


def _temporal_dataset_signature(m_rainfall: int) -> tf.TensorSpec:
    return tf.TensorSpec(
        shape=(constants.MAX_RAINFALL_DURATION, m_rainfall),
        dtype=tf.float32,
    )


def _spatiotemporal_dataset_signature(n_flood_maps: int) -> tf.TensorSpec:
    return tf.TensorSpec(
        shape=(
            n_flood_maps,
            constants.MAP_HEIGHT,
            constants.MAP_WIDTH,
            1,
        ),
        dtype=tf.float32,
    )


def download_dataset(
    sim_names: list[str],
    output_path: pathlib.Path,
    firestore_client: firestore.Client | None = None,
    storage_client: storage.Client | None = None,
    dataset_splits: list[str] | None = None,
    include_labels: bool = True,
    rainfall_sim_name: str | None = None,
    allow_missing_sim: bool = False,
) -> None:
    """Download simulations from GCS to a local filecache.

    Args:
      sim_names: For training: simulation names like "City-Config/Rainfall_Data_22.txt".
                 For prediction: study area names like "Atlanta_Prediction".
      output_path: Directory where the cached files should be stored.
      firestore_client: Client used to query Firestore metadata.
      storage_client: Client used to download objects from GCS.
      dataset_splits: Dataset splits to download (train/val/test).
      include_labels: If False (prediction), download features only.
      rainfall_sim_name: Required when include_labels=False.
      allow_missing_sim: If T, sim_names that aren't found in Firestore (study areas).
    """
    firestore_client = firestore_client or firestore.Client()
    storage_client = storage_client or storage.Client()

    if include_labels:
        dataset_splits = dataset_splits or ["train"]
    else:
        dataset_splits = []  # Not needed for prediction

    for sim_name in sim_names:
        if include_labels:
            # TRAINING MODE
            sim_path = output_path / sim_name
            sim_path.mkdir(parents=True, exist_ok=True)

            # Download temporal vector
            try:
                temporal_meta = metastore.get_temporal_feature_metadata(
                    firestore_client, sim_name
                )
            except ValueError as e:
                if not allow_missing_sim:
                    raise ValueError(f"No such simulation {sim_name} found.") from e
                continue

            temporal_array = downloader.download_as_array(
                storage_client, temporal_meta["as_vector_gcs_uri"]
            )
            np.save(sim_path / TEMPORAL_FILENAME, temporal_array)

            # Download feature + label chunks
            for split in dataset_splits:
                feature_label_metadata = (
                    metastore.get_spatial_feature_and_label_chunk_metadata(
                        firestore_client, sim_name, split
                    )
                )
                features_dir = sim_path / split / FEATURE_DIRNAME
                labels_dir = sim_path / split / LABEL_DIRNAME
                features_dir.mkdir(parents=True, exist_ok=True)
                labels_dir.mkdir(parents=True, exist_ok=True)

                for feature_meta, label_meta in feature_label_metadata:
                    stem = f"{feature_meta['x_index']}_{feature_meta['y_index']}"
                    feature_arr = downloader.download_as_array(
                        storage_client, feature_meta["feature_matrix_path"]
                    )
                    label_arr = downloader.download_as_array(
                        storage_client, label_meta["gcs_uri"]
                    )
                    np.save(features_dir / f"{stem}.npy", feature_arr)
                    np.save(labels_dir / f"{stem}.npy", label_arr)

        else:
            # PREDICTION MODE
            if not rainfall_sim_name:
                raise ValueError("rainfall_sim_name must be provided for prediction")

            # Preserve `.txt` extension for rainfall sim
            rainfall_stem = pathlib.Path(rainfall_sim_name).name
            sim_path = output_path / sim_name / rainfall_stem
            sim_path.mkdir(parents=True, exist_ok=True)

            # Download temporal vector from rainfall sim
            temporal_meta = metastore.get_temporal_feature_metadata(
                firestore_client, rainfall_sim_name
            )
            temporal_array = downloader.download_as_array(
                storage_client, temporal_meta["as_vector_gcs_uri"]
            )
            np.save(sim_path / TEMPORAL_FILENAME, temporal_array)

            # Download features from study area
            features_dir = sim_path / FEATURE_DIRNAME
            features_dir.mkdir(parents=True, exist_ok=True)

            feature_metadata_list = (
                metastore.get_spatial_feature_chunk_metadata_for_prediction(
                    firestore_client, sim_name
                )
            )

            for feature_meta in feature_metadata_list:
                stem = (
                    f"{feature_meta['x_index']}_{feature_meta['y_index']}"
                    if "x_index" in feature_meta and "y_index" in feature_meta
                    else pathlib.PurePosixPath(feature_meta["feature_matrix_path"]).stem
                )
                feature_arr = downloader.download_as_array(
                    storage_client, feature_meta["feature_matrix_path"]
                )
                np.save(features_dir / f"{stem}.npy", feature_arr)


def _iter_model_inputs_cached(
    sim_dir: pathlib.Path,
    dataset_split: str,
    n_flood_maps: int,
    m_rainfall: int,
    max_chunks: int | None,
    include_labels: bool = True,
    shuffle: bool = True,
) -> Iterator[Tuple[model.FloodModel.Input, tf.Tensor | None, str]]:
    """Yields model inputs, optional labels, chunk name from arrays cached on disk."""
    temporal_path = sim_dir / TEMPORAL_FILENAME
    temporal_vec = np.load(temporal_path)
    temporal_tensor = tf.transpose(
        tf.tile(
            tf.reshape(tf.convert_to_tensor(temporal_vec, dtype=tf.float32), (1, -1)),
            [m_rainfall, 1],
        )
    )

    feature_dir = sim_dir / dataset_split / FEATURE_DIRNAME
    feature_files = {f.stem: f for f in feature_dir.glob("*.npy")}

    if include_labels:
        label_dir = sim_dir / dataset_split / LABEL_DIRNAME
        label_files = {f.stem: f for f in label_dir.glob("*.npy")}
        stems = sorted(set(feature_files) & set(label_files))
    else:
        stems = sorted(feature_files)

    if shuffle:
        random.shuffle(stems)

    for i, stem in enumerate(stems):
        if max_chunks is not None and i >= max_chunks:
            return

        geospatial = tf.convert_to_tensor(
            _load_geo_with_sink(feature_files[stem]), dtype=tf.float32
        )
        model_input = model.FloodModel.Input(
            temporal=temporal_tensor,
            geospatial=geospatial,
            spatiotemporal=tf.zeros(
                shape=(n_flood_maps, constants.MAP_HEIGHT, constants.MAP_WIDTH, 1),
                dtype=tf.float32,
            ),
        )

        if include_labels:
            label_arr = np.load(label_files[stem])
            label_tensor = tf.transpose(
                tf.convert_to_tensor(label_arr, dtype=tf.float32), perm=[2, 0, 1]
            )
            yield model_input, label_tensor, stem
        else:
            yield model_input, None, stem


def load_dataset_cached(
    filecache_dir: pathlib.Path,
    sim_names: list[str],
    dataset_split: str | None = "train",
    batch_size: int = 4,
    n_flood_maps: int = constants.N_FLOOD_MAPS,
    m_rainfall: int = constants.M_RAINFALL,
    max_chunks: int | None = None,
    shuffle: bool = True,
    include_labels: bool = True,
    rainfall_sim_name: str | None = None,
) -> tf.data.Dataset:
    """Loads data from local filecache for training or prediction.

    Always yields (model_input, label_tensor, metadata_dict).

    - Training mode (include_labels=True): real labels (T,H,W) and metadata.
    - Prediction mode (include_labels=False): dummy zero labels and metadata.
    """

    def generator():
        for sim_name in sim_names:
            if include_labels:
                # === TRAINING MODE ===
                sim_dir = filecache_dir / sim_name
                for model_input, labels, chunk_name in _iter_model_inputs_cached(
                    sim_dir=sim_dir,
                    dataset_split=dataset_split or "train",
                    n_flood_maps=n_flood_maps,
                    m_rainfall=m_rainfall,
                    max_chunks=max_chunks,
                    include_labels=True,
                    shuffle=shuffle,
                ):
                    metadata = {
                        "feature_chunk": tf.convert_to_tensor(
                            chunk_name, dtype=tf.string
                        ),
                        "rainfall": tf.convert_to_tensor(
                            labels.shape[0], dtype=tf.int32
                        ),
                    }
                    yield model_input, labels, metadata

            else:
                # === PREDICTION MODE ===
                if rainfall_sim_name is None:
                    raise ValueError("Missing rainfall_sim_name for prediction")

                sim_dir = (
                    filecache_dir / sim_name / pathlib.Path(rainfall_sim_name).name
                )

                temporal_path = sim_dir / TEMPORAL_FILENAME
                temporal_vec = np.load(temporal_path)
                rainfall = int(temporal_vec.shape[0])  # simple metadata

                temporal_tensor = tf.transpose(
                    tf.tile(
                        tf.reshape(
                            tf.convert_to_tensor(temporal_vec, dtype=tf.float32),
                            (1, -1),
                        ),
                        [m_rainfall, 1],
                    )
                )

                feature_dir = sim_dir / FEATURE_DIRNAME
                feature_files = sorted(feature_dir.glob("*.npy"))
                if shuffle:
                    random.shuffle(feature_files)

                for i, f in enumerate(feature_files):
                    if max_chunks is not None and i >= max_chunks:
                        return

                    geo = _load_geo_with_sink(f)
                    geospatial = tf.convert_to_tensor(geo, dtype=tf.float32)
                    model_input = model.FloodModel.Input(
                        temporal=temporal_tensor,
                        geospatial=geospatial,
                        spatiotemporal=tf.zeros(
                            shape=(
                                n_flood_maps,
                                constants.MAP_HEIGHT,
                                constants.MAP_WIDTH,
                                1,
                            ),
                            dtype=tf.float32,
                        ),
                    )

                    metadata = {
                        "feature_chunk": tf.convert_to_tensor(f.stem, dtype=tf.string),
                        "rainfall": tf.convert_to_tensor(rainfall, dtype=tf.int32),
                    }

                    # Dummy zero labels for consistency
                    dummy_label = tf.zeros(
                        (constants.MAP_HEIGHT, constants.MAP_WIDTH), dtype=tf.float32
                    )
                    yield model_input, dummy_label, metadata

    # === Dataset signature (updated to support sequence labels) ===
    if include_labels:
        label_signature = tf.TensorSpec(
            shape=(None, constants.MAP_HEIGHT, constants.MAP_WIDTH),
            dtype=tf.float32,
        )
    else:
        label_signature = tf.TensorSpec(
            shape=(constants.MAP_HEIGHT, constants.MAP_WIDTH),
            dtype=tf.float32,
        )

    output_signature = (
        dict(
            geospatial=_geospatial_dataset_signature(),
            temporal=_temporal_dataset_signature(m_rainfall),
            spatiotemporal=_spatiotemporal_dataset_signature(n_flood_maps),
        ),
        label_signature,
        dict(
            feature_chunk=tf.TensorSpec(shape=(), dtype=tf.string),
            rainfall=tf.TensorSpec(shape=(), dtype=tf.int32),
        ),
    )

    dataset = tf.data.Dataset.from_generator(
        generator=generator,
        output_signature=output_signature,
    )

    if batch_size:
        dataset = dataset.batch(batch_size)
    return dataset


def load_dataset_windowed_cached(
    filecache_dir: pathlib.Path,
    sim_names: list[str],
    dataset_split: str,
    batch_size: int = 4,
    n_flood_maps: int = constants.N_FLOOD_MAPS,
    m_rainfall: int = constants.M_RAINFALL,
    max_chunks: int | None = None,
    include_labels: bool = True,
    shuffle: bool = True,
) -> tf.data.Dataset:
    """Memory-efficient streaming dataset loader.

    Loads windowed flood simulations lazily from the local cache, one
    chunk at a time.
    Only keeps ~`batch_size` examples in memory at once.
    Shuffle happens at the (sim_name, chunk) key level before data loading.
    include_labels respected for training / prediction use cases.
    """

    def sample_generator():
        # Step 1. Gather all chunk keys (sim_dir, stem)
        all_keys = []
        for sim_name in sim_names:
            sim_dir = filecache_dir / sim_name
            feature_dir = sim_dir / dataset_split / FEATURE_DIRNAME
            label_dir = (
                sim_dir / dataset_split / LABEL_DIRNAME if include_labels else None
            )

            if not feature_dir.exists():
                continue

            feature_files = {f.stem: f for f in feature_dir.glob("*.npy")}
            if include_labels:
                if not label_dir or not label_dir.exists():
                    continue
                label_files = {f.stem: f for f in label_dir.glob("*.npy")}
                stems = sorted(set(feature_files) & set(label_files))
            else:
                stems = sorted(feature_files)

            if max_chunks is not None:
                stems = stems[:max_chunks]

            for stem in stems:
                all_keys.append((sim_dir, stem))

        # Step 2. Shuffle keys before loading data
        if shuffle:
            random.shuffle(all_keys)

        # Step 3. Iterate over shuffled keys lazily
        for sim_dir, stem in all_keys:
            temporal_path = sim_dir / TEMPORAL_FILENAME
            if not temporal_path.exists():
                continue

            temporal_vec = np.load(temporal_path)
            temporal_tensor = tf.transpose(
                tf.tile(
                    tf.reshape(
                        tf.convert_to_tensor(temporal_vec, dtype=tf.float32),
                        (1, -1),
                    ),
                    [m_rainfall, 1],
                )
            )

            feature_path = sim_dir / dataset_split / FEATURE_DIRNAME / f"{stem}.npy"
            if not feature_path.exists():
                continue

            geo = _load_geo_with_sink(feature_path)
            geospatial = tf.convert_to_tensor(geo, dtype=tf.float32)

            if include_labels:
                label_path = sim_dir / dataset_split / LABEL_DIRNAME / f"{stem}.npy"
                if not label_path.exists():
                    continue
                label_arr = np.load(label_path)
                labels = tf.transpose(
                    tf.convert_to_tensor(label_arr, dtype=tf.float32),
                    perm=[2, 0, 1],
                )
            else:
                labels = tf.zeros(
                    (constants.MAP_HEIGHT, constants.MAP_WIDTH),
                    dtype=tf.float32,
                )

            model_input = model.FloodModel.Input(
                temporal=temporal_tensor,
                geospatial=geospatial,
                spatiotemporal=tf.zeros(
                    shape=(n_flood_maps, constants.MAP_HEIGHT, constants.MAP_WIDTH, 1),
                    dtype=tf.float32,
                ),
            )

            for window_input, window_label in _generate_windows(
                model_input, labels, n_flood_maps
            ):
                yield window_input, window_label

    # Step 4. Wrap in tf.data.Dataset
    dataset = tf.data.Dataset.from_generator(
        generator=sample_generator,
        output_signature=(
            dict(
                geospatial=_geospatial_dataset_signature(),
                temporal=tf.TensorSpec(
                    shape=(n_flood_maps, m_rainfall), dtype=tf.float32
                ),
                spatiotemporal=tf.TensorSpec(
                    shape=(n_flood_maps, constants.MAP_HEIGHT, constants.MAP_WIDTH, 1),
                    dtype=tf.float32,
                ),
            ),
            tf.TensorSpec(
                shape=(constants.MAP_HEIGHT, constants.MAP_WIDTH),
                dtype=tf.float32,
            ),
        ),
    )

    # Step 6. Batch + Prefetch
    dataset = dataset.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)

    # Optionally: cache small metadata if you repeatedly iterate over the same dataset
    # dataset = dataset.cache()  # use only if memory allows
    return dataset


def _build_temporal_tensor_v2(temporal_vec: np.ndarray) -> tf.Tensor:
    """Build 6-channel temporal tensor from raw rainfall vector.

    Channels (all normalised to [0,1] where applicable):
      0: instantaneous rainfall rate
      1: cumulative rainfall (normalised by total) — key: tells model how much
         water has fallen so far, even when rate=0 at peak
      2: delta rate (rate change between timesteps — storm onset/recession signal)
      3: log1p(cumulative)      (log-scale memory)
      4: running maximum rate   (peak intensity seen so far)
      5: fractional time        (t / T_max)

    BACKTRACK: set temporal_feature_version=1 in load_dataset_windowed_patches
    to revert to the original identical-channel behaviour.
    """
    v = temporal_vec.astype(np.float32)
    T = len(v)
    cumsum = np.cumsum(v)
    total = cumsum[-1] if cumsum[-1] > 0 else 1.0
    running_max = np.maximum.accumulate(v)
    delta_rate = np.concatenate([[0.0], np.diff(v)])  # storm phase transitions
    feat = np.stack(
        [
            v,  # ch0: rate
            cumsum / total,  # ch1: normalised cumulative
            delta_rate,  # ch2: delta rate (replaces rate^2)
            np.log1p(cumsum),  # ch3: log cumulative
            running_max,  # ch4: running max
            np.arange(T, dtype=np.float32) / max(T - 1, 1),  # ch5: frac time
        ],
        axis=1,
    )  # (T, 6)
    return tf.constant(feat, dtype=tf.float32)


def load_dataset_windowed_patches(
    filecache_dir: pathlib.Path,
    sim_names: list[str],
    dataset_split: str,
    patch_size: int = 256,
    stride: int | None = None,
    batch_size: int = 4,
    n_flood_maps: int = constants.N_FLOOD_MAPS,
    m_rainfall: int = constants.M_RAINFALL,
    max_chunks: int | None = None,
    max_patches_per_chunk: int | None = None,
    min_flood_fraction: float = 0.01,
    min_max_depth: float = 0.1,
    min_label_max_depth: float = 0.01,
    n_future_steps: int = 1,
    include_labels: bool = True,
    shuffle: bool = True,
    dry_timestep_fraction: float = 0.0,
    temporal_feature_version: int = 1,
) -> tf.data.Dataset:
    """Patch-based dataset loader with sliding window and flood filtering.

    Instead of using full 1000x1000 maps, this extracts smaller patches using
    a sliding window. Only patches containing meaningful flood data are yielded,
    which focuses training on relevant areas and reduces memory usage.

    Args:
        filecache_dir: Path to local filecache.
        sim_names: List of simulation names.
        dataset_split: "train", "val", or "test".
        patch_size: Size of square patches to extract (e.g., 256 -> 256x256).
        stride: Sliding window stride. Defaults to patch_size (no overlap).
                Use stride < patch_size for overlapping patches.
        batch_size: Batch size for the dataset.
        n_flood_maps: Number of historical flood maps as input.
        m_rainfall: Number of temporal features.
        max_chunks: Max spatial chunks to use (None = all).
        max_patches_per_chunk: Max patches to extract per chunk (None = all valid).
                              Useful to balance dataset across chunks.
        min_flood_fraction: Minimum fraction of pixels that must be flooded
                           (across all timesteps) to include the patch.
        min_max_depth: Minimum max depth (m) in the patch to include it.
        min_label_max_depth: Minimum max depth (m) in the target label at
                            a specific timestep. Timesteps where no pixel
                            exceeds this are skipped (sparsity filtering).
        n_future_steps: Number of consecutive future timesteps to include as
                       labels. When > 1, labels have shape (K, H, W) enabling
                       autoregressive unrolling during training. Default 1
                       yields single-step labels of shape (H, W).
        include_labels: Whether to load labels (True for training).
        shuffle: Whether to shuffle patches.
        dry_timestep_fraction: Fraction of dry timesteps (label_max <
                               min_label_max_depth) to randomly include per
                               valid patch. 0.0 = skip all dry timesteps.
                               0.12 = include ~12% of dry timesteps, teaching
                               the model to predict zero where no flooding
                               has occurred yet.
        temporal_feature_version: Controls temporal channel encoding.
            1 (default, backward-compatible): all M channels = same rainfall
              scalar (original behaviour).
            2: 6 distinct channels per timestep giving the model richer
              temporal signal — [rate, cumulative_norm, rate_sq,
              log_cumulative, running_max, fractional_time].
              Directly fixes the "rain=0 at peak" blind-spot.

    Returns:
        tf.data.Dataset yielding (inputs, labels) tuples with patch-sized tensors.
        When n_future_steps=1, labels are (H, W) and temporal is (N, M).
        When n_future_steps>1, labels are (K, H, W) and temporal is (K, N, M),
        i.e. one temporal window per future prediction step.
    """
    if stride is None:
        stride = patch_size

    H, W = constants.MAP_HEIGHT, constants.MAP_WIDTH

    def _is_valid_patch(labels_patch: np.ndarray) -> bool:
        """Check if patch contains meaningful flood data."""
        # labels_patch shape: (T, patch_h, patch_w)
        max_depth = labels_patch.max()
        if max_depth < min_max_depth:
            return False

        # Fraction of pixels that flood at any timestep
        ever_flooded = (labels_patch > 0).any(axis=0)  # (patch_h, patch_w)
        flood_fraction = ever_flooded.mean()
        if flood_fraction < min_flood_fraction:
            return False

        return True

    def _extract_patch(arr: np.ndarray, y0: int, x0: int, is_3d: bool = False):
        """Extract a patch from array. Handles 2D (H,W,C) and 3D (T,H,W)."""
        if is_3d:
            return arr[:, y0 : y0 + patch_size, x0 : x0 + patch_size]
        else:
            return arr[y0 : y0 + patch_size, x0 : x0 + patch_size, :]

    def sample_generator():
        # Step 1. Gather all chunk keys
        all_keys = []
        for sim_name in sim_names:
            sim_dir = filecache_dir / sim_name
            feature_dir = sim_dir / dataset_split / FEATURE_DIRNAME
            label_dir = (
                sim_dir / dataset_split / LABEL_DIRNAME if include_labels else None
            )

            if not feature_dir.exists():
                continue

            feature_files = {f.stem: f for f in feature_dir.glob("*.npy")}
            if include_labels:
                if not label_dir or not label_dir.exists():
                    continue
                label_files = {f.stem: f for f in label_dir.glob("*.npy")}
                stems = sorted(set(feature_files) & set(label_files))
            else:
                stems = sorted(feature_files)

            if max_chunks is not None:
                stems = stems[:max_chunks]

            for stem in stems:
                all_keys.append((sim_dir, stem))

        # Step 2. Shuffle chunk keys
        if shuffle:
            random.shuffle(all_keys)

        # Step 3. Process each chunk and extract patches
        for sim_dir, stem in all_keys:
            temporal_path = sim_dir / TEMPORAL_FILENAME
            if not temporal_path.exists():
                continue

            temporal_vec = np.load(temporal_path)
            # BACKTRACK: set temporal_feature_version=1 to revert to original.
            if temporal_feature_version == 2:
                temporal_tensor = _build_temporal_tensor_v2(temporal_vec)
            else:
                # v1 (original): all M channels identical — backward compatible.
                temporal_tensor = tf.transpose(
                    tf.tile(
                        tf.reshape(
                            tf.convert_to_tensor(temporal_vec, dtype=tf.float32),
                            (1, -1),
                        ),
                        [m_rainfall, 1],
                    )
                )

            feature_path = sim_dir / dataset_split / FEATURE_DIRNAME / f"{stem}.npy"
            if not feature_path.exists():
                continue

            geospatial_full = _load_geo_with_sink(feature_path)  # (H, W, 10)

            if include_labels:
                label_path = sim_dir / dataset_split / LABEL_DIRNAME / f"{stem}.npy"
                if not label_path.exists():
                    continue
                label_arr = np.load(label_path)  # (H, W, T)
                labels_full = np.transpose(label_arr, (2, 0, 1))  # (T, H, W)
            else:
                labels_full = None

            # Step 4. Sliding window to find valid patches
            valid_patches = []
            for y0 in range(0, H - patch_size + 1, stride):
                for x0 in range(0, W - patch_size + 1, stride):
                    if include_labels:
                        y1, x1 = y0 + patch_size, x0 + patch_size
                        labels_patch = labels_full[:, y0:y1, x0:x1]
                        if _is_valid_patch(labels_patch):
                            valid_patches.append((y0, x0))

                    else:
                        # Without labels, include all patches
                        valid_patches.append((y0, x0))

            # Limit patches per chunk if specified
            exceeds_limit = (
                max_patches_per_chunk is not None
                and len(valid_patches) > max_patches_per_chunk
            )
            if exceeds_limit:
                if shuffle:
                    random.shuffle(valid_patches)
                valid_patches = valid_patches[:max_patches_per_chunk]

            # Step 5. Yield temporal windows for each valid patch
            for y0, x0 in valid_patches:

                geo_patch = _extract_patch(geospatial_full, y0, x0, is_3d=False)
                geo_tensor = tf.convert_to_tensor(geo_patch, dtype=tf.float32)

                if include_labels:
                    y1, x1 = y0 + patch_size, x0 + patch_size
                    labels_patch = labels_full[:, y0:y1, x0:x1]
                    labels_tensor = tf.convert_to_tensor(labels_patch, dtype=tf.float32)
                else:
                    labels_tensor = tf.zeros((patch_size, patch_size), dtype=tf.float32)

                # Generate temporal windows (same as _generate_windows but for patches)
                num_timesteps = labels_tensor.shape[0] if include_labels else 1
                # Need n_future_steps labels ahead, so last valid t is reduced
                last_t = num_timesteps - n_future_steps if include_labels else 1
                for t in range(last_t):
                    try:
                        if include_labels:
                            label_step = labels_tensor[t]  # (H, W) — current timestep
                            is_dry = (
                                float(label_step.numpy().max()) < min_label_max_depth
                            )
                            if is_dry:
                                if dry_timestep_fraction <= 0.0:
                                    continue
                                if random.random() >= dry_timestep_fraction:
                                    continue

                        if n_future_steps == 1:
                            window_temporal = _extract_temporal(
                                t, n_flood_maps, temporal_tensor
                            )
                            expected_temporal_shape = (n_flood_maps, m_rainfall)
                        else:
                            temporal_windows = [
                                _extract_temporal(t + k, n_flood_maps, temporal_tensor)
                                for k in range(n_future_steps)
                            ]
                            window_temporal = tf.stack(temporal_windows, axis=0)
                            expected_temporal_shape = (
                                n_future_steps,
                                n_flood_maps,
                                m_rainfall,
                            )
                        window_spatiotemporal = _extract_spatiotemporal_patch(
                            t, n_flood_maps, labels_tensor, patch_size
                        )
                        expected_spatiotemporal_shape = (
                            n_flood_maps,
                            patch_size,
                            patch_size,
                            1,
                        )
                        expected_geospatial_shape = (
                            patch_size,
                            patch_size,
                            constants.GEO_FEATURES,
                        )

                        # Defensive: a rare, not-yet-root-caused edge case can yield a
                        # malformed geospatial/temporal/spatiotemporal window, which
                        # otherwise crashes tf.data's generator validation mid-training.
                        # Skip the malformed sample instead of aborting the whole run.
                        if (
                            tuple(geo_tensor.shape) != expected_geospatial_shape
                            or tuple(window_temporal.shape) != expected_temporal_shape
                            or tuple(window_spatiotemporal.shape)
                            != expected_spatiotemporal_shape
                        ):
                            print(
                                f"WARNING: skipping malformed sample "
                                f"sim={sim_dir.name} stem={stem} t={t}: "
                                f"geospatial.shape={tuple(geo_tensor.shape)} "
                                f"(expected {expected_geospatial_shape}), "
                                f"temporal.shape={tuple(window_temporal.shape)} "
                                f"(expected {expected_temporal_shape}), "
                                "spatiotemporal.shape="
                                f"{tuple(window_spatiotemporal.shape)} "
                                f"(expected {expected_spatiotemporal_shape})",
                                flush=True,
                            )
                            continue

                        window_input = model.FloodModel.Input(
                            geospatial=geo_tensor,
                            temporal=window_temporal,
                            spatiotemporal=window_spatiotemporal,
                        )

                        if include_labels:
                            if n_future_steps == 1:
                                yield window_input, labels_tensor[t]
                            else:
                                yield window_input, labels_tensor[
                                    t : t + n_future_steps
                                ]
                        else:
                            empty_label = tf.zeros(
                                (patch_size, patch_size), dtype=tf.float32
                            )

                            yield window_input, empty_label
                    except Exception:
                        continue

    # Build dataset
    dataset = tf.data.Dataset.from_generator(
        generator=sample_generator,
        output_signature=(
            dict(
                geospatial=tf.TensorSpec(
                    shape=(patch_size, patch_size, constants.GEO_FEATURES),
                    dtype=tf.float32,
                ),
                temporal=tf.TensorSpec(
                    shape=(
                        (n_future_steps, n_flood_maps, m_rainfall)
                        if n_future_steps > 1
                        else (n_flood_maps, m_rainfall)
                    ),
                    dtype=tf.float32,
                ),
                spatiotemporal=tf.TensorSpec(
                    shape=(n_flood_maps, patch_size, patch_size, 1),
                    dtype=tf.float32,
                ),
            ),
            tf.TensorSpec(
                shape=(
                    (n_future_steps, patch_size, patch_size)
                    if n_future_steps > 1
                    else (patch_size, patch_size)
                ),
                dtype=tf.float32,
            ),
        ),
    )

    dataset = dataset.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)
    return dataset


def _extract_spatiotemporal_patch(
    t: int, n: int, labels: tf.Tensor, patch_size: int
) -> tf.Tensor:
    """Extract spatiotemporal tensor from patch labels.

    Same logic as _extract_spatiotemporal but for arbitrary patch sizes.
    """
    zeros = tf.zeros(shape=(max(n - t, 0), patch_size, patch_size), dtype=tf.float32)

    if len(labels.shape) == 3:  # (T, H, W)
        data = labels[max(t - n, 0) : t]
    else:  # (H, W) - single frame
        data = tf.zeros((0, patch_size, patch_size), dtype=tf.float32)

    return tf.expand_dims(tf.concat([zeros, data], axis=0), axis=-1)


if __name__ == "__main__":

    FILECACHE_DIR = pathlib.Path("/scratch/hw4402/climateiq_filecache_us")
    OUTPUT_DIR = pathlib.Path("/scratch/hw4402/climateiq_output")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_NAME = "09_23_VariedLength_6_steps_loss_no_peak"

    PATCH_SIZE = 256
    PATCH_STRIDE = 128
    BATCH_SIZE = 8  # reverted from 6 — batch 4 had 16x better MAE (0.012 vs 0.197)
    EPOCHS = 100  # ROUND 5 ABLATION — V3 loss only, validate before long run
    N_FLOOD_MAPS = 5
    M_RAINFALL = 6
    # 13 → 0 windows (last_t = T - n_future = 13 - 13 = 0); 12 gives last_t=1 per chunk
    N_FUTURE_STEPS = 6
    DEPTH_CAP = (
        4.0  # metres — raised from 2.5; covers Atlanta peak (~4.4m capped at 4m)
    )
    # Manhattan 5-7m ponding in closed canyons above this are outliers
    DRY_TIMESTEP_FRACTION = (
        0.12  # calibrated from prior best run to avoid dry-step dominance
    )

    old_sims = [
        # Atlanta (3 scenarios)
        "Atlanta-Atlanta_config/Rainfall_Data_1.txt",
        "Atlanta-Atlanta_config/Rainfall_Data_2.txt",
        "Atlanta-Atlanta_config/Rainfall_Data_5.txt",
        # Phoenix SM (4 scenarios)
        "Phoenix_SM-PHX_SM/Rainfall_Data_1.txt",
        "Phoenix_SM-PHX_SM/Rainfall_Data_5.txt",
        "Phoenix_SM-PHX_SM/Rainfall_Data_15.txt",
        "Phoenix_SM-PHX_SM/Rainfall_Data_16.txt",
        # Manhattan (8 scenarios; 7 and 15 reserved for test)
        "Manhattan-Manhattan_config/Rainfall_Data_1.txt",
        "Manhattan-Manhattan_config/Rainfall_Data_2.txt",
        "Manhattan-Manhattan_config/Rainfall_Data_5.txt",
        "Manhattan-Manhattan_config/Rainfall_Data_6.txt",
        "Manhattan-Manhattan_config/Rainfall_Data_10.txt",
        "Manhattan-Manhattan_config/Rainfall_Data_13.txt",
        "Manhattan-Manhattan_config/Rainfall_Data_16.txt",
        "Manhattan-Manhattan_config/Rainfall_Data_19.txt",
        # Phoenix PV (2 scenarios)
        "Phoenix_PV-PHX_PV/Rainfall_Data_1.txt",
        "Phoenix_PV-PHX_PV/Rainfall_Data_5.txt",
    ]

    # ── New cities (never seen by model) ─────────────────────────────────
    new_sims = [
        # Denton TX (13 timesteps, 1 chunk each)
        "Denton_TX-Denton_config/Rainfall_Data_1.txt",
        "Denton_TX-Denton_config/Rainfall_Data_2.txt",
        "Denton_TX-Denton_config/Rainfall_Data_5.txt",
        # Lafayette LA (13 timesteps, 1 chunk each)
        "Lafayette_LA-Lafayette_config/Rainfall_Data_1.txt",
        "Lafayette_LA-Lafayette_config/Rainfall_Data_2.txt",
        "Lafayette_LA-Lafayette_config/Rainfall_Data_5.txt",
        # Boise ID (13 timesteps, 1 chunk each)
        "Boise_ID-Boise_config/Rainfall_Data_1.txt",
        "Boise_ID-Boise_config/Rainfall_Data_2.txt",
        "Boise_ID-Boise_config/Rainfall_Data_5.txt",
        # Navarre FL (13 timesteps, 1-2 chunks each)
        "Navarre_FL-Navarre_config/Rainfall_Data_1.txt",
        "Navarre_FL-Navarre_config/Rainfall_Data_2.txt",
        "Navarre_FL-Navarre_config/Rainfall_Data_5.txt",
        # New Orleans
        "New_Orleans-New_Orleans_config/Rainfall_Data_1.txt",
        "New_Orleans-New_Orleans_config/Rainfall_Data_2.txt",
        "New_Orleans-New_Orleans_config/Rainfall_Data_5.txt",
    ]

    # BASELINE TRAINING: Only old cities for clean comparison
    # Filter to only existing sims
    old_sims = [s for s in old_sims if (FILECACHE_DIR / s).exists()]
    new_sims = [s for s in new_sims if (FILECACHE_DIR / s).exists()]
    sim_names = old_sims + new_sims  # All cities — learning new flow channels
    # print(
    #     f"BASELINE TRAINING: {len(sim_names)} old city simulations "
    #     f"(batch_size={BATCH_SIZE})"
    # )
    # for s in sim_names:
    #     print(f"  {s}")

    split = "train"

    ds = load_dataset_windowed_patches(
        filecache_dir=FILECACHE_DIR,
        sim_names=sim_names,
        dataset_split="train",
        patch_size=PATCH_SIZE,
        stride=PATCH_STRIDE,
        batch_size=BATCH_SIZE,
        n_flood_maps=N_FLOOD_MAPS,
        m_rainfall=M_RAINFALL,
        max_patches_per_chunk=None,
        min_flood_fraction=0.12,  # ≥1% flooded pixels — excludes all-dry patches
        min_max_depth=0.05,  # lowered from 0.1 — include early onset patches
        min_label_max_depth=0.001,  # lowered from 0.01 — include very early flood onset
        n_future_steps=N_FUTURE_STEPS,
        dry_timestep_fraction=DRY_TIMESTEP_FRACTION if split == "train" else 0.0,
        shuffle=True,
        temporal_feature_version=2,
    )

    i = 0
    print("start")
    for d in ds:
        print("printing the sample: ", i)

        geo = d[0]["geospatial"]
        temp = d[0]["temporal"]
        spatemp = d[0]["spatiotemporal"]
        print("geofeature shape is:", geo.shape)
        print("temporal feature shape is:", temp.shape)
        print("spatiotemporal feature shape is:", spatemp.shape)
        i += 1
