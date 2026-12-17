"""City settings derived from the predictions bucket path."""

import logging
import os
import re

from usl_lib.shared import area_names

from postprocessing.gcs_io import _download_directory_from_gcs

# These are constant across all cities — no config file needed.
SCENARIO_MAPPING = {
    "Rainfall_Data_1.txt": "flood_depth_1y",
    "Rainfall_Data_2.txt": "flood_depth_5y",
    "Rainfall_Data_3.txt": "flood_depth_10y",
    "Rainfall_Data_4.txt": "flood_depth_25y",
    "Rainfall_Data_5.txt": "flood_depth_50y",
    "Rainfall_Data_6.txt": "flood_depth_100y",
    "Rainfall_Data_7.txt": "flood_depth_200y",
    "Rainfall_Data_8.txt": "flood_depth_500y",
    "Rainfall_Data_9.txt": "flood_depth_1000y",
}


VALUE_COLS = list(SCENARIO_MAPPING.values())


H3_HEX_RESOLUTIONS = [6, 7, 8, 9, 10, 11, 12]


ADMIN_BOUNDARY_FILES = {
    "level_6": "counties.parquet",
    "level_8": "places.parquet",
    "level_10": "tracts.parquet",
}


FILTER_THRESHOLD = 0.001


EXPECTED_SCENARIO_COUNT = 9

# Census codes of the states in area names.
STATE_FIPS = {
    "AL": "01",
    "AK": "02",
    "AZ": "04",
    "AR": "05",
    "CA": "06",
    "CO": "08",
    "CT": "09",
    "DE": "10",
    "DC": "11",
    "FL": "12",
    "GA": "13",
    "HI": "15",
    "ID": "16",
    "IL": "17",
    "IN": "18",
    "IA": "19",
    "KS": "20",
    "KY": "21",
    "LA": "22",
    "ME": "23",
    "MD": "24",
    "MA": "25",
    "MI": "26",
    "MN": "27",
    "MS": "28",
    "MO": "29",
    "MT": "30",
    "NE": "31",
    "NV": "32",
    "NH": "33",
    "NJ": "34",
    "NM": "35",
    "NY": "36",
    "NC": "37",
    "ND": "38",
    "OH": "39",
    "OK": "40",
    "OR": "41",
    "PA": "42",
    "RI": "44",
    "SC": "45",
    "SD": "46",
    "TN": "47",
    "TX": "48",
    "UT": "49",
    "VT": "50",
    "VA": "51",
    "WA": "53",
    "WV": "54",
    "WI": "55",
    "WY": "56",
    "PR": "72",
}

# Names used for these cities before areas were named <ISO3>_<STATE>_<City>.
# A run under the area name replaces the results stored under them.
LEGACY_CITY_NAMES = {
    "USA_AZ_Phoenix": ("Phoenix", "PHX"),
    "USA_CA_LosAngeles": ("Los Angeles", "LosAngeles"),
    "USA_CA_SanDiego": ("San Diego", "SanDiego"),
    "USA_FL_Miami": ("Miami",),
    "USA_GA_Atlanta": ("Atlanta",),
    "USA_IL_Chicago": ("Chicago",),
    "USA_LA_NewOrleans": ("New Orleans", "NewOrleans"),
    "USA_NY_NewYork": ("NYC",),
    "USA_NY_NewYorkCity": ("NYC",),
    "USA_PA_Philadelphia": ("Philadelphia",),
    "USA_PA_Pittsburgh": ("Pittsburgh",),
    "USA_TX_SanAntonio": ("San Antonio", "SanAntonio"),
}


def _stored_names(city_name):
    """Returns every name city_name's results may be stored under."""
    return [city_name, *LEGACY_CITY_NAMES.get(city_name, ())]


def _parse_city_folder(city_folder):
    """Derive city name and config prefix from folder name.

    Pattern: '{CityName}_Predictions' or '{CityName}_Prediction'
    e.g. 'NYC_Predictions' -> city_name='NYC', config_prefix='NYC'
         'Chicago_Predictions' -> city_name='Chicago', config_prefix='Chicago'
    """
    m = re.match(r"^(.+?)_Predictions?(?:_.*)?$", city_folder)
    if m:
        city_name = m.group(1)
    else:
        city_name = city_folder
    config_prefix = city_name
    mosaic_filename = f"{city_folder}_mosaic_peak_wgs84.tif"
    return city_name, config_prefix, mosaic_filename


def _build_city_config(city_name, city_folder, predictions_bucket):
    """Build a city config dict from just the folder name — no YAML needed."""
    config_prefix = city_name
    mosaic_filename = f"{city_folder}_mosaic_peak_wgs84.tif"
    return {
        "name": city_name,
        "predictions": {
            "bucket": predictions_bucket,
            "city_folder": city_folder,
            "config_prefix": config_prefix,
            "mosaic_filename": mosaic_filename,
        },
    }


def _pick_place(places, city_name, bbox_geom):
    """Returns the place city_name refers to, out of those touching bbox_geom.

    That is the place in the same state with the same name, or if there is none (a
    custom area, or an abbreviation such as NYC), the one covering most of bbox_geom.
    """
    if area_names.is_canonical_area_name(city_name):
        area = city_name.removesuffix(area_names.CUSTOM_SUFFIX)
        _, state, city_name = area.split("_")
        in_state = places["STATEFP"] == STATE_FIPS.get(state)
        if in_state.any():
            places = places[in_state]
    wanted = area_names.pascal_case_city(city_name).casefold()
    named = places["NAME"].map(
        lambda name: area_names.pascal_case_city(name).casefold() == wanted
    )
    if named.any():
        places = places[named]
    overlaps = [geom.intersection(bbox_geom).area for geom in places.geometry]
    return places.iloc[overlaps.index(max(overlaps))]


def _derive_admin_fields(city_config, tiff_bbox, admin_boundaries):
    """Derive state_fips, county_geoids, and place fields from the TIF bbox.

    Uses spatial intersection against the Census parquet files so no
    per-city config is needed.
    """
    import geopandas as gpd
    from shapely.geometry import box

    if tiff_bbox is None:
        logging.warning("No tiff_bbox — skipping admin field derivation")
        return city_config

    bbox_geom = box(*tiff_bbox)

    counties_path = admin_boundaries.get("level_6")
    if counties_path and os.path.exists(counties_path):
        counties = gpd.read_parquet(counties_path)
        counties = counties.to_crs("EPSG:4326")
        hits = counties[counties.intersects(bbox_geom)]
        if not hits.empty:
            state_fips = hits["STATEFP"].mode().iloc[0]
            county_geoids = sorted(hits["GEOID"].unique().tolist())
            city_config["state_fips"] = state_fips
            city_config["county_geoids"] = county_geoids
            logging.info(
                "Derived state_fips=%s, county_geoids=%s", state_fips, county_geoids
            )

    places_path = admin_boundaries.get("level_8")
    if places_path and os.path.exists(places_path):
        places = gpd.read_parquet(places_path)
        places = places.to_crs("EPSG:4326")
        hits = places[places.intersects(bbox_geom)]
        if not hits.empty:
            place = _pick_place(hits, city_config["name"], bbox_geom)
            city_config["place_name"] = place["NAME"]
            city_config["place_geoid"] = place["GEOID"]
            if "STATEFP" in place.index:
                city_config["state_fips"] = place["STATEFP"]
                logging.info(
                    "Derived state_fips=%s from place %s",
                    place["STATEFP"],
                    place["NAME"],
                )
            logging.info("Derived place_name=%s", city_config["place_name"])

    return city_config


def _build_pipeline_config(work_dir, pipeline_bucket, cities):
    """Build the full pipeline config dict without any YAML file."""
    data_dir = os.path.join(work_dir, "data")
    _download_directory_from_gcs(pipeline_bucket, "admin_boundaries/", data_dir)

    return {
        "output_dir": os.path.join(work_dir, "output"),
        "h3_col": "cell_code",
        "value_cols": VALUE_COLS,
        "filter_threshold": FILTER_THRESHOLD,
        "h3_hex_resolutions": H3_HEX_RESOLUTIONS,
        "scenario_mapping": SCENARIO_MAPPING,
        "admin_boundaries": {
            "level_6": os.path.join(data_dir, ADMIN_BOUNDARY_FILES["level_6"]),
            "level_8": os.path.join(data_dir, ADMIN_BOUNDARY_FILES["level_8"]),
            "level_10": os.path.join(data_dir, ADMIN_BOUNDARY_FILES["level_10"]),
        },
        "cities": cities,
    }
