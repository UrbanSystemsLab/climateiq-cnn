import gzip
import json

import mapbox_vector_tile
from pmtiles import reader as pmtiles_reader
import pytest

from postprocessing import pmtiles_build


def test_start_runs_the_build_in_a_new_process(tmp_path):
    out_path = tmp_path / "out.pmtiles"
    layer = pmtiles_build.LayerSource("layer", 0, 1, str(tmp_path / "missing.geojson"))

    process = pmtiles_build.start(str(out_path), "name", "description", [layer])

    assert process.wait(timeout=60) == 0
    assert not out_path.exists()


@pytest.mark.parametrize(
    "id_property, depth", [("cell_code", 0.0617), ("boundary_id", 0.0617108415423205)]
)
def test_only_h3_depths_are_rounded(tmp_path, id_property, depth):
    ring = [[-121.76, 36.91], [-121.75, 36.91], [-121.75, 36.92], [-121.76, 36.91]]
    properties = {
        id_property: "a",
        "city": "b",
        "flood_depth_1y": 0.0617108415423205,
        "flood_depth_5y": None,
    }
    feature = {
        "type": "Feature",
        "properties": properties,
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }
    path = tmp_path / "in.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
    out_path = tmp_path / "out.pmtiles"
    layer = pmtiles_build.LayerSource("layer", 6, 6, str(path))

    assert pmtiles_build.build(str(out_path), "name", "description", [layer])

    with open(out_path, "rb") as f:
        ((_, data),) = pmtiles_reader.all_tiles(pmtiles_reader.MmapSource(f))
    (tile_feature,) = mapbox_vector_tile.decode(gzip.decompress(data))["layer"][
        "features"
    ]
    assert tile_feature["properties"] == {
        id_property: "a",
        "city": "b",
        "flood_depth_1y": pytest.approx(depth, abs=1e-8),
    }
