import geopandas as gpd
import pytest
from shapely import geometry

import main as add_area_main
from add_area import preprocess_h3cells

_UTM_18N = "EPSG:32618"
_X, _Y = 585000.0, 4510000.0


def _square(x, y, size, z=None):
    corners = [(x, y), (x + size, y), (x + size, y + size), (x, y + size)]
    if z is not None:
        corners = [(cx, cy, z) for cx, cy in corners]
    return geometry.Polygon(corners)


def _write(tmp_path, geometries, crs=_UTM_18N, name="boundary.geojson", **columns):
    path = tmp_path / name
    gpd.GeoDataFrame(columns, geometry=geometries, crs=crs).to_file(path)
    return path


def test_load_boundary_file_dissolves_and_reprojects(tmp_path):
    path = _write(
        tmp_path,
        [
            _square(_X, _Y, 1000),
            _square(_X + 500, _Y, 1000),
            _square(_X, _Y + 5000, 1000),
        ],
        label=["a", "b", "c"],
    )

    boundary = preprocess_h3cells.load_boundary_file(path)

    assert len(boundary) == 1
    assert boundary.crs.to_string() == "EPSG:4326"
    assert list(boundary.columns) == ["name", "geometry"]
    assert boundary["name"].iloc[0] == "boundary"
    assert boundary.geometry.iloc[0].geom_type == "MultiPolygon"
    assert len(boundary.geometry.iloc[0].geoms) == 2
    area = boundary.to_crs(_UTM_18N).geometry.area.iloc[0]
    assert area == pytest.approx(2_500_000, rel=1e-3)


def test_load_boundary_file_drops_z_and_non_polygons(tmp_path):
    path = _write(
        tmp_path,
        [_square(_X, _Y, 1000, z=12.0), geometry.Point(_X - 9000, _Y - 9000)],
        name="boundary.gpkg",
    )

    boundary = preprocess_h3cells.load_boundary_file(path)

    assert boundary.geometry.iloc[0].geom_type == "Polygon"
    assert not boundary.geometry.iloc[0].has_z
    assert boundary.to_crs(_UTM_18N).geometry.area.iloc[0] == pytest.approx(
        1_000_000, rel=1e-3
    )


def test_load_boundary_file_rejects_file_without_polygons(tmp_path):
    path = _write(tmp_path, [geometry.Point(_X, _Y)])

    with pytest.raises(ValueError, match="no polygons"):
        preprocess_h3cells.load_boundary_file(path)


def test_load_boundary_file_rejects_empty_file(tmp_path):
    path = _write(tmp_path, [])

    with pytest.raises(ValueError, match="no features"):
        preprocess_h3cells.load_boundary_file(path)


def test_load_boundary_file_rejects_missing_crs(tmp_path):
    path = _write(tmp_path, [_square(_X, _Y, 1000)], crs=None, name="boundary.shp")

    with pytest.raises(ValueError, match="no defined CRS"):
        preprocess_h3cells.load_boundary_file(path)


def _parse(*argv):
    return add_area_main._get_args_parser().parse_args(argv)


def test_add_area_dry_run_names_custom_boundary(tmp_path):
    path = _write(tmp_path, [_square(_X, _Y, 1000)])

    name = add_area_main.add_area(
        _parse(
            "--boundary-file",
            str(path),
            "--country-iso",
            "USA",
            "--state",
            "NY",
            "--city",
            "Manhattan",
            "--dry-run",
        )
    )

    assert name == "USA_NY_Manhattan_custom"


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--city", "Manhattan"], "--country is required"),
        (
            ["--city", "Manhattan", "--boundary-file", "b.geojson", "--state", "NY"],
            "needs --country-iso",
        ),
        (
            ["--city", "Manhattan", "--boundary-file", "b.geojson"],
            "needs --country-iso and --state",
        ),
        (
            [
                "--city",
                "Manhattan",
                "--boundary-file",
                "b.geojson",
                "--country-iso",
                "USA",
                "--state",
                "NY",
                "--area-name",
                "Manhattan",
            ],
            "--area-name cannot be combined",
        ),
    ],
)
def test_add_area_rejects_bad_identity_args(argv, message):
    with pytest.raises(ValueError, match=message):
        add_area_main.add_area(_parse(*argv, "--dry-run"))
