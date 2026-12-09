import numpy
from shapely import geometry

from usl_lib.shared import geo_data
from usl_lib.transformers import raster_transformers


def test_fill_in_soil_classes_missing_values_from_nearest_polygons_happy_path():
    header = geo_data.ElevationHeader(
        col_count=4,
        row_count=2,
        x_ll_corner=0.0,
        y_ll_corner=0.0,
        cell_size=1.0,
        nodata_value=0.0,
    )

    green_areas = numpy.array(
        [
            [0, 1, 1, 0],
            [0, 0, 1, 1],
        ]
    )
    soil_classes = numpy.array(
        [
            [0, 0, 5, 4],
            [3, 0, 1, 0],
        ]
    )
    soil_classes_polygon_masks = [
        (geometry.Polygon([(4, 0), (5, 0), (5, 1), (4, 1), (4, 0)]), 1),  # row:col=1:4
        (geometry.Polygon([(1, 2), (2, 2), (2, 3), (1, 3), (1, 2)]), 2),  # row:col=-1:1
        (geometry.Polygon([(4, 2), (5, 2), (5, 3), (4, 3), (4, 2)]), 3),  # row:col=-1:4
    ]

    corrections = (
        raster_transformers.fill_in_soil_classes_missing_values_from_nearest_polygons(
            header, green_areas, soil_classes, soil_classes_polygon_masks
        )
    )
    assert corrections == [
        (geometry.Polygon([(1, 1), (2, 1), (2, 2), (1, 2), (1, 1)]), 2),  # row:col=0:1
        (geometry.Polygon([(3, 0), (4, 0), (4, 1), (3, 1), (3, 0)]), 1),  # row:col=1:3
    ]


def test_fill_in_soil_classes_missing_values_from_nearest_polygons_no_neighbors():
    header = geo_data.ElevationHeader(
        col_count=1,
        row_count=1,
        x_ll_corner=0.0,
        y_ll_corner=0.0,
        cell_size=1.0,
        nodata_value=0.0,
    )

    corrections = (
        raster_transformers.fill_in_soil_classes_missing_values_from_nearest_polygons(
            header, numpy.array([[1]]), numpy.array([[0]]), []
        )
    )
    assert corrections == []


def test_fill_in_soil_classes_missing_values_from_nearest_polygons_neighbor_over():
    header = geo_data.ElevationHeader(
        col_count=1,
        row_count=1,
        x_ll_corner=0.0,
        y_ll_corner=0.0,
        cell_size=1.0,
        nodata_value=0.0,
    )
    polygon = geometry.Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
    corrections = (
        raster_transformers.fill_in_soil_classes_missing_values_from_nearest_polygons(
            header, numpy.array([[1]]), numpy.array([[0]]), [(polygon, 9)]
        )
    )
    assert corrections == [(polygon, 9)]


def test_fill_in_soil_classes_missing_values_from_nearest_polygons_tie_breaking():
    header = geo_data.ElevationHeader(
        col_count=3,
        row_count=1,
        x_ll_corner=0.0,
        y_ll_corner=0.0,
        cell_size=1.0,
        nodata_value=0.0,
    )
    green_areas = numpy.array([[1, 1, 1]])
    soil_classes = numpy.array([[0, 0, 0]])
    # Cell (0,0) center (0.5,0.5) is covered by both poly 0 and poly 1 (distance 0 tie).
    # Cell (0,1) center (1.5,0.5) is equidistant (0.5) from poly 0/1 on the left and
    # poly 2 on the right (distance > 0 tie).
    # Cell (0,2) center (2.5,0.5) is covered by poly 2.
    soil_classes_polygon_masks = [
        (geometry.Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]), 7),
        (geometry.Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]), 8),
        (geometry.Polygon([(2, 0), (3, 0), (3, 1), (2, 1), (2, 0)]), 9),
    ]

    corrections = (
        raster_transformers.fill_in_soil_classes_missing_values_from_nearest_polygons(
            header, green_areas, soil_classes, soil_classes_polygon_masks
        )
    )
    assert [soil_class for _, soil_class in corrections] == [7, 7, 9]


def test_fill_in_soil_classes_missing_values_from_nearest_polygons_polygon_with_hole():
    header = geo_data.ElevationHeader(
        col_count=5,
        row_count=5,
        x_ll_corner=0.0,
        y_ll_corner=0.0,
        cell_size=1.0,
        nodata_value=0.0,
    )
    # Outer ring covers [0,5]x[0,5] with a 3x3 hole [1,4]x[1,4]; island at [2,3]x[2,3]
    # is shifted right to [3,4]x[2,3] so cell (2,1) center (1.5,2.5) is 0.5 from the
    # hole boundary (class 4) and 1.5 from the island (class 8), while cell (2,2)
    # center (2.5,2.5) is 0.5 from the island (class 8) and 1.5 from the hole boundary.
    outer_with_hole = geometry.Polygon(
        [(0, 0), (5, 0), (5, 5), (0, 5), (0, 0)],
        [[(1, 1), (4, 1), (4, 4), (1, 4), (1, 1)]],
    )
    island = geometry.Polygon([(3, 2), (4, 2), (4, 3), (3, 3), (3, 2)])

    green_areas = numpy.zeros((5, 5), dtype=int)
    green_areas[2, 1] = 1
    green_areas[2, 2] = 1
    soil_classes = numpy.zeros((5, 5), dtype=int)

    corrections = (
        raster_transformers.fill_in_soil_classes_missing_values_from_nearest_polygons(
            header,
            green_areas,
            soil_classes,
            [(outer_with_hole, 4), (island, 8)],
        )
    )
    assert corrections == [
        (geometry.Polygon([(1, 2), (2, 2), (2, 3), (1, 3), (1, 2)]), 4),
        (geometry.Polygon([(2, 2), (3, 2), (3, 3), (2, 3), (2, 2)]), 8),
    ]


def test_fill_in_soil_classes_missing_values_from_nearest_polygons_non_convex():
    header = geo_data.ElevationHeader(
        col_count=4,
        row_count=3,
        x_ll_corner=0.0,
        y_ll_corner=0.0,
        cell_size=1.0,
        nodata_value=0.0,
    )
    # C-shaped polygon wraps around [1,4]x[1,2] so its bounding box covers cell (1,2),
    # while a small polygon at [3,4]x[1,2] is closer (distance 0.5 vs 1.0) to (1,2).
    c_shape = geometry.Polygon(
        [
            (0, 0),
            (4, 0),
            (4, 0.5),
            (0.5, 0.5),
            (0.5, 2.5),
            (4, 2.5),
            (4, 3),
            (0, 3),
            (0, 0),
        ]
    )
    inner_right = geometry.Polygon([(3, 1), (4, 1), (4, 2), (3, 2), (3, 1)])

    green_areas = numpy.zeros((3, 4), dtype=int)
    green_areas[1, 1] = 1  # center (1.5, 1.5): dist 1.0 to c_shape, 1.5 to inner_right
    green_areas[1, 2] = 1  # center (2.5, 1.5): dist 1.0 to c_shape, 0.5 to inner_right
    soil_classes = numpy.zeros((3, 4), dtype=int)

    corrections = (
        raster_transformers.fill_in_soil_classes_missing_values_from_nearest_polygons(
            header,
            green_areas,
            soil_classes,
            [(c_shape, 2), (inner_right, 5)],
        )
    )
    assert [soil_class for _, soil_class in corrections] == [2, 5]


def test_fill_in_soil_classes_missing_values_from_nearest_polygons_empty_and_none():
    header = geo_data.ElevationHeader(
        col_count=2,
        row_count=1,
        x_ll_corner=0.0,
        y_ll_corner=0.0,
        cell_size=1.0,
        nodata_value=0.0,
    )
    valid_poly = geometry.Polygon([(1, 0), (2, 0), (2, 1), (1, 1), (1, 0)])

    # No missing cells -> empty result.
    assert (
        raster_transformers.fill_in_soil_classes_missing_values_from_nearest_polygons(
            header, numpy.array([[1, 1]]), numpy.array([[3, 3]]), [(valid_poly, 3)]
        )
        == []
    )
    # Only empty polygons -> empty result.
    assert (
        raster_transformers.fill_in_soil_classes_missing_values_from_nearest_polygons(
            header,
            numpy.array([[1, 0]]),
            numpy.array([[0, 0]]),
            [(geometry.Polygon(), 3)],
        )
        == []
    )
    # Empty polygon mixed with a valid polygon -> valid polygon is selected.
    corrections = (
        raster_transformers.fill_in_soil_classes_missing_values_from_nearest_polygons(
            header,
            numpy.array([[1, 0]]),
            numpy.array([[0, 0]]),
            [(geometry.Polygon(), 1), (valid_poly, 6)],
        )
    )
    assert corrections == [
        (geometry.Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]), 6)
    ]
