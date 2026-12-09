import logging
from typing import Dict, Iterator, Tuple

import numpy
import numpy.typing as npt
import shapely
from shapely import geometry

from usl_lib.shared import geo_data


def _iter_boundary_rings(
    geom: geometry.base.BaseGeometry,
) -> Iterator[geometry.LinearRing]:
    """Yields exterior and interior boundary rings from a polygon geometry."""
    if geom.is_empty:
        return
    if isinstance(geom, geometry.Polygon):
        yield geom.exterior
        yield from geom.interiors
    elif hasattr(geom, "geoms"):
        for sub_geom in geom.geoms:
            yield from _iter_boundary_rings(sub_geom)


def _build_boundary_segments(
    polygons: list[geometry.Polygon],
) -> Tuple[npt.NDArray[numpy.object_], npt.NDArray[numpy.intp]]:
    """Splits polygon boundary rings into 2-point segments with source polygon indices.

    Indexing individual segments rather than whole polygons prevents a single
    high-vertex polygon from dominating STRtree nearest-neighbor queries.
    """
    seg_coords_list: list[npt.NDArray[numpy.float64]] = []
    seg_poly_idx_list: list[npt.NDArray[numpy.intp]] = []
    for poly_idx, poly in enumerate(polygons):
        for ring in _iter_boundary_rings(poly):
            coords = numpy.asarray(ring.coords, dtype=numpy.float64)[:, :2]
            if len(coords) >= 2:
                segs = numpy.stack([coords[:-1], coords[1:]], axis=1)
                seg_coords_list.append(segs)
                seg_poly_idx_list.append(
                    numpy.full(len(segs), poly_idx, dtype=numpy.intp)
                )

    if not seg_coords_list:
        return numpy.empty(0, dtype=object), numpy.empty(0, dtype=numpy.intp)

    seg_geoms = shapely.linestrings(numpy.concatenate(seg_coords_list, axis=0))
    seg_poly_idx = numpy.concatenate(seg_poly_idx_list, axis=0)
    return seg_geoms, seg_poly_idx


def _assign_lowest_index(
    target: npt.NDArray[numpy.intp],
    point_indices: npt.NDArray[numpy.intp],
    poly_indices: npt.NDArray[numpy.intp],
) -> None:
    """Assigns the smallest matching polygon index to each matched point.

    Preserves tie-breaking parity with ``Series.idxmin()`` when multiple polygons
    are equidistant from a cell center.
    """
    order = numpy.lexsort((poly_indices, point_indices))
    sorted_points = point_indices[order]
    sorted_polys = poly_indices[order]
    first_mask = numpy.empty(len(sorted_points), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = sorted_points[1:] != sorted_points[:-1]
    target[sorted_points[first_mask]] = sorted_polys[first_mask]


def find_nearest_soil_classes_for_missing_cells(
    elevation_header: geo_data.ElevationHeader,
    green_areas_raster: npt.NDArray[numpy.int_],
    soil_classes_raster: npt.NDArray[numpy.int_],
    soil_classes_polygon_masks: list[Tuple[geometry.Polygon, int]],
) -> Tuple[
    npt.NDArray[numpy.intp],
    npt.NDArray[numpy.intp],
    npt.NDArray[numpy.int_],
]:
    """Finds nearest-neighbor soil classes for green-area cells missing soil data.

    Args:
        elevation_header: Elevation header providing coordinate system and the study
            area region.
        green_areas_raster: Raster with 0/1 masks indicating the presence of green area
            for each raster cell.
        soil_classes_raster: Raster with integer soil classes assigned to each raster
            cell (0 means missing soil class).
        soil_classes_polygon_masks: List of tuples containing polygons with associated
            soil classes.

    Returns:
        Tuple of 1D arrays ``(rows, cols, soil_classes)`` for cells with present green
        area and missing soil class that matched a neighbor polygon.
    """
    empty_idx = numpy.empty(0, dtype=numpy.intp)
    empty_classes = numpy.empty(0, dtype=int)
    if not soil_classes_polygon_masks:
        return empty_idx, empty_idx, empty_classes

    logging.info("Doing gap-filling for raster cells with missing soil classes...")

    masks = numpy.asarray(
        [polygon_mask[1] for polygon_mask in soil_classes_polygon_masks], dtype=int
    )
    polygons = [polygon_mask[0] for polygon_mask in soil_classes_polygon_masks]

    # Checking stats:
    for mask_value in set(masks.tolist()):
        cell_count = int(
            numpy.count_nonzero(
                (green_areas_raster == 1) & (soil_classes_raster == mask_value)
            )
        )
        logging.info(
            "  - Stats: %s green area cells for soil class [%s] were detected",
            cell_count,
            mask_value,
        )

    # The following condition is an indicator that green area is present (value 1) but
    # soil class is missing (value 0).
    missing_soil_classes = (green_areas_raster == 1) & (soil_classes_raster == 0)
    missing_rows, missing_cols = numpy.where(missing_soil_classes)
    logging.info("  - %s missing soil class cells were detected...", len(missing_rows))
    if len(missing_rows) == 0:
        logging.info("  - 0 missing cells were filled in")
        logging.info("  - filled-in cell counts by soil-class values: %s", {})
        return empty_idx, empty_idx, empty_classes

    # Prepare coordinates from upper-left corner of the study area.
    cell_size = elevation_header.cell_size
    min_x = elevation_header.x_ll_corner
    max_y = elevation_header.y_ll_corner + elevation_header.row_count * cell_size

    x1 = min_x + missing_cols * cell_size
    x2 = x1 + cell_size
    y2 = max_y - missing_rows * cell_size
    y1 = y2 - cell_size
    cell_points = shapely.points((x1 + x2) / 2, (y1 + y2) / 2)

    nearest_polygon_indices = numpy.full(len(cell_points), -1, dtype=numpy.intp)

    # First resolve cells intersecting any polygon (exact distance 0). Indexing the
    # points and querying with the polygons lets GEOS prepare the (few, potentially
    # high-vertex) polygons instead of preparing every point.
    point_tree = shapely.STRtree(cell_points)
    hit_poly_idx, hit_point_idx = point_tree.query(polygons, predicate="intersects")
    if hit_point_idx.size > 0:
        _assign_lowest_index(nearest_polygon_indices, hit_point_idx, hit_poly_idx)

    # For cells strictly outside every polygon, Euclidean distance to a polygon equals
    # distance to its boundary segments (exterior and interior rings).
    outside_idx = numpy.where(nearest_polygon_indices == -1)[0]
    if outside_idx.size > 0:
        seg_geoms, seg_poly_idx = _build_boundary_segments(polygons)
        if seg_geoms.size > 0:
            segment_tree = shapely.STRtree(seg_geoms)
            q_point_idx, q_seg_idx = segment_tree.query_nearest(
                cell_points[outside_idx], all_matches=True
            )
            if q_point_idx.size > 0:
                _assign_lowest_index(
                    nearest_polygon_indices,
                    outside_idx[q_point_idx],
                    seg_poly_idx[q_seg_idx],
                )

    valid = nearest_polygon_indices >= 0
    filled_rows = missing_rows[valid]
    filled_cols = missing_cols[valid]
    filled_classes = masks[nearest_polygon_indices[valid]]

    unique_classes, counts = numpy.unique(filled_classes, return_counts=True)
    added_soil_class_counts: Dict[int, int] = {
        int(soil_class): int(count) for soil_class, count in zip(unique_classes, counts)
    }
    logging.info("  - %s missing cells were filled in", len(filled_rows))
    logging.info(
        "  - filled-in cell counts by soil-class values: %s", added_soil_class_counts
    )
    return filled_rows, filled_cols, filled_classes


def fill_in_soil_classes_missing_values_from_nearest_polygons(
    elevation_header: geo_data.ElevationHeader,
    green_areas_raster: npt.NDArray[numpy.int_],
    soil_classes_raster: npt.NDArray[numpy.int_],
    soil_classes_polygon_masks: list[Tuple[geometry.Polygon, int]],
) -> list[Tuple[geometry.Polygon, int]]:
    """Generates 1-cell polygons with nearest-neighbor soil classes for missing cells.

    Args:
        elevation_header: Elevation header providing coordinate system and the study
            area region.
        green_areas_raster: Raster with 0/1 masks indicating the presence of green area
            for each raster cell.
        soil_classes_raster: Raster with integer soil classes assigned to each raster
            cell (0 means missing soil class).
        soil_classes_polygon_masks: List of tuples containing polygons with associated
            soil classes.

    Returns:
        The list of tuples containing polygons with associated soil classes for the
        cells in a raster with present green area but missing soil class.
    """
    filled_rows, filled_cols, filled_classes = (
        find_nearest_soil_classes_for_missing_cells(
            elevation_header,
            green_areas_raster,
            soil_classes_raster,
            soil_classes_polygon_masks,
        )
    )
    if filled_rows.size == 0:
        return []

    cell_size = elevation_header.cell_size
    min_x = elevation_header.x_ll_corner
    max_y = elevation_header.y_ll_corner + elevation_header.row_count * cell_size

    x1 = min_x + filled_cols * cell_size
    x2 = x1 + cell_size
    y2 = max_y - filled_rows * cell_size
    y1 = y2 - cell_size

    coords = numpy.empty((filled_rows.size, 5, 2), dtype=numpy.float64)
    coords[:, 0, 0] = x1
    coords[:, 0, 1] = y1
    coords[:, 1, 0] = x2
    coords[:, 1, 1] = y1
    coords[:, 2, 0] = x2
    coords[:, 2, 1] = y2
    coords[:, 3, 0] = x1
    coords[:, 3, 1] = y2
    coords[:, 4, 0] = x1
    coords[:, 4, 1] = y1

    cell_polygons = shapely.polygons(coords)
    return list(zip(cell_polygons.tolist(), filled_classes.tolist()))
