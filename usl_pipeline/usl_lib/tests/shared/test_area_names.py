import pytest

from usl_lib.shared import area_names


def test_canonical_area_name():
    assert (
        area_names.canonical_area_name("usa", "mo", "Kansas City")
        == "USA_MO_KansasCity"
    )


def test_canonical_area_name_custom():
    assert (
        area_names.canonical_area_name("USA", "NY", "Manhattan", custom=True)
        == "USA_NY_Manhattan_custom"
    )


def test_canonical_area_name_rejects_bad_state():
    with pytest.raises(ValueError):
        area_names.canonical_area_name("USA", "NewYork", "Manhattan", custom=True)


@pytest.mark.parametrize(
    "name, canonical, custom",
    [
        ("USA_NY_NewYork", True, False),
        ("USA_NY_Manhattan_custom", True, True),
        ("USA_NY_ManhattanCustom", True, False),
        ("USA_NY_Manhattan_other", False, False),
        ("USA_NY_Manhattan_custom_custom", False, False),
        ("Manhattan_custom", False, False),
    ],
)
def test_area_name_patterns(name, canonical, custom):
    assert area_names.is_canonical_area_name(name) is canonical
    assert area_names.is_custom_area_name(name) is custom
