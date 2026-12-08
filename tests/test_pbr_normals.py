import numpy as np
import pytest

from mesh2gaussian.pbr_bundle import _repair_corner_normals


def test_corner_repair_keeps_custom_normals_and_uses_polygon():
    corners = np.array([[[1., 0., 0.], [0., 0., 0.], [0., 1., 0.]]])
    original = corners.copy()
    # A degenerate tessellated triangle can belong to a valid polygon.
    triangles = np.zeros((1, 3, 3))
    result, count = _repair_corner_normals(corners, np.array([[0., 0., 2.]]),
                                         triangles, 1., "test")
    np.testing.assert_array_equal(result[0], [[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    np.testing.assert_array_equal(corners, original)
    assert count == 1


@pytest.mark.parametrize("orientation", [1., -1.])
def test_geometric_fallback_preserves_reflected_shading_orientation(orientation):
    corners = np.array([[[np.nan, 0., 0.], [0., np.inf, 0.], [0., 0., 0.]]])
    triangle = np.array([[[0., 0., 0.], [2., 0., 0.], [0., 3., 0.]]])
    result, count = _repair_corner_normals(corners, np.zeros((1, 3)), triangle,
                                         orientation, "test")
    np.testing.assert_array_equal(result, [[[0, 0, orientation]]*3])
    assert count == 3


def test_valid_normals_are_bitwise_unchanged():
    rng = np.random.default_rng(3)
    corners = rng.normal(size=(8, 3, 3))
    corners /= np.linalg.norm(corners, axis=2, keepdims=True)
    result, count = _repair_corner_normals(corners, np.zeros((8, 3)),
                                         np.zeros((8, 3, 3)), 1., "test")
    assert result.tobytes() == corners.tobytes()
    assert count == 0


def test_undefined_degenerate_face_is_rejected():
    with pytest.raises(ValueError, match="Cannot recover.*degenerate face: broken"):
        _repair_corner_normals(np.zeros((1, 3, 3)), np.zeros((1, 3)),
                               np.zeros((1, 3, 3)), 1., "broken")
