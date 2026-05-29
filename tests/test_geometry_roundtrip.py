"""Round-trip invariant tests for the geometry Transform.

Authored to demonstrate test writing: for any source position/rotation, mapping
a point beam->global->beam (and global->beam->global) must recover the original
point to within floating point tolerance.
"""
import numpy as np
import pytest

from conehead.geometry import Transform


# A sweep of gantry (ry) and collimator (rz) angles in radians, plus a few
# non-trivial source offsets.
ANGLES = [0.0, np.pi / 6, np.pi / 4, np.pi / 2, np.pi, 3 * np.pi / 2]
OFFSETS = [
    np.array([0.0, 0.0, 0.0]),
    np.array([3.0, -2.0, 5.0]),
    np.array([-10.0, 7.5, 0.25]),
]


@pytest.mark.parametrize("ry", ANGLES)
@pytest.mark.parametrize("rz", ANGLES)
@pytest.mark.parametrize("offset", OFFSETS)
def test_beam_global_beam_roundtrip(ry, rz, offset):
    t = Transform(offset, np.array([0.0, ry, rz]))
    beam = np.array([1.0, -2.0, 3.0])
    recovered = t.global_to_beam(t.beam_to_global(beam))
    np.testing.assert_allclose(recovered, beam, atol=1e-9)


@pytest.mark.parametrize("ry", ANGLES)
@pytest.mark.parametrize("rz", ANGLES)
@pytest.mark.parametrize("offset", OFFSETS)
def test_global_beam_global_roundtrip(ry, rz, offset):
    t = Transform(offset, np.array([0.0, ry, rz]))
    glob = np.array([4.0, 5.0, -6.0])
    recovered = t.beam_to_global(t.global_to_beam(glob))
    np.testing.assert_allclose(recovered, glob, atol=1e-9)


def test_rotation_matrices_are_orthonormal():
    """Rotation matrices must preserve length (det == 1, R^T == R^-1)."""
    t = Transform(np.zeros(3), np.array([0.0, 0.7, -1.3]))
    for R in (t.rot_y_matrix, t.rot_z_matrix):
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)
