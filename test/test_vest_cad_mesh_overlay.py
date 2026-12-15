"""Synthetic camera overlay for the VEST CAD mesh study."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from vaft.process.machine_mesh import SurfaceMesh
from vaft.validation.studies.vest_cad_mesh_1100.validate_mesh import _save_camera_overlay


def test_cad_mesh_overlay_projects_visible_pixels_and_saves_headlessly(tmp_path, monkeypatch):
    image = np.arange(48, dtype=np.uint8).reshape(6, 8)
    vertices = np.array([
        [0, 0, 1], [7, 5, 1], [2, 3, -1],
        [8, 1, 1], [4, 6, 1], [-1, 4, 1],
        [5, 2, 1], [1, -1, 1], [9, 0, 1],
    ], dtype=float)
    mesh = SurfaceMesh(
        vertices / 100, [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 1, 6]], [0, 0, 1, 2],
        ("assembly/MIDDLE SHIELD#1", "CF12/plate", "unrelated"),
    )

    class Projection:
        def project(self, xyz_cm):
            return xyz_cm[:, :2], xyz_cm[:, 2] > 0

    savefig = Figure.savefig

    def check_and_save(figure, path, **kwargs):
        ax, = figure.axes
        frame, = ax.images
        np.testing.assert_array_equal(frame.get_array(), image)
        assert frame.origin == "upper" and frame.get_cmap().name == "gray"
        assert frame.get_clim() == (0, np.percentile(image, 99.5))
        assert ax.get_xlim() == (0, 8) and ax.get_ylim() == (6, 0)
        assert ax.get_title() == "VEST CAD mesh through the shot-42 pose (no occlusion)"
        shield, flange = ax.collections
        for points, label, colour, pixels in (
            (shield, "MIDDLE SHIELD", "cyan", [[0, 0], [7, 5]]),
            (flange, "CF12", "magenta", [[5, 2]]),
        ):
            assert points.get_label() == label
            np.testing.assert_allclose(points.get_offsets(), pixels)
            np.testing.assert_allclose(points.get_facecolors()[0], mpl.colors.to_rgba(colour, 0.4))
        savefig(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_and_save)
    backend, figures = mpl.get_backend(), plt.get_fignums()
    path = _save_camera_overlay(mesh, image, Projection(), 42, tmp_path)
    assert path == tmp_path / "cad_mesh_on_42.png"
    assert plt.imread(path).shape[:2] == (765, 630)
    assert mpl.get_backend() == backend
    assert plt.get_fignums() == figures
