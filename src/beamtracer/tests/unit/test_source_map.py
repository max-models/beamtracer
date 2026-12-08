"""The source map: the state of every aperture of a grid."""

import astropy.units as u
import numpy as np
import pytest
import xarray as xr

from beamtracer.apertures import (
    SourceMap,
    gaussian_humps,
    linear_profile,
    parabolic_profile,
)
from beamtracer.beamline import ApertureGrid

PITCH = (0.02, 0.022)


def grid() -> ApertureGrid:
    return ApertureGrid.regular(5, 14, PITCH)


def test_a_uniform_map_gives_equal_states():
    source = SourceMap({"current_density": 300.0, "electron_ratio": 0.5}, cell=PITCH)
    states = source.states(grid())
    assert set(states) == {"current_density", "electron_ratio"}
    assert np.allclose(states["current_density"], 300.0)
    assert np.allclose(states["electron_ratio"], 0.5)
    assert source.state(grid(), 3) == {"current_density": 300.0, "electron_ratio": 0.5}


def test_the_cell_average_of_a_linear_field_is_its_centre_value():
    tilt = linear_profile(300.0, slope=(100.0, -2000.0), centre=(0.01, 0.0))
    g = grid()
    for cell in (None, PITCH):
        states = SourceMap({"j": tilt}, cell=cell, samples=3).states(g)["j"]
        assert np.allclose(states, tilt(*g.centres), rtol=1e-13)
    # a quadratic one is not: the average exceeds the centre by its curvature
    bowl = parabolic_profile(1.0, (0.1, 0.1), drop=1.0)
    centre = SourceMap({"j": bowl}).states(g)["j"]
    averaged = SourceMap({"j": bowl}, cell=PITCH, samples=50).states(g)["j"]
    exact = -(PITCH[0] ** 2 + PITCH[1] ** 2) / 12 / 0.1**2
    assert np.allclose(averaged - centre, exact, rtol=1e-3)


def test_the_currents_add_up_to_the_open_area_integral():
    tilt = linear_profile(300.0, slope=(0.0, 1500.0))
    g = grid()
    area = np.pi * 7e-3**2
    current = SourceMap({"current_density": tilt}, cell=PITCH).current(g, area)
    # symmetric layout: the tilt cancels, the total is the mean density over the open area
    assert current.sum() == pytest.approx(300.0 * area * len(g), rel=1e-12)
    rows = current.reshape(5, 14)
    assert np.all(np.diff(rows[:, 0]) > 0.0)  # rising with z
    in_cm2 = SourceMap({"current_density": tilt}, cell=PITCH).current(
        g, area * 1e4 * u.cm**2
    )
    assert np.allclose(in_cm2, current)
    with pytest.raises(KeyError, match="no field"):
        SourceMap({"j": 1.0}).current(g, area)


def test_gridded_profiles_and_humps():
    g = grid()
    humps = gaussian_humps(
        200.0,
        centres=[(-0.08, 0.0), (0.08, 0.0)],
        amplitudes=[100.0, 50.0],
        widths=0.05,
    )
    y = np.linspace(-0.2, 0.2, 81)
    z = np.linspace(-0.1, 0.1, 41)
    table = xr.DataArray(
        humps(y[:, None], z[None, :]), dims=("y", "z"), coords={"y": y, "z": z}
    )
    exact = SourceMap({"j": humps}).states(g)["j"]
    gridded = SourceMap({"j": table}).states(g)["j"]
    assert np.allclose(gridded, exact, rtol=2e-3)
    assert exact.max() < 300.0 and exact.min() > 200.0
    data = SourceMap({"j": humps}).to_dataset(g)
    assert data["j"].dims == ("aperture",)
    assert np.allclose(data["y"], g.centres[0])
    with pytest.raises(ValueError, match="outside"):
        SourceMap({"j": table.sel(y=slice(0.0, None))}).states(g)
    with pytest.raises(ValueError, match="dims y and z"):
        SourceMap({"j": table.rename(z="x")}).states(g)


def test_refused_maps():
    with pytest.raises(ValueError, match="at least one"):
        SourceMap({})
    with pytest.raises(ValueError, match="positive sides"):
        SourceMap({"j": 1.0}, cell=(0.0, 0.02))
    with pytest.raises(ValueError, match="samples"):
        SourceMap({"j": 1.0}, samples=0)
    cell_mm = SourceMap({"j": 1.0}, cell=("20 mm", "22 mm"))
    assert cell_mm._cell == pytest.approx(PITCH)
