"""The whole grid assembled from the models of one aperture."""

from __future__ import annotations

import time

import numpy as np
import pytest
import xarray as xr
from scipy import constants

from beamtracer.apertures import BeamletLibrary, SourceMap, linear_profile
from beamtracer.assembly import GridBeam, whole_grid
from beamtracer.beamline import (
    ApertureGrid,
    Markers,
    beamlet_markers_3d,
    gaussian_beam,
)
from beamtracer.neighbours import NeighbourKernel
from beamtracer.solver.tracer import PlaneHits
from beamtracer.steering import SteeringResponse

PITCH = 4e-3
AREA = 1e-6  # m^2, the emitting area of an aperture
SPEED = 4e5


def library(num: int = 200) -> BeamletLibrary:
    """Gaussian beamlets whose power and divergence grow with the current density."""

    def beamlet(state):
        j = state["current_density"]
        return gaussian_beam(
            num, power=0.1 * j, speed=SPEED, width=0.5e-3,
            divergence=1e-3 * (1.0 + j / 100.0), state="-", seed=int(j),
        )  # fmt: skip

    return BeamletLibrary.build({"current_density": [50.0, 100.0, 150.0]}, beamlet)


def kernel() -> NeighbourKernel:
    """Nearest neighbours push by 0.5 rad/A outwards, a closed site pulls by 20 urad."""
    offsets = np.array([[1, -1, 0, 0], [0, 0, 1, -1]])
    kick, missing = np.zeros((4, 4)), np.zeros((4, 4))
    kick[1], kick[3] = 0.5 * offsets
    kick[0], kick[2] = 1e-3 * offsets  # m/A
    missing[1], missing[3] = -2e-5 * offsets  # rad per closed site
    return NeighbourKernel((PITCH, PITCH), offsets, kick, missing)


def response() -> SteeringResponse:
    """An offset turns the beamlet towards it, a little in the other direction too."""
    first = np.array(
        [[0.5, 0.0], [-50.0, 3.0], [0.0, 0.5], [2.0, -40.0]]
    )  # (y, y', z, z') per (offset_y, offset_z)
    zero = np.zeros(4)
    return SteeringResponse(
        ("offset_y", "offset_z", "field"),
        np.full(3, 1e-4),
        zero,
        np.ones(4),
        np.hstack([first, [[0.0], [0.01], [0.0], [0.0]]]),
        np.zeros((4, 3)),
        np.zeros((4, 3)),
        1e-4,
    )


EVEN = SourceMap({"current_density": 100.0})
TILTED = SourceMap(
    {"current_density": linear_profile(100.0, (0.0, 4e3))}  # +-32 A/m^2 over 5 rows
)


def layout(**kwargs) -> ApertureGrid:
    return ApertureGrid.regular(5, 14, (PITCH, PITCH), **kwargs)


def test_an_even_source_without_kicks_is_the_copied_grid():
    lib, grid = library(), layout(focal_length=(2.0, 3.0))
    beam = whole_grid(grid, EVEN, lib, AREA)
    copied = grid.markers(lib.beamlet({"current_density": 100.0}))
    whole = beam.markers()
    assert np.array_equal(whole.position, copied.position)
    assert np.array_equal(whole.velocity, copied.velocity)
    assert np.array_equal(whole.power, copied.power)
    assert np.array_equal(whole.beamlet, copied.beamlet)
    assert beam.data.sizes == {"aperture": 70, "cause": 0, "component": 4}
    assert np.allclose(beam.data["current"], 100.0 * AREA)
    assert np.allclose(beam.data["aim_y"], grid.slopes[0])


def test_power_is_the_library_s_for_every_aperture():
    lib = library()
    beam = whole_grid(layout(), TILTED, lib, AREA, kernel(), response(), {"field": 1.0})
    j = beam.data["current_density"].values
    assert j.min() < 80.0 and j.max() > 120.0  # the source is tilted
    # the library's power grows as 0.1 j: the interpolation keeps it
    assert np.allclose(beam.data["power"], 0.1 * j)
    assert beam.markers().total_power == pytest.approx(float(beam.data["power"].sum()))
    per = np.bincount(beam.markers().beamlet, beam.markers().power, minlength=70)
    assert np.allclose(per, beam.data["power"])
    # the divergence follows the state, the kicks change no shape
    assert np.allclose(beam.data["divergence_y"], 1e-3 * (1 + j / 100), rtol=0.1)
    assert np.allclose(beam.data["current"], j * AREA)


def test_the_kicks_by_cause_aim_the_beamlets():
    lib, grid, k = library(), layout(focal_length=(2.0, 2.0)), kernel()
    beam = whole_grid(grid, TILTED, lib, AREA, k, response(), {"field": 2.0})
    kick = beam.data["kick"]
    assert list(kick.cause.values) == ["neighbours", "plate", "field"]
    currents = beam.data["current"].values
    assert np.allclose(kick.sel(cause="neighbours").T, k.kicks(grid, currents).T)
    assert np.allclose(kick.sel(cause="plate").T, k.edge_kicks(grid).T)
    assert np.allclose(kick.sel(cause="field", component="y_slope"), 0.02)
    total = kick.sum("cause")
    # the aim is the layout's plus the slope kicks, though the beamlets moved
    assert np.allclose(
        beam.data["aim_y"], grid.slopes[0] + total.sel(component="y_slope")
    )
    assert np.allclose(
        beam.data["aim_z"], grid.slopes[1] + total.sel(component="z_slope")
    )
    assert np.allclose(beam.grid.centres[0], grid.centres[0] + total.sel(component="y"))
    # the interior of an even row is pushed alike from both sides; the edges outwards
    corner = int(np.argmin(grid.centres[0] + grid.centres[1]))
    assert kick.sel(cause="neighbours", component="y_slope")[corner] < 0.0
    assert kick.sel(cause="plate", component="y_slope")[corner] < 0.0


def test_the_cancelling_offsets_bring_the_edges_back_to_the_interior_s_aim():
    lib, grid, steer = library(), layout(), response()
    beam = whole_grid(grid, EVEN, lib, AREA, kernel(), steer)
    slopes = beam.data["kick"].sum("cause").sel(component=["y_slope", "z_slope"])
    assert np.abs(slopes).max() > 1e-5  # the edges are turned
    offsets = beam.cancelling_offsets(steer)
    assert set(offsets) == {"offset_y", "offset_z"}
    fixed = whole_grid(grid, EVEN, lib, AREA, kernel(), steer, offsets)
    total = fixed.data["kick"].sum("cause")
    assert np.allclose(total.sel(component=["y_slope", "z_slope"]), 0.0, atol=1e-18)
    assert np.allclose(fixed.data["aim_y"], grid.slopes[0], atol=1e-18)
    assert np.allclose(fixed.data["aim_z"], grid.slopes[1], atol=1e-18)
    # the interior needs no offset; the offsets of a corner point inwards in y
    centre = int(np.argmin(np.hypot(*grid.centres)))
    corner = int(np.argmin(grid.centres[0] + grid.centres[1]))
    assert abs(offsets["offset_y"][centre]) < abs(offsets["offset_y"][corner])
    # with offsets already applied they are found again, not added twice
    again = fixed.cancelling_offsets(steer)
    assert np.allclose(again["offset_y"], offsets["offset_y"])


def test_groups_do_not_push_each_other():
    lib, k = library(), kernel()
    first = ApertureGrid.regular(3, 3, (PITCH, PITCH))
    second = ApertureGrid(first.centres + np.array([[0.1], [0.0]]))
    both = ApertureGrid(np.hstack([first.centres, second.centres]))
    labels = [0] * 9 + [1] * 9
    beam = whole_grid(both, TILTED, lib, AREA, k, groups=labels)
    alone = whole_grid(first, TILTED, lib, AREA, k)
    assert np.allclose(beam.data["kick"][:, :, :9], alone.data["kick"])
    assert list(beam.data["group"].values) == labels


def test_a_dataset_of_the_whole_grid_and_its_errors():
    lib, grid = library(), layout()
    beam = whole_grid(grid, EVEN, lib, AREA, kernel())
    assert isinstance(beam, GridBeam)
    assert beam.data["power"].attrs["units"] == "W"
    with pytest.raises(KeyError, match="no field"):
        whole_grid(grid, SourceMap({"ratio": 1.0, "current_density": 1.0}),
                   BeamletLibrary({"ratio2": [1.0]}, [lib.beamlets[0]]), AREA)  # fmt: skip
    with pytest.raises(ValueError, match="one label"):
        whole_grid(grid, EVEN, lib, AREA, groups=[0, 1])
    with pytest.raises(ValueError, match="steering response"):
        whole_grid(grid, EVEN, lib, AREA, perturbations={"offset_y": 1e-4})
    with pytest.raises(KeyError, match="no response"):
        whole_grid(grid, EVEN, lib, AREA, response=response(), perturbations={"x": 1.0})
    with pytest.raises(ValueError, match="in y and in z"):
        beam.cancelling_offsets(response(), names=("offset_y",))
    with pytest.raises(KeyError, match="no response"):
        beam.cancelling_offsets(response(), names=("offset_y", "tilt"))
    with pytest.raises(ValueError, match="apart"):
        beam.cancelling_offsets(response(), names=("offset_y", "offset_y"))


def power_library(axis: str, values: list[float]) -> BeamletLibrary:
    """Electrons put 2 mW per unit of the axis on the grid and half of it on the plate."""

    def beamlet(state):
        beam = gaussian_beam(
            50, power=1.0, speed=SPEED, width=0.5e-3, divergence=1e-3, state="-", seed=1,
        )  # fmt: skip
        return beam, {"grid": 2e-3 * state[axis], "plate": 1e-3 * state[axis]}

    return BeamletLibrary.build({axis: values}, beamlet)


def test_the_electrons_power_of_every_aperture(tmp_path):
    lib, grid = power_library("current_density", [50.0, 100.0, 150.0]), layout()
    power = whole_grid(grid, EVEN, lib, AREA).data["electrode_power"]
    assert power.dims == ("aperture", "electrode") and power.attrs["units"] == "W"
    single = lib.electrode_power({"current_density": 100.0})
    for name in ("grid", "plate"):
        total = float(power.sel(electrode=name).sum())
        assert total == pytest.approx(len(grid) * single[name], rel=1e-13)
    tilted = whole_grid(grid, TILTED, lib, AREA, kernel()).data
    density = tilted["current_density"].values
    assert np.ptp(density) > 50.0
    assert np.allclose(
        tilted["electrode_power"].sel(electrode="grid"), 2e-3 * density, rtol=1e-12
    )
    # a library without electrodes
    bare = whole_grid(grid, EVEN, library(), AREA, kernel()).data
    assert "electrode_power" not in bare and "electrode" not in bare.dims
    # both kinds are written and read back
    for name, data in (("tilted", tilted), ("bare", bare)):
        path = tmp_path / f"{name}.nc"
        data.to_netcdf(path, engine="scipy")
        with xr.open_dataset(path, engine="scipy") as stored:
            xr.testing.assert_equal(stored.load(), data)


def test_an_aperture_that_is_switched_off_puts_no_electrons_on_the_grids():
    """A library over the electron ratio alone does not know the current."""
    lib, grid = power_library("electron_ratio", [0.5, 1.0]), layout()
    source = SourceMap(
        {
            "current_density": lambda y, z: np.where(y > 0.0, 100.0, 0.0),
            "electron_ratio": 0.8,
        }
    )
    data = whole_grid(grid, source, lib, AREA).data
    off = data["current"].values == 0.0
    assert 0 < off.sum() < len(grid)
    grid_power = data["electrode_power"].sel(electrode="grid").values
    assert np.all(grid_power[off] == 0.0)
    assert np.allclose(grid_power[~off], 1.6e-3, rtol=1e-12)


@pytest.mark.slow
def test_a_thousand_apertures_assemble_fast():
    """1280 apertures of 10^4 markers each: well under a minute on one core."""
    lib = library(num=10_000)
    grid = ApertureGrid.regular(16, 80, (PITCH, PITCH))
    start = time.perf_counter()
    source = SourceMap({"current_density": linear_profile(100.0, (0.0, 1e3))})
    beam = whole_grid(grid, source, lib, AREA, kernel(), response(), {"field": 1.0})
    markers: Markers = beam.markers()
    elapsed = time.perf_counter() - start
    assert len(markers) == 1280 * 10_000
    assert elapsed < 60.0


def test_markers_of_a_quarter_beamlet_traced_in_3d():
    """A quarter of a beamlet, mirrored in y and z: four times the markers, the whole
    beamlet's power, centred on the axis."""
    hits = PlaneHits(
        6e-3,
        point=np.array([[6e-3, 6e-3, 6e-3], [1e-4, 3e-4, 2e-4], [2e-4, 1e-4, 0.0]]),
        velocity=np.array([[SPEED] * 3, [10.0, 30.0, -5.0], [20.0, 0.0, 0.0]]),
        current=np.full(3, 2.5e-5),
        species=np.array([0, 0, 1]),
        direction=np.array([1, 1, -1]),
    )
    mass = 1.007276 * constants.atomic_mass
    quarter = beamlet_markers_3d(hits, mass=mass, state="0")
    whole = beamlet_markers_3d(hits, mass=mass, mirror=("y", "z"), state="0", species=0)
    assert len(quarter) == 2 and len(whole) == 8
    energy = 0.5 * mass * (SPEED**2 + 10.0**2 + 20.0**2)
    assert quarter.power[0] == pytest.approx(2.5e-5 / constants.e * energy)
    assert whole.total_power == pytest.approx(4 * quarter.total_power)
    assert np.allclose(np.average(whole.position[1:], axis=1, weights=whole.power), 0.0)
    assert np.allclose(np.average(whole.velocity[1:], axis=1, weights=whole.power), 0.0)
    assert set(whole.state) == {whole.states.index("0")}
    fractions = PlaneHits(
        6e-3, hits.point, hits.velocity, hits.current, hits.species, hits.direction,
        fractions=np.array([[0.5, 1.0, 0.0], [0.5, 0.0, 1.0], [0.0, 0.0, 0.0]]),
    )  # fmt: skip
    split = beamlet_markers_3d(fractions, mass=mass)
    assert len(split) == 3 and split.total_power == pytest.approx(quarter.total_power)
    with pytest.raises(ValueError, match="mirror planes"):
        beamlet_markers_3d(hits, mass=mass, mirror=("x",))
