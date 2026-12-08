"""The neighbour kernel: the push of a beamlet's neighbours, and of the plate beyond the grid."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from scipy import constants
from scipy.special import k1

from beamtracer import (
    BeamOptics,
    BeamOpticsConfig,
    FieldBCs,
    FieldBoundaryCondition,
    GridParams,
    ObjectParams,
)
from beamtracer.beamline import ApertureGrid
from beamtracer.config import BeamSpecies3D
from beamtracer.neighbours import (
    NeighbourKernel,
    aperture_beam_name,
    aperture_plate,
    neighbour_kernel,
)
from beamtracer.steering import plane_centroid

NEUMANN = FieldBoundaryCondition.neumann(0.0)
DIRICHLET = FieldBoundaryCondition.dirichlet
PITCH = 4e-3
RADIUS = 1.2e-3
H = 0.4e-3
GAP = 4e-3  # between the grids
PLATES = ((0.0, 1e-3, 0.0), (5e-3, 6e-3, -5000.0))
LENGTH, EXIT = 6.8e-3, 6.6e-3
DENSITY, BEAM_RADIUS = 100.0, 0.6e-3  # the lit beamlet, A/m^2 and m
CURRENT = DENSITY * np.pi * BEAM_RADIUS**2
ENERGY = 1000.0
MASS = 1.007276 * constants.atomic_mass


def array(case: str, reach: int = 2, quarter: bool = True) -> BeamOpticsConfig:
    """A two-grid accelerator of ``(2 reach + 1)^2`` apertures, a quarter by symmetry.

    The beams start in the first grid's apertures; the beamlet of the centre aperture is
    a disc (its quarter in the domain, so a quarter of its density), the test beamlets
    are squares sampled symmetrically about their axes.
    """
    low = 0 if quarter else -reach
    sites = [(m, n) for m in range(low, reach + 1) for n in range(low, reach + 1)]
    open_sites = [s for s in sites if not (case == "closed" and s == (0, 0))]
    beams = []
    for m, n in open_sites:
        lit = case == "lit" and (m, n) == (0, 0)
        centre = (0.0, m * PITCH, n * PITCH)
        if (m, n) == (0, 0):
            density = DENSITY / (4 if quarter else 1) if lit else 0.0
            shape, size, count = "disc", (BEAM_RADIUS,), 40
        else:
            density, shape, size, count = 0.0, "rectangle", (0.8e-3, 0.8e-3), 16
        beams.append(
            BeamSpecies3D(
                aperture_beam_name(m, n),
                density,
                centre,
                size,
                shape=shape,
                energy=ENERGY,
                transverse_temperature=0.0,
                num_particles=count,
            )  # fmt: skip
        )
    side = (reach + 0.5) * PITCH
    cells = int(round(side / H))
    return BeamOpticsConfig(
        grid=GridParams(
            ndim=3,
            num_gridpoints=(
                int(round(LENGTH / H)) + 1,
                cells + 1 if quarter else 2 * cells + 1,
                cells + 1 if quarter else 2 * cells + 1,
            ),
            lower_bound=(0.0, 0.0 if quarter else -side, 0.0 if quarter else -side),
            upper_bound=(LENGTH, side, side),
        ),
        objects={
            f"grid {k}": aperture_plate(
                start, end, RADIUS, (PITCH, PITCH), open_sites, v
            )
            for k, (start, end, v) in enumerate(PLATES)
        },
        bcs_field=FieldBCs(DIRICHLET(0.0), DIRICHLET(-5000.0), *[NEUMANN] * 4),
        beams=beams,
        iterations=3 if case == "lit" else 1,
        tolerance=0.0,
        diagnostic_planes=[EXIT],
        symmetry_planes=["y_min", "z_min"] if quarter else [],
    )


@pytest.fixture(scope="module")
def kernel() -> NeighbourKernel:
    return neighbour_kernel(array, CURRENT, (PITCH, PITCH), EXIT)


def value(kernel: NeighbourKernel, which: str, m: int, n: int) -> np.ndarray:
    column = np.flatnonzero((kernel.offsets[0] == m) & (kernel.offsets[1] == n))
    return getattr(kernel, which)[:, column[0]]


def test_the_kernel_pushes_outwards_and_is_symmetric(kernel):
    assert kernel.reach == 2
    assert kernel.offsets.shape == (2, 24)
    for m, n in kernel.offsets.T:
        k = value(kernel, "kick", m, n)
        # outwards, away from the lit aperture; odd in each offset
        assert np.sign(k[1]) == np.sign(m) and np.sign(k[3]) == np.sign(n)
        assert np.allclose(value(kernel, "kick", -m, n)[[1, 3]], k[[1, 3]] * [-1, 1])
        # the layout is square: the kernel is symmetric in y <-> z, to the lit disc's
        # sampling (a sunflower, not square)
        assert value(kernel, "kick", n, m)[3] == pytest.approx(k[1], rel=5e-3, abs=1e-9)
    # a closed aperture turns its neighbours towards it in the accelerating gap
    assert value(kernel, "missing", 1, 0)[1] != 0.0


def test_the_kernel_falls_off_as_a_line_charge_between_grids(kernel):
    """Between conducting planes a gap g apart, the transverse field of a line charge
    falls as K1(pi r / g): over the first pitch about 34 for a gap of one pitch."""
    near, far = value(kernel, "kick", 1, 0)[1], value(kernel, "kick", 2, 0)[1]
    expected = k1(np.pi * PITCH / GAP) / k1(2 * np.pi * PITCH / GAP)
    assert near / far == pytest.approx(expected, rel=0.15)
    diagonal = value(kernel, "kick", 1, 1)
    assert near / diagonal[1] > 5.0  # further away, and at 45 degrees


def test_the_kernel_is_the_field_of_the_lit_beamlet():
    """The kick of a test beamlet, to first order: the lit beamlet's transverse field
    integrated along the test beamlet's axis, the slope damped by the acceleration."""
    models = {
        case: BeamOptics(array(case, reach=1)).run() for case in ("vacuum", "lit")
    }
    j = int(round(PITCH / H))
    phi = {case: model.potential for case, model in models.items()}
    difference = phi["lit"] - phi["vacuum"]
    field = -(difference[:, j + 1, 0] - difference[:, j - 1, 0]) / (2 * H)
    x = np.arange(field.size) * H
    speed = np.sqrt(2 * constants.e * (ENERGY - phi["vacuum"][:, j, 0]) / MASS)
    inside = x <= EXIT
    slope = (
        np.trapezoid((constants.e * field / (MASS * speed))[inside], x[inside])
        / speed[inside][-1]
    )
    measured = [
        plane_centroid(model.plane(EXIT), model.species_names.index("aperture 1 0"))[0]
        for model in (models["vacuum"], models["lit"])
    ]
    kick = measured[1][1] - measured[0][1]
    # the rest is the grids' lenses acting on the displaced test beamlet
    assert kick == pytest.approx(slope, rel=0.15)


def test_the_quarter_measures_the_whole_array():
    whole = neighbour_kernel(
        lambda case: array(case, reach=1, quarter=False), CURRENT, (PITCH, PITCH), EXIT
    )
    quarter = neighbour_kernel(
        lambda case: array(case, reach=1), CURRENT, (PITCH, PITCH), EXIT
    )
    assert np.array_equal(whole.offsets, quarter.offsets)
    # the whole array's kernel is odd to the lit disc's sampling, 1 % of the largest kick
    scale = np.abs(whole.kick).max(axis=1, keepdims=True)
    assert np.all(np.abs(whole.kick - quarter.kick) < 0.015 * scale)
    # a closed aperture's kick is a small change of the vacuum field (1e-4 rad here),
    # sensitive to how the mesh cuts the plates: 15 % between the two
    big = np.abs(quarter.missing) > 0.1 * np.abs(quarter.missing).max(
        axis=1, keepdims=True
    )
    assert np.all(np.sign(whole.missing[big]) == np.sign(quarter.missing[big]))
    assert np.allclose(whole.missing[big], quarter.missing[big], rtol=0.2)


def test_the_kicks_of_a_grid(kernel):
    grid = ApertureGrid.regular(9, 9, (PITCH, PITCH))
    y, z = grid.centres
    even = kernel.kicks(grid, np.full(len(grid), 1e-3))
    centre = np.flatnonzero((y == 0) & (z == 0))[0]
    # an even array: the neighbours of the centre aperture cancel
    assert np.allclose(even[:, centre], 0.0, atol=1e-15)
    edge = np.abs(y) == y.max()
    assert np.all(np.sign(even[1, edge]) == np.sign(y[edge]))
    # linear in the currents; an aperture does not push itself
    lone = np.zeros(len(grid))
    lone[centre] = 2e-3
    alone = kernel.kicks(grid, lone)
    assert np.allclose(alone[:, centre], 0.0)
    right = np.flatnonzero((y == PITCH) & (z == 0))[0]
    assert alone[:, right] == pytest.approx(2e-3 * value(kernel, "kick", 1, 0))
    # the plate beyond the grid: zero in the middle of an even grid, odd about it
    plate = kernel.edge_kicks(grid)
    assert np.allclose(plate[:, centre], 0.0, atol=1e-18)
    left = np.flatnonzero((y == -y.max()) & (z == 0))[0]
    corner = np.flatnonzero((y == y.max()) & (z == 0))[0]
    assert plate[1, corner] == pytest.approx(-plate[1, left])
    assert plate[1, corner] != 0.0
    with pytest.raises(ValueError, match="2 currents for 81"):
        kernel.kicks(grid, [1.0, 2.0])
    with pytest.raises(ValueError, match="lattice"):
        kernel.kicks(ApertureGrid.regular(2, 2, (1.5 * PITCH, PITCH)), np.ones(4))


def test_stored_as_a_dataset(kernel, tmp_path):
    path = tmp_path / "kernel.nc"
    kernel.to_dataset().to_netcdf(path, engine="scipy")
    with xr.open_dataset(path, engine="scipy") as stored:
        again = NeighbourKernel.from_dataset(stored.load())
    assert again.pitch == kernel.pitch
    assert np.array_equal(again.offsets, kernel.offsets)
    assert np.array_equal(again.kick, kernel.kick)
    assert np.array_equal(again.missing, kernel.missing)


def test_refused_kernels_and_plates():
    with pytest.raises(ValueError, match="offset \\(0, 0\\)"):
        NeighbourKernel((PITCH, PITCH), [[0], [0]], np.zeros(4), np.zeros(4))
    with pytest.raises(ValueError, match="repeat"):
        NeighbourKernel((PITCH, PITCH), [[1, 1], [0, 0]], np.zeros(8), np.zeros(8))
    with pytest.raises(ValueError, match="positive"):
        neighbour_kernel(array, 0.0, (PITCH, PITCH), EXIT)
    with pytest.raises(ValueError, match="at least one site"):
        aperture_plate(0.0, 1e-3, RADIUS, (PITCH, PITCH), [], 0.0)
    with pytest.raises(ValueError, match="start < end"):
        aperture_plate(1e-3, 0.0, RADIUS, (PITCH, PITCH), [(0, 0)], 0.0)
    with pytest.raises(ValueError, match="overlap"):
        aperture_plate(0.0, 1e-3, 2.5e-3, (PITCH, PITCH), [(0, 0)], 0.0)
    # a plate in a configuration file, in millimetres
    plate = aperture_plate("0 mm", "1 mm", "1.2 mm", ("4 mm", "4 mm"), [(0, 0)], 0.0)
    again = ObjectParams.from_dict(plate.to_dict())
    assert len(again.shapes) == 9
    assert again.shapes[4].type == "aperture3d"
    assert np.allclose(again.shapes[4].vertices, [[0.0, 1.2e-3], [1e-3, 1.2e-3]])
    inside = again.build().contains_points(
        np.array([[0.5e-3, 0.5e-3], [0.0, 2.0e-3], [0.0, 0.0]])
    )
    assert list(np.asarray(inside, dtype=bool)) == [False, True]


def test_a_lost_test_beamlet_is_an_error():
    def blocked(case: str) -> BeamOpticsConfig:
        config = array(case, reach=1)
        # a beam of another name is no test beamlet
        config.beams.append(
            BeamSpecies3D(
                "halo",
                0.0,
                (0.0, 0.5 * PITCH, 0.5 * PITCH),
                (0.1e-3,),
                shape="disc",
                energy=ENERGY,
                transverse_temperature=0.0,
                num_particles=4,
            )  # fmt: skip
        )
        if case == "lit":
            closed = [(m, n) for m in range(2) for n in range(2) if (m, n) != (1, 0)]
            config.objects["grid 1"] = aperture_plate(
                5e-3, 6e-3, RADIUS, (PITCH, PITCH), closed, -5000.0
            )
        return config

    with pytest.raises(ValueError, match="no test beamlet"):
        neighbour_kernel(blocked, CURRENT, (PITCH, PITCH), EXIT)
