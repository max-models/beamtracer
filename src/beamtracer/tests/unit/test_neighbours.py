"""The neighbour kernel: the push of a beamlet's neighbours, and of the plate beyond the grid."""

from __future__ import annotations

import cunumpy as xp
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
    aperture_beamlets,
    aperture_plate,
    neighbour_kernel,
)
from beamtracer.steering import CENTROID, plane_centroid, steering_response

NEUMANN = FieldBoundaryCondition.neumann(0.0)
DIRICHLET = FieldBoundaryCondition.dirichlet
PITCH = 4e-3
RADIUS = 1.3e-3  # the surfaces between the nodes: on a node, rounding picks its side
H = 0.4e-3
GAP = 4e-3  # between the grids
PLATES = ((0.0, 1e-3, 0.0), (5e-3, 5.8e-3, -5000.0))
LENGTH, EXIT = 6.8e-3, 6.6e-3
DENSITY, SIDE = 100.0, 1.0e-3  # the lit beamlet, A/m^2 and m
CURRENT = DENSITY * SIDE**2
ENERGY = 1000.0
MASS = 1.007276 * constants.atomic_mass


def fold(m: int, n: int, quarter: bool) -> int:
    """How many copies of a beamlet the symmetry planes fold onto the domain."""
    return (2 if quarter and m == 0 else 1) * (2 if quarter and n == 0 else 1)


def beamlet(m: int, n: int, density: float) -> BeamSpecies3D:
    """The beamlet of aperture ``(m, n)``: a square sampled symmetrically about its axis,
    so that the centroid of a lone beamlet is on its axis to rounding."""
    return BeamSpecies3D(
        aperture_beam_name(m, n), density, (0.0, m * PITCH, n * PITCH), (SIDE, SIDE),
        energy=ENERGY, transverse_temperature=0.0, num_particles=36,
    )  # fmt: skip


def array(case: str, reach: int = 2, quarter: bool = True) -> BeamOpticsConfig:
    """A two-grid accelerator of ``(2 reach + 1)^2`` apertures, a quarter by symmetry.

    The beams start in the first grid's apertures; only the centre aperture's is lit.
    """
    low = 0 if quarter else -reach
    sites = [(m, n) for m in range(low, reach + 1) for n in range(low, reach + 1)]
    open_sites = [s for s in sites if not (case == "closed" and s == (0, 0))]
    beams = []
    for m, n in open_sites:
        lit = case == "lit" and (m, n) == (0, 0)
        # folded onto the symmetry planes: the share of the beamlet in the domain
        density = DENSITY / fold(m, n, quarter) if lit else 0.0
        beams.append(beamlet(m, n, density))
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


@pytest.mark.slow
def test_the_kernel_pushes_outwards_and_is_symmetric(kernel):
    assert kernel.reach == 2
    assert kernel.offsets.shape == (2, 24)
    for m, n in kernel.offsets.T:
        k = value(kernel, "kick", m, n)
        # outwards, away from the lit aperture; odd in each offset
        assert np.sign(k[1]) == np.sign(m) and np.sign(k[3]) == np.sign(n)
        assert np.allclose(value(kernel, "kick", -m, n)[[1, 3]], k[[1, 3]] * [-1, 1])
        # the layout is square: the kernel is symmetric in y <-> z
        assert value(kernel, "kick", n, m)[3] == pytest.approx(k[1], rel=1e-6)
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


@pytest.mark.slow
def test_the_quarter_measures_the_whole_array():
    whole = neighbour_kernel(
        lambda case: array(case, reach=1, quarter=False), CURRENT, (PITCH, PITCH), EXIT
    )
    quarter = neighbour_kernel(
        lambda case: array(case, reach=1), CURRENT, (PITCH, PITCH), EXIT
    )
    assert np.array_equal(whole.offsets, quarter.offsets)
    scale = np.abs(whole.kick).max(axis=1, keepdims=True)
    assert np.all(np.abs(whole.kick - quarter.kick) < 0.01 * scale)
    # a closed aperture's kick, a small change of the vacuum field (1e-4 rad here): 3 %
    big = np.abs(quarter.missing) > 0.1 * np.abs(quarter.missing).max(
        axis=1, keepdims=True
    )
    assert np.all(np.sign(whole.missing[big]) == np.sign(quarter.missing[big]))
    assert np.allclose(whole.missing[big], quarter.missing[big], rtol=0.05)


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
    with xp.use_backend("numpy"):  # the mesh classifies the electrodes on the host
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
                (0.1e-3, 0.1e-3),
                energy=ENERGY,
                transverse_temperature=0.0,
                num_particles=4,
            )  # fmt: skip
        )
        if case == "lit":
            closed = [(m, n) for m in range(2) for n in range(2) if (m, n) != (1, 0)]
            config.objects["grid 1"] = aperture_plate(
                5e-3, 5.8e-3, RADIUS, (PITCH, PITCH), closed, -5000.0
            )
        return config

    with pytest.raises(ValueError, match="no test beamlet"):
        neighbour_kernel(blocked, CURRENT, (PITCH, PITCH), EXIT)


SHIFT = 0.15e-3  # the offset of a row's apertures in the second grid, off the nodes


def group(
    lit: bool = True,
    scale=lambda m, n: 1.0,
    shift: float = 0.0,
    margin: int = 2,
) -> xr.Dataset:
    """A group of 3 x 3 apertures in a solid plate (a quarter), every beamlet lit.

    The plate around the group lies in the domain: its faces are mirrors, so an array
    reaching them would be an endless lattice. ``scale`` multiplies the current density of
    aperture ``(m, n)``; ``shift`` moves the rows ``n = +-1`` apart in the second grid.
    """
    sites = [(m, n) for m in range(2) for n in range(2)]
    side = (1 + margin + 0.5) * PITCH
    cells = int(round(side / H))
    shifts = {(m, n): (0.0, shift) for m, n in sites if n == 1} if shift else None
    config = array("vacuum", reach=1).replace(
        grid=GridParams(
            ndim=3,
            num_gridpoints=(int(round(LENGTH / H)) + 1, cells + 1, cells + 1),
            lower_bound=(0.0, 0.0, 0.0),
            upper_bound=(LENGTH, side, side),
        ),
        objects={
            f"grid {k}": aperture_plate(
                start,
                end,
                RADIUS,
                (PITCH, PITCH),
                sites,
                v,
                margin=margin + 1,
                shifts=shifts if k == 1 else None,
            )  # fmt: skip
            for k, (start, end, v) in enumerate(PLATES)
        },
        beams=[
            beamlet(m, n, DENSITY * scale(m, n) / fold(m, n, True) if lit else 0.0)
            for m, n in sites
        ],
        iterations=4 if lit else 1,
    )
    return aperture_beamlets(BeamOptics(config).run(), EXIT)


def at(data: xr.Dataset, m: int, n: int, name: str) -> float:
    """A centroid component (or another variable) of the beamlet of site ``(m, n)``."""
    site = (data.m.values == m) & (data.n.values == n)
    values = data.centroid.sel(component=name) if name in CENTROID else data[name]
    return float(values.values[site][0])


SITES = [(m, n) for m in (-1, 0, 1) for n in (-1, 0, 1)]
GROUP = ApertureGrid(
    np.array([[m * PITCH for m, _ in SITES], [n * PITCH for _, n in SITES]])
)


@pytest.mark.slow
def test_a_group_is_the_sum_of_its_parts(kernel):
    """The kicks of a 3 x 3 group against the kernel: the closed apertures around it in
    the vacuum field, the neighbours' space charge, also for uneven currents."""
    vacuum, even = group(lit=False), group()
    tilted = group(scale=lambda m, n: 1.0 + 0.5 * abs(n))
    plate = kernel.edge_kicks(GROUP)
    pushes = kernel.kicks(GROUP, np.full(9, CURRENT))
    currents = np.array([CURRENT * (1.0 + 0.5 * abs(n)) for _, n in SITES])
    uneven = kernel.kicks(GROUP, currents)
    for site, tolerance in (((1, 0), 0.01), ((1, 1), 0.03)):
        i = SITES.index(site)
        assert at(vacuum, *site, "y_slope") == pytest.approx(plate[1, i], rel=tolerance)
        space_charge = at(even, *site, "y_slope") - at(vacuum, *site, "y_slope")
        assert space_charge == pytest.approx(pushes[1, i], rel=0.02)
        space_charge = at(tilted, *site, "y_slope") - at(vacuum, *site, "y_slope")
        assert space_charge == pytest.approx(uneven[1, i], rel=0.02)
    i = SITES.index((0, 1))
    space_charge = at(tilted, 0, 1, "z_slope") - at(vacuum, 0, 1, "z_slope")
    assert space_charge == pytest.approx(uneven[3, i], rel=0.02)
    # the centre beamlet, all neighbours even: no kick at all
    assert abs(at(even, 0, 0, "y_slope")) < 1e-15
    # the beamlets: the lattice sites, their currents (the share in the quarter)
    assert sorted(zip(even.m.values, even.n.values, strict=True)) == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert at(even, 1, 1, "current") == pytest.approx(CURRENT)
    assert at(even, 0, 0, "current") == pytest.approx(CURRENT / 4)
    assert np.all(even.emittance_y > 0.0) and np.all(even.emittance_z > 0.0)


@pytest.mark.slow
def test_rows_moved_in_the_second_grid_steer_as_one_aperture_does():
    """A pair of rows moved apart against the coefficient of the centre aperture moved
    alone (Davisson and Calbick: -E_1 / (4 U) = -52 1/m); the rest is the moved
    neighbours' lenses, below 2 % of the kick."""

    def moved(values: dict[str, float]) -> BeamOpticsConfig:
        sites = [(m, n) for m in (-1, 0, 1) for n in (-1, 0, 1)]
        shift = {(0, 0): (0.0, values["offset"])}
        config = array("vacuum", reach=1, quarter=False)
        config.objects["grid 1"] = aperture_plate(
            *PLATES[1][:2], RADIUS, (PITCH, PITCH), sites, PLATES[1][2], shifts=shift
        )
        return config

    response = steering_response(
        moved, {"offset": SHIFT}, plane=EXIT, species=aperture_beam_name(0, 0)
    )
    coefficient = response.coefficient("z_slope", "offset")
    assert coefficient == pytest.approx(-1.25e6 / (4 * 6000.0), rel=0.02)
    vacuum = group(lit=False)
    shifted = group(lit=False, shift=SHIFT)
    for m in (0, 1):
        kick = at(shifted, m, 1, "z_slope") - at(vacuum, m, 1, "z_slope")
        assert kick == pytest.approx(coefficient * SHIFT, rel=0.02)
    assert abs(at(shifted, 1, 0, "z_slope")) < 1e-15  # the middle row is not moved


def test_refused_shifts():
    with pytest.raises(ValueError, match="closed sites"):
        aperture_plate(
            0.0, 1e-3, RADIUS, (PITCH, PITCH), [(0, 0)], 0.0, shifts={(1, 0): (0, 0)}
        )
    with pytest.raises(ValueError, match="inside its cell"):
        aperture_plate(
            0.0,
            1e-3,
            RADIUS,
            (PITCH, PITCH),
            [(0, 0)],
            0.0,
            shifts={(0, 0): (0.8e-3, 0)},
        )
