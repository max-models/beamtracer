"""The magnets of the grids: the map, its integrals, the kicks and the power on a grid."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from plasma_data import FieldMap
from scipy import constants

from beamtracer import (
    BeamOptics,
    BeamOpticsConfig,
    FieldBCs,
    FieldBoundaryCondition,
    FieldMapParams,
    GridParams,
    ObjectParams,
    UniformField,
)
from beamtracer.apertures import BeamletLibrary
from beamtracer.beamline import gaussian_beam
from beamtracer.config import BeamSpecies3D
from beamtracer.magnets import field_integrals, magnet_field_map, magnet_kicks
from beamtracer.steering import plane_centroid, steering_response

NEUMANN = FieldBoundaryCondition.neumann(0.0)
DIRICHLET = FieldBoundaryCondition.dirichlet
ELECTRON_MASS = constants.m_e / constants.atomic_mass  # u
EXIT = 9.5e-3
PITCH = 4e-3  # between the rows
BOX = (2e-3, 6e-3)  # x of the uniform fields


class MagnetRows:
    """Rows of alternating magnets in the sheet ``x = sheet``, in closed form.

    ``B_x = b sin(ky) e^{-k|X|}``, ``B_y = -sign(X) b cos(ky) e^{-k|X|}``,
    ``X = x - sheet``, ``k = pi / PITCH``: rows at ``y = 0, PITCH, ...``.
    """

    def __init__(self, b: float, sheet: float = 1e-3) -> None:
        self.b, self.sheet, self.k = b, sheet, np.pi / PITCH

    def magnetic_field(self, points: np.ndarray) -> np.ndarray:
        x, y = points[0] - self.sheet, points[1]
        amplitude = self.b * np.exp(-self.k * np.abs(x))
        # zero in the sheet, the mean of both sides: a node may lie in it
        side = -np.sign(np.round(x, 9))
        return np.stack(
            [
                amplitude * np.sin(self.k * y),
                side * amplitude * np.cos(self.k * y),
                np.zeros_like(x),
            ]
        )

    def integral(self, x_min: float) -> float:
        """``int B_y dx`` from ``x_min`` (before the sheet) to infinity in the row y = 0."""
        return -self.b / self.k * np.exp(-self.k * (self.sheet - x_min))


def _map(magnets, spacing: float = 0.2e-3, x=(0.0, 10e-3)) -> FieldMap:
    return magnet_field_map(
        magnets, (x[0], -PITCH, -2e-3), (x[1], PITCH, 2e-3), (spacing, spacing, 2e-3)
    )


def _species(charge: float, num_particles: int = 60) -> BeamSpecies3D:
    return BeamSpecies3D(
        "H+" if charge > 0 else "e",
        1e-6,
        (0.0, 0.0, 0.0),
        (0.3e-3,),
        shape="disc",
        charge=charge,
        mass=1.007276 if charge > 0 else ELECTRON_MASS,
        energy=1000.0,
        transverse_temperature=0.0,
        num_particles=num_particles,
    )


def _channel(
    charge: float, half: float = 2e-3, symmetry=(), **settings
) -> BeamOpticsConfig:
    lower = tuple(0.0 if plane in symmetry else -half for plane in ("y_min", "z_min"))
    return BeamOpticsConfig(
        grid=GridParams(
            ndim=3,
            num_gridpoints=(
                41,
                9 if "y_min" in symmetry else 17,
                9 if "z_min" in symmetry else 17,
            ),
            lower_bound=(0.0, *lower),
            upper_bound=(10e-3, half, half),
        ),
        bcs_field=FieldBCs(DIRICHLET(0.0), DIRICHLET(0.0), *[NEUMANN] * 4),
        beams=[_species(charge)],
        symmetry_planes=list(symmetry),
        iterations=1,
        tolerance=0.0,
        diagnostic_planes=[EXIT],
        **settings,
    )


def test_the_map_holds_the_field_at_its_nodes():
    rows = MagnetRows(0.02)
    field_map = _map(rows)
    x, y, z = np.meshgrid(
        *(field_map.dataset[a].values for a in "xyz"), indexing="ij"
    )  # fmt: skip
    exact = rows.magnetic_field(np.stack([x.ravel(), y.ravel(), z.ravel()]))
    values = field_map.evaluate((x, y, z), "magnetic")
    assert np.allclose(values, exact.T.reshape(*x.shape, 3), rtol=0, atol=1e-12)


def test_the_strength_scales_the_map():
    rows = MagnetRows(0.02)
    args = (rows, (0.0, -1e-3, -1e-3), (4e-3, 1e-3, 1e-3), 0.5e-3)
    one = magnet_field_map(*args).dataset["b_field_y"].values
    scaled = magnet_field_map(*args, strength=-0.5).dataset["b_field_y"].values
    assert np.abs(one).max() > 0.0
    assert np.array_equal(scaled, -0.5 * one)


def test_the_integrals_of_neighbouring_rows_are_opposite_and_converge():
    rows = MagnetRows(0.02)
    lines = [[0.0, 0.0], [PITCH, 0.0]]
    errors = []
    for spacing in (0.4e-3, 0.1e-3):
        integrals = field_integrals(
            _map(rows, spacing, x=(0.0, 30e-3)), lines, 0.0, 30e-3, spacing
        )
        assert integrals[0, 0] == pytest.approx(-integrals[1, 0], rel=1e-9)
        assert np.all(integrals[:, 1] == 0.0)
        errors.append(abs(integrals[0, 0] / rows.integral(0.0) - 1.0))
    # the jump of B_y at the sheet: first order in the spacing
    assert errors[1] < 0.5 * errors[0]
    assert errors[1] < 0.05


def test_the_kicks_of_neighbouring_rows_are_opposite():
    response = steering_response(
        lambda values: _channel(
            1.0,
            uniform_fields=[
                UniformField(
                    (BOX[0], -2e-3, -2e-3),
                    (BOX[1], 2e-3, 2e-3),
                    magnetic=(0.0, values["B_y"], 0.0),
                )
            ]
            if values["B_y"]
            else [],
        ),
        {"B_y": 4e-3},
        plane=EXIT,
    )
    field_map = _map(MagnetRows(0.02))
    integrals = field_integrals(
        field_map, [[0.0, 0.0], [PITCH, 0.0]], 0.0, EXIT, 0.1e-3
    )
    kicks = magnet_kicks(response, BOX[1] - BOX[0], integrals)
    assert abs(kicks[0, 1]) > 1e-3
    assert kicks[1, 1] == pytest.approx(-kicks[0, 1], rel=0.01)


def test_the_integral_starts_at_x_min():
    """A start beyond the map's own, on both sides of the sheet, in closed form."""
    rows = MagnetRows(0.02)
    field_map = _map(rows, 0.1e-3, x=(0.0, 30e-3))
    for start in (0.5e-3, 2e-3):
        # B_y = +b e^{kX} before the sheet, -b e^{-kX} behind it
        before = np.exp(-rows.k * max(rows.sheet - start, 0.0))
        behind = np.exp(-rows.k * max(start - rows.sheet, 0.0))
        expected = rows.b / rows.k * (max(1.0 - before, 0.0) - behind)
        value = field_integrals(field_map, [[0.0, 0.0]], start, 30e-3, 0.02e-3)
        assert value[0, 0] == pytest.approx(expected, rel=0.01)


def test_a_bar_between_two_rows_turns_them_apart():
    magnets = pytest.importorskip("simgeometry.magnets")
    pytest.importorskip("magpylib")
    from simgeometry import Cuboid

    bar = magnets.Magnets(
        [
            magnets.Magnet(
                Cuboid((1e-3, 0.0, 0.0), (1e-3, 1e-3, 40e-3)),
                (1.0, 0.0, 0.0),
            )
        ]
    )
    integrals = field_integrals(
        _map(bar), [[PITCH / 2, 0.0], [-PITCH / 2, 0.0]], 0.0, 10e-3, 0.1e-3
    )
    assert abs(integrals[0, 0]) > 1e-5
    assert integrals[0, 0] == pytest.approx(-integrals[1, 0], rel=0.01)


def test_no_magnets_give_no_field_and_no_kick():
    class Nothing:
        def magnetic_field(self, points):
            return np.zeros_like(points)

    integrals = field_integrals(_map(Nothing()), [[0.0, 0.0]], 0.0, 10e-3, 1e-3)
    assert np.all(integrals == 0.0)
    assert np.all(magnet_kicks(None, 1.0, integrals) == 0.0)  # no response needed


@pytest.mark.slow
@pytest.mark.parametrize("charge", [1.0, -1.0])
def test_the_kick_from_the_coefficient_matches_a_run_in_the_map(charge):
    """A field-free channel: the rows' field turns the beamlet by q int B dx / p."""
    # electrons are turned 43 times harder: a weaker field keeps the kick small
    b = 0.02 if charge > 0 else 0.02 / 43
    rows = MagnetRows(b)
    field_map = _map(rows)
    speed = np.sqrt(
        2.0 * 1000.0 * constants.e / (_species(charge).mass * constants.atomic_mass)
    )

    def uniform(values):
        box = UniformField(
            (BOX[0], -2e-3, -2e-3),
            (BOX[1], 2e-3, 2e-3),
            magnetic=(0.0, values["B_y"], 0.0),
        )
        return _channel(charge, uniform_fields=[box] if values["B_y"] else [])

    response = steering_response(uniform, {"B_y": 0.2 * b}, plane=EXIT)
    length = BOX[1] - BOX[0]
    integrals = field_integrals(field_map, [[0.0, 0.0]], 0.0, EXIT, 0.1e-3)
    kick = magnet_kicks(response, length, integrals)[0]

    centroids = []
    for params in (None, FieldMapParams(field_map=field_map)):
        model = BeamOptics(replace(_channel(charge), field_map=params))
        model.run()
        centroids.append(plane_centroid(model.plane(EXIT))[0])
    run = centroids[1] - centroids[0]
    mass = _species(charge).mass * constants.atomic_mass
    expected = charge * constants.e * integrals[0, 0] / (mass * speed)
    assert abs(expected) > 1e-3
    assert kick[1] == pytest.approx(expected, rel=0.01)
    assert run[3] == pytest.approx(kick[1], rel=0.05)
    assert abs(kick[0]) < 1e-9 and abs(run[1]) < 0.01 * abs(run[3])


@pytest.mark.parametrize("plane", ["y_min", "z_min"])
def test_a_symmetry_plane_refuses_a_field_that_breaks_it(plane):
    class Uniform:
        def __init__(self, b):
            self.b = np.asarray(b, float)

        def magnetic_field(self, points):
            return np.outer(self.b, np.ones(points.shape[1]))

    normal = 1 if plane == "y_min" else 2
    # both tangential components break the mirror, the normal one obeys it
    cases = [(axis, axis != normal) for axis in range(3)]
    for axis, fails in cases:
        b = np.zeros(3)
        b[axis] = 1e-3
        params = FieldMapParams(field_map=_map(Uniform(b)))
        config = _channel(1.0, symmetry=(plane,), field_map=params)
        if fails:
            with pytest.raises(ValueError, match="breaks the symmetry plane"):
                BeamOptics(config).run()
        else:
            # the field along the normal is taken and turns the beam
            centroids = []
            for run in (_channel(1.0, symmetry=(plane,)), config):
                model = BeamOptics(run)
                model.run()
                centroids.append(plane_centroid(model.plane(EXIT))[0])
            turned = 3 if plane == "y_min" else 1  # z' by B_y, y' by B_z
            assert abs(centroids[1][turned] - centroids[0][turned]) > 1e-5


def test_a_map_smaller_than_the_grid_is_refused():
    field_map = _map(MagnetRows(0.02), x=(0.0, 5e-3))
    with pytest.raises(ValueError):
        BeamOptics(_channel(1.0, field_map=FieldMapParams(field_map=field_map))).run()
    with pytest.raises(ValueError, match="the map spans x"):
        field_integrals(field_map, [[0.0, 0.0]], 0.0, 9e-3, 1e-3)
    with pytest.raises(ValueError, match="the map spans y"):
        field_integrals(field_map, [[2 * PITCH, 0.0]], 0.0, 5e-3, 1e-3)


def test_bad_arguments_raise():
    rows = MagnetRows(0.02)
    with pytest.raises(ValueError, match="not finite"):
        magnet_field_map(MagnetRows(np.nan), (0, 0, 0), (1e-3, 1e-3, 1e-3), 1e-3)
    with pytest.raises(ValueError, match="lower < upper"):
        magnet_field_map(rows, (0, 0, 0), (1, 0, 1), 0.1)
    with pytest.raises(ValueError, match="spacing"):
        magnet_field_map(rows, (0, 0, 0), (1, 1, 1), 0.0)
    field_map = _map(rows, 1e-3)
    with pytest.raises(ValueError, match="points"):
        field_integrals(field_map, [[0.0, 0.0, 0.0]], 0.0, 1e-3, 1e-3)
    with pytest.raises(ValueError, match="x_min < x_max"):
        field_integrals(field_map, [[0.0, 0.0]], 1e-3, 0.0, 1e-3)
    with pytest.raises(ValueError, match="spacing"):
        field_integrals(field_map, [[0.0, 0.0]], 0.0, 1e-3, -1.0)
    with pytest.raises(ValueError, match="integrals"):
        magnet_kicks(None, 1.0, np.ones((2, 3)))
    with pytest.raises(ValueError, match="box_length"):
        magnet_kicks(None, 0.0, np.ones((1, 2)))
    with pytest.raises(ValueError, match="integrals"):
        magnet_kicks(None, 1.0, [[np.nan, 0.0]])
    with pytest.raises(ValueError, match="points"):
        field_integrals(field_map, [[np.nan, 0.0]], 0.0, 1e-3, 1e-3)
    with pytest.raises(ValueError, match="lower < upper"):
        magnet_field_map(rows, (0, 0, 0), (np.inf, 1, 1), 0.1)
    assert field_integrals(field_map, np.zeros((0, 2)), 0.0, 1e-3, 1e-3).shape == (0, 2)


def test_a_component_without_a_response_raises():
    response = steering_response(
        lambda values: _channel(1.0), {"B_y": 1e-3}, plane=EXIT
    )
    with pytest.raises(KeyError, match="B_z"):
        magnet_kicks(response, 1e-3, [[0.0, 1e-5]])


def _plate(relativistic: bool = False, voltage: float = 500.0) -> BeamOpticsConfig:
    """Electrons from a wall at 0 V onto a plate at ``voltage`` across the channel."""
    plate = ObjectParams(
        type="cuboid",
        midpoint=(7.5e-3, 0.0, 0.0),
        side_lengths=(1e-3, 6e-3, 6e-3),
        bc_type="dirichlet",
        bc_value=voltage,
    )
    return replace(
        _channel(-1.0, relativistic=relativistic),
        objects={"grid": plate},
        bcs_field=FieldBCs(DIRICHLET(0.0), DIRICHLET(voltage), *[NEUMANN] * 4),
    )


@pytest.mark.parametrize(
    ("relativistic", "voltage"), [(False, 500.0), (True, 500.0), (True, 2e5)]
)
def test_the_electrons_power_on_a_grid_is_current_times_voltage(relativistic, voltage):
    model = BeamOptics(_plate(relativistic, voltage))
    model.run()
    current = 1e-6 * np.pi * 0.3e-3**2
    expected = current * (voltage + 1000.0)
    assert model.electrode_power("grid") == pytest.approx(expected, rel=0.03)
    assert model.electrode_power("grid", "e") == model.electrode_power("grid")


def test_the_power_of_each_species():
    """A doubly charged species gains twice the energy at half the particle rate."""
    heavy = replace(_species(-1.0), name="X--", charge=-2.0, mass=16.0)
    model = BeamOptics(replace(_plate(), beams=[_species(-1.0), heavy]))
    model.run()
    current = 1e-6 * np.pi * 0.3e-3**2
    electrons = model.electrode_power("grid", "e")
    ions = model.electrode_power("grid", "X--")
    assert electrons == pytest.approx(current * 1500.0, rel=0.03)
    assert ions == pytest.approx(current * (500.0 + 1000.0 / 2.0), rel=0.03)
    assert model.electrode_power("grid") == pytest.approx(electrons + ions, rel=1e-12)


def test_the_electrons_power_on_every_electrode():
    """All beams that are electrons, whatever their names; no ions; zero where none hit."""
    ion = replace(_species(-1.0), name="H-", mass=1.00837)
    twin = replace(_species(-1.0), name="e")  # a second electron beam of the same name
    missed = replace(
        _plate().objects["grid"], midpoint=(7.5e-3, 1.7e-3, 0.0),
        side_lengths=(1e-3, 0.4e-3, 1e-3),
    )  # fmt: skip
    plate = _plate()
    objects = {
        "behind": missed,
        "grid": replace(plate.objects["grid"], midpoint=(8.5e-3, 0.0, 0.0)),
    }
    model = BeamOptics(
        replace(plate, objects=objects, beams=[_species(-1.0), twin, ion])
    )
    model.run()
    powers = model.electron_powers()
    assert list(powers) == ["behind", "grid"] and powers["behind"] == 0.0
    one = 1e-6 * np.pi * 0.3e-3**2 * 1500.0
    assert powers["grid"] == pytest.approx(2.0 * one, rel=0.03)
    # a run without electrons
    ions = BeamOptics(replace(plate, beams=[ion]))
    ions.run()
    assert ions.electrode_power("grid") > 0.0
    assert ions.electron_powers() == {"grid": 0.0}


def test_the_electrons_power_of_a_quarter_aperture_is_mirrored():
    plate = _plate()
    quarter = BeamOptics(
        replace(
            _channel(-1.0, symmetry=("y_min", "z_min")),
            objects=plate.objects, bcs_field=plate.bcs_field,
        )
    )  # fmt: skip
    quarter.run()
    part = quarter.electrode_power("grid", "e")
    assert quarter.electron_powers(("y", "z"))["grid"] == 4.0 * part > 0.0
    assert quarter.electron_powers(("y",))["grid"] == 2.0 * part
    assert quarter.electron_powers()["grid"] == part
    with pytest.raises(ValueError, match="mirror planes"):
        quarter.electron_powers(("x",))


def test_the_librarys_electron_power_between_runs():
    """Within 5 % of a run at a state between those of the library."""

    def beamlet(state):
        beam = replace(_species(-1.0), current_density=state["current_density"])
        model = BeamOptics(replace(_plate(voltage=state["voltage"]), beams=[beam]))
        model.run()
        markers = gaussian_beam(
            10, power=1.0, speed=1e7, width=1e-3, divergence=1e-3, state="-", seed=1
        )
        return markers, model.electron_powers()

    library = BeamletLibrary.build(
        {"current_density": [1e-6, 3e-6], "voltage": [300.0, 900.0]}, beamlet
    )
    state = {"current_density": 1.7e-6, "voltage": 550.0}
    _, run = beamlet(state)
    assert library.electrode_power(state)["grid"] == pytest.approx(
        run["grid"], rel=0.05
    )
    # the two states differ by far more than that
    nearest = library.electrode_power({"current_density": 1e-6, "voltage": 300.0})
    assert abs(nearest["grid"] / run["grid"] - 1.0) > 0.3


def test_electrode_power_of_what_is_not_there():
    model = BeamOptics(_plate())
    model.run()
    with pytest.raises(KeyError, match="no electrode"):
        model.electrode_power("other")
    with pytest.raises(ValueError):
        model.electrode_power("grid", "H+")
    # a plate that no particle reaches takes nothing
    behind = replace(
        _plate().objects["grid"], midpoint=(7.5e-3, 1.7e-3, 0.0),
        side_lengths=(1e-3, 0.4e-3, 1e-3),
    )  # fmt: skip
    missed = BeamOptics(replace(_plate(), objects={"grid": behind}))
    missed.run()
    assert missed.electrode_power("grid") == 0.0
    flat = BeamOptics(
        BeamOpticsConfig(
            grid=GridParams(
                ndim=2,
                num_gridpoints=(11, 11),
                lower_bound=(0.0, 0.0),
                upper_bound=(1e-3, 1e-3),
            ),
            beams=[],
        )
    )
    with pytest.raises(ValueError, match="3D grid"):
        flat.electrode_power("grid")
    with pytest.raises(ValueError, match="3D grid"):
        flat.electron_powers()
