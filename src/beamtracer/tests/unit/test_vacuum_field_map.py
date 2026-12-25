"""The vacuum field of 3D electrodes as a field map."""

from __future__ import annotations

import json

import numpy as np
import pytest
from plasma_data import FieldMap
from scipy import constants

from beamtracer import (
    AdaptiveRefinementParams,
    AxialField,
    BeamOptics,
    BeamOpticsConfig,
    ExtractionPlasma,
    FieldBCs,
    FieldMapParams,
    GridParams,
    ObjectParams,
    RefinementParams,
    Solenoid,
    UniformField,
)
from beamtracer.beamline import FieldRegion, Markers
from beamtracer.config import BeamSpecies3D
from beamtracer.sections import FieldBoundaryCondition

RADIUS, LENGTH, HALF = 3.0e-3, 12.0e-3, 4.0e-3
MASS = constants.atomic_mass


def electrode(start: float, potential: float) -> ObjectParams:
    """A plate with a round hole, 1 mm thick from ``x = start``."""
    return ObjectParams(
        type="aperture3d",
        axis="x",
        center_coords=(0.0, 0.0),
        # off the nodes, so that the mesh is as symmetric as the plate
        vertices=((start, 1.6e-3), (start + 1e-3, 1.6e-3)),
        lower_bound=(start, -HALF - 1e-3, -HALF - 1e-3),
        upper_bound=(start + 1e-3, HALF + 1e-3, HALF + 1e-3),
        bc_type="dirichlet",
        bc_value=potential,
    )


def einzel(h: float = 0.5e-3, half: bool = False, **settings) -> BeamOpticsConfig:
    """An einzel lens, with ``half`` cut at the symmetry plane ``y = 0``."""
    lower = 0.0 if half else -HALF
    wall = FieldBoundaryCondition.neumann(0.0)
    return BeamOpticsConfig(
        grid=GridParams(
            ndim=3,
            num_gridpoints=(
                round(LENGTH / h) + 1,
                round((HALF - lower) / h) + 1,
                round(2 * HALF / h) + 1,
            ),
            lower_bound=(0.0, lower, -HALF),
            upper_bound=(LENGTH, HALF, HALF),
        ),
        objects={
            "first": electrode(2e-3, 0.0),
            "lens": electrode(5.5e-3, 600.0),
            "last": electrode(9e-3, 0.0),
        },
        bcs_field=FieldBCs(
            FieldBoundaryCondition.dirichlet(0.0),
            FieldBoundaryCondition.dirichlet(0.0),
            wall,
            wall,
            wall,
            wall,
        ),
        symmetry_planes=["y_min"] if half else [],
        **settings,
    )


def points(n: int = 400, lower: float = -RADIUS) -> np.ndarray:
    """Random points ``(3, n)`` in the grid, electrodes and their surfaces included."""
    rng = np.random.default_rng(1)
    return np.stack(
        [
            rng.uniform(0.0, LENGTH, n),
            rng.uniform(lower, RADIUS, n),
            rng.uniform(-RADIUS, RADIUS, n),
        ]
    )


@pytest.fixture(scope="module")
def solved() -> BeamOptics:
    """The lens solved without a beam."""
    return BeamOptics(einzel()).run()


def test_the_default_map_is_the_solvers_field(solved: BeamOptics, tmp_path) -> None:
    """Read back from a file, to round-off, next to and inside electrodes too."""
    path = tmp_path / "lens.nc"
    BeamOptics(einzel()).vacuum_field_map().write(path)
    field_map = FieldMap.read(path)

    p = points(4000)
    exact = np.stack(solved.electric_field_at(*p))
    np.testing.assert_allclose(
        field_map.points_function("electric")(p), exact, atol=1e-7 * np.abs(exact).max()
    )
    assert json.loads(field_map.dataset.attrs["electrodes"]) == {
        "first": 0.0,
        "lens": 600.0,
        "last": 0.0,
    }
    np.testing.assert_allclose(
        field_map.dataset.attrs["extent"], [0.0, LENGTH, -HALF, HALF, -HALF, HALF]
    )


def test_trajectories_converge_with_the_maps_spacing(solved: BeamOptics) -> None:
    """A `FieldRegion` with the map follows the one with the solver's field."""
    rng = np.random.default_rng(2)
    n = 50
    position = np.stack(
        [np.zeros(n), rng.uniform(-0.8e-3, 0.8e-3, n), rng.uniform(-0.8e-3, 0.8e-3, n)]
    )
    velocity = np.zeros((3, n))
    velocity[0] = np.sqrt(2 * 1000.0 * constants.e / MASS)
    markers = Markers(position, velocity, np.ones(n), np.zeros(n, dtype=int), ("+",))

    def end(electric) -> np.ndarray:
        region = FieldRegion(
            walls=[], exit=LENGTH, mass=MASS, electric=electric, step=1e-4
        )
        result = region.trace(markers)
        assert len(result.exit) == n
        return result.exit.position[1:]

    exact = end(lambda p: np.stack(solved.electric_field_at(*p)))
    model = BeamOptics(einzel())
    errors = [
        np.abs(end(model.vacuum_field_map(spacing=s)) - exact).max()
        for s in (1e-3, 0.6e-3, 0.4e-3)
    ]
    default = np.abs(end(model.vacuum_field_map()) - exact).max()
    # the lens does something, and the maps resolve it
    lens = np.abs(exact - position[1:]).max()
    assert lens > 1e-4
    assert errors[0] > 2 * errors[1] > 4 * errors[2] and errors[2] < 0.1 * lens
    assert default < 1e-12


def test_particles_next_to_a_surface_read_the_solvers_field(
    solved: BeamOptics,
) -> None:
    """Along the rim of the holes and grazing a face of the middle plate."""
    angle = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    rim = np.stack([np.zeros(12), 1.55e-3 * np.cos(angle), 1.55e-3 * np.sin(angle)])
    speed = np.sqrt(2 * 1000.0 * constants.e / MASS)
    along = np.zeros((3, 12))
    along[0] = speed
    face = np.stack(
        [np.full(12, 5.45e-3), np.full(12, -3e-3), np.linspace(-2e-3, 2e-3, 12)]
    )
    across = np.zeros((3, 12))
    across[0], across[1] = 0.01 * speed, speed
    field_map = BeamOptics(einzel()).vacuum_field_map()

    for position, velocity, step in ((rim, along, 1e-4), (face, across, 2e-5)):
        markers = Markers(
            position, velocity, np.ones(12), np.zeros(12, dtype=int), ("+",)
        )
        ends = []
        for electric in (field_map, lambda p: np.stack(solved.electric_field_at(*p))):
            region = FieldRegion(
                walls=[],
                exit=LENGTH,
                mass=MASS,
                electric=electric,
                step=step,
                max_steps=200,
            )
            result = region.trace(markers)
            ends.append(np.concatenate([result.exit.position, result.lost.position], 1))
        assert ends[0].shape == (3, 12)
        np.testing.assert_allclose(ends[0], ends[1], rtol=0.0, atol=1e-12)


def test_the_vacuum_solve_gets_no_beam(monkeypatch: pytest.MonkeyPatch) -> None:
    """The solve behind the map has no beams, whatever its iteration count."""
    beam = BeamSpecies3D("H+", 100.0, centre=(0.5e-3, 0.0, 0.0), size=(1e-3, 1e-3))
    model = BeamOptics(einzel(beams=[beam]))
    solves = []
    run = BeamOptics.run

    def record(self: BeamOptics) -> BeamOptics:
        solves.append(self.config.beams)
        return run(self)

    monkeypatch.setattr(BeamOptics, "run", record)
    model.vacuum_field_map()
    assert solves == [[]]


def test_a_refined_box_is_exact_away_from_its_faces() -> None:
    """With half the finest cell as spacing."""
    box = RefinementParams(1, (4e-3, -2e-3, -2e-3), (8e-3, 2e-3, 2e-3))
    config = einzel(1e-3, refinement=[box])
    read = (
        BeamOptics(config).vacuum_field_map(spacing=0.25e-3).points_function("electric")
    )
    solved = BeamOptics(config).run()
    p = points(4000)
    faces = zip(p, box.lower, box.upper, strict=True)
    away = np.all(
        [np.minimum(abs(q - a), abs(q - b)) > 0.25e-3 for q, a, b in faces], axis=0
    )
    exact = np.stack(solved.electric_field_at(*p))
    assert away.sum() > 1000
    np.testing.assert_allclose(
        read(p)[:, away], exact[:, away], atol=1e-7 * np.abs(exact).max()
    )


def test_a_beam_does_not_change_the_map() -> None:
    """The map is the same with a strong current, whose own field differs."""
    beam = BeamSpecies3D(
        "H+",
        num_particles=200,
        current_density=2000.0,
        energy=200.0,
        centre=(0.5e-3, 0.0, 0.0),
        size=(1.5e-3,),
        shape="disc",
    )
    with_beam = BeamOptics(einzel(beams=[beam], iterations=2)).run()
    without = BeamOptics(einzel()).run()
    assert np.abs(with_beam.potential - without.potential).max() > 1.0
    a = with_beam.vacuum_field_map().dataset
    b = without.vacuum_field_map().dataset
    for name in ("e_field_x", "e_field_y", "e_field_z"):
        np.testing.assert_array_equal(a[name], b[name])


def test_a_symmetry_plane_is_unfolded(solved: BeamOptics) -> None:
    """The half domain's field and its mirror image, ``E_y`` odd."""
    half = BeamOptics(einzel(half=True))
    field_map = half.vacuum_field_map()
    assert field_map.dataset["y"].values[0] == -HALF
    read = field_map.points_function("electric")
    half.run()
    p = points(4000)
    folded = np.abs(p[1])
    exact = np.stack(half.electric_field_at(p[0], folded, p[2]))
    exact[1] *= np.sign(p[1])
    scale = np.abs(exact).max()
    np.testing.assert_allclose(read(p), exact, atol=1e-7 * scale)
    # the whole domain, solved directly: the solver treats cut edges on a face by a
    # two-point flux, so the two differ by the grid's error next to an electrode
    difference = np.abs(read(p) - np.stack(solved.electric_field_at(*p)))
    assert np.median(difference) < 2e-3 * scale


@pytest.mark.parametrize(
    ("settings", "name"),
    [
        ({"plasma": ExtractionPlasma(5.0, 100.0, 2e-3)}, "plasma"),
        ({"solenoids": [Solenoid(6e-3, 2e-3, 5e-3, 0.1)]}, "solenoids"),
        ({"field_map": FieldMapParams("map.nc")}, "field_map"),
        ({"axial_field": AxialField(0.0, 1.5e-3, (0.1,) * 9)}, "axial_field"),
        (
            {
                "uniform_fields": [
                    UniformField(
                        (0.0, -HALF, -HALF),
                        (LENGTH, HALF, HALF),
                        magnetic=(0.0, 0.0, 0.1),
                    )
                ]
            },
            "uniform_fields",
        ),
        (
            {"adaptive_refinement": AdaptiveRefinementParams()},
            "adaptive_refinement",
        ),
    ],
)
def test_other_fields_are_refused(settings: dict, name: str, tmp_path) -> None:
    """With a message that names the setting."""
    if name == "field_map":
        x = np.linspace(0.0, LENGTH, 3)
        settings = {
            "field_map": FieldMapParams(
                field_map=FieldMap.from_arrays({"x": x}, {"b_field_z": 0.0 * x})
            )
        }
    with pytest.raises(ValueError, match=f"does not take {name}"):
        BeamOptics(einzel(**settings)).vacuum_field_map()


def test_grids_and_spacings_that_are_refused() -> None:
    """2D grids, periodic walls and a spacing of zero."""
    with pytest.raises(ValueError, match="3D grid"):
        BeamOptics(BeamOpticsConfig()).vacuum_field_map()
    with pytest.raises(ValueError, match="positive"):
        BeamOptics(einzel()).vacuum_field_map(spacing=0.0)
    config = einzel()
    periodic = FieldBoundaryCondition.periodic()
    walls = config.bcs_field
    bcs = FieldBCs(
        walls.get_bc("x", "min"),
        walls.get_bc("x", "max"),
        periodic,
        periodic,
        walls.get_bc("z", "min"),
        walls.get_bc("z", "max"),
    )
    with pytest.raises(ValueError, match="periodic"):
        BeamOptics(config.replace(bcs_field=bcs)).vacuum_field_map()
