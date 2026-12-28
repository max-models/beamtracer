"""Adaptive refinement: tags, boxes, the transfer between meshes and the Vlasov iteration."""

from __future__ import annotations

import numpy as np
import pytest

from beamtracer import AdaptiveRefinementParams, BeamOptics, GridParams
from beamtracer.solver import FaceCondition, IonOpticsMesh, IonOpticsPoisson
from beamtracer.solver.adaptive import (
    AdaptiveRefinement,
    adapted_boxes,
    field_variation,
    sample,
)
from beamtracer.solver.mesh3d import IonOpticsMesh3D
from beamtracer.solver.refinement import Refinement, patches_of
from beamtracer.tests.unit.test_beam_optics import _extraction


def test_the_settings_are_checked_and_round_trip() -> None:
    for wrong in (
        {"max_level": 0},
        {"threshold": 0.0},
        {"every": 0},
        {"regrids": 0},
        {"buffer": -1},
        {"efficiency": 0.0},
    ):
        with pytest.raises(ValueError):
            AdaptiveRefinementParams(**wrong)
    config = _extraction(1.0).replace(
        adaptive_refinement={"max_level": 2, "threshold": 0.03}
    )
    assert config.adaptive_refinement == AdaptiveRefinementParams(2, 0.03)
    again = type(config).from_dict(config.to_dict())
    assert again.adaptive_refinement == config.adaptive_refinement
    assert (
        type(config).from_dict(_extraction(1.0).to_dict()).adaptive_refinement is None
    )


def _step_field(edge: float):
    """A field that jumps at ``x = edge`` (2D or 3D points)."""

    def field(x, *rest):
        strength = np.where(x < edge, 0.0, 1.0e5)
        return (strength, *(np.zeros_like(x) for _ in rest))

    return field


def test_cells_where_the_field_changes_are_tagged_and_boxed_near_the_beam() -> None:
    mesh = IonOpticsMesh((41, 21), (0.0, 0.0), 1e-4)
    field = _step_field(2.05e-3)
    variation = field_variation(field, mesh, 0)
    assert variation.shape == (40, 20)
    assert np.flatnonzero(variation.max(axis=1)).tolist() == [20]
    boxes = adapted_boxes(field, mesh, AdaptiveRefinement(buffer=2, min_size=1))
    assert len(boxes) == 1
    box = boxes[0]
    assert box.level == 1
    assert box.lower[0] == pytest.approx(1.8e-3) and box.upper[0] == pytest.approx(
        2.3e-3
    )
    # a beam only near the axis: the box keeps to it
    density = np.zeros(mesh.shape)
    density[:, :4] = 1.0
    (near,) = adapted_boxes(
        field, mesh, AdaptiveRefinement(buffer=2, min_size=1), density=density
    )
    assert near.upper[1] == pytest.approx(0.6e-3)  # the beam's cells and the buffer
    # two levels, the second inside the first; nothing where the field is uniform
    two = adapted_boxes(field, mesh, AdaptiveRefinement(max_level=2, min_size=1))
    assert [b.level for b in two] == [1, 2]
    assert two[0].lower[0] <= two[1].lower[0] and two[1].upper[0] <= two[0].upper[0]
    assert adapted_boxes(lambda x, y: (0 * x, 0 * y), mesh, AdaptiveRefinement()) == []


def test_3d_tags() -> None:
    mesh = IonOpticsMesh3D((21, 9, 9), (0.0, 0.0, 0.0), 1e-4)
    boxes = adapted_boxes(_step_field(1.05e-3), mesh, AdaptiveRefinement(min_size=1))
    assert [b.level for b in boxes] == [1]
    assert len(boxes[0].lower) == 3


@pytest.mark.parametrize("three", [False, True])
def test_a_linear_potential_moves_exactly_between_composite_meshes(three) -> None:
    if three:
        faces = {"x_min": FaceCondition("dirichlet", 0.0)}
        mesh = IonOpticsMesh3D((17, 9, 9), (0.0, 0.0, 0.0), 1e-4, faces=faces)
        old = [Refinement(1, (0.0, 0.0, 0.0), (8e-4, 4e-4, 4e-4))]
        new = [Refinement(1, (4e-4, 2e-4, 0.0), (1.2e-3, 8e-4, 8e-4))]
    else:
        faces = {"x_min": FaceCondition("dirichlet", 0.0)}
        mesh = IonOpticsMesh((17, 9), (0.0, 0.0), 1e-4, faces=faces)
        old = [Refinement(1, (0.0, 0.0), (8e-4, 4e-4))]
        new = [Refinement(1, (4e-4, 2e-4), (1.2e-3, 8e-4))]
    before = IonOpticsPoisson(mesh, refinement=old)
    after = IonOpticsPoisson(mesh, refinement=new)
    weights = np.array([3.0, -2.0, 1.0][: before.coordinates.shape[0]])
    values = weights @ before.coordinates
    moved = sample(before.layout, values, after.coordinates)
    np.testing.assert_allclose(moved, weights @ after.coordinates, rtol=0, atol=1e-15)


@pytest.mark.slow
def test_adaptive_boxes_bring_the_beam_close_to_that_of_a_fine_mesh() -> None:
    """The extraction of the mesh refinement example: one adaptive level.

    The beam's divergence varies by about 0.1 mrad between nearby runs (a trajectory
    near an electrode's edge), so the box only has to take the coarse mesh well towards
    the fine one.
    """
    coarse = _extraction(1.0).replace(iterations=60, tolerance=1e-5)
    grid = coarse.grid
    fine = coarse.replace(
        grid=type(grid)(
            num_gridpoints=(321, 121), lower_bound=grid.lower_bound,
            upper_bound=grid.upper_bound, coordinates=grid.coordinates,
        )
    )  # fmt: skip

    def divergence(model: BeamOptics) -> float:
        return model.beam_moments(7.5e-3).rms_angle

    reference = divergence(BeamOptics(fine).run())
    plain = divergence(BeamOptics(coarse).run())
    model = BeamOptics(
        coarse.replace(adaptive_refinement=AdaptiveRefinementParams())
    ).run()
    layout = model.state.layout
    assert layout.refined
    assert layout.size < 0.2 * fine.grid.num_gridpoints[0] * fine.grid.num_gridpoints[1]
    assert {h["boxes"] for h in model.convergence_history} >= {
        0,
        len(layout.patches) - 1,
    }
    assert abs(divergence(model) - reference) < 0.6 * abs(plain - reference)


def _graded_mesh(**settings) -> IonOpticsMesh:
    """40 cells along x, growing from 0.05 mm to 0.2 mm, by 20 cells of 0.1 mm."""
    nodes = np.concatenate([[0.0], np.cumsum(np.linspace(0.5e-4, 2e-4, 40))])
    return IonOpticsMesh((41, 21), (0.0, 0.0), 1e-4, x_nodes=nodes, **settings)


def test_boxes_follow_a_graded_axis() -> None:
    mesh = _graded_mesh()
    x = mesh.x
    # a jump inside the base cell 30, of 0.165 mm, nearer to its left node
    edge = x[30] + 0.3 * (x[31] - x[30])
    variation = field_variation(_step_field(edge), mesh, 0)
    assert np.flatnonzero(variation.max(axis=1)).tolist() == [30]
    settings = AdaptiveRefinement(buffer=2, min_size=1, max_level=2)
    first, second = adapted_boxes(_step_field(edge), mesh, settings)
    # two cells of the level more on either side of the tagged one
    assert (first.lower[0], first.upper[0]) == (x[28], x[33])
    # the second level counts in halves of the graded cells: the jump is in the left half
    middle = 0.5 * (x[:-1] + x[1:])
    assert second.lower[0] == pytest.approx(x[29], abs=1e-15)
    assert second.upper[0] == pytest.approx(middle[31], abs=1e-15)
    # the patches start and end where the boxes do, their nodes evenly in the base cells
    patches = patches_of(mesh, [first, second])
    for box, patch in zip((first, second), patches[1:], strict=True):
        assert patch.mesh.x[0] == pytest.approx(box.lower[0], abs=1e-15)
        assert patch.mesh.x[-1] == pytest.approx(box.upper[0], abs=1e-15)
    np.testing.assert_allclose(
        patches[2].mesh.x[:5], np.linspace(x[29], x[30], 5), rtol=0, atol=1e-15
    )
    assert adapted_boxes(lambda x, y: (0 * x, 0 * y), mesh, settings) == []


def test_a_linear_potential_moves_exactly_between_graded_meshes() -> None:
    faces = {"x_min": FaceCondition("dirichlet", 0.0)}
    mesh = _graded_mesh(faces=faces)
    x = mesh.x
    old = [Refinement(1, (0.0, 0.0), (x[8], 4e-4))]
    new = [
        Refinement(1, (x[4], 2e-4), (x[40], 8e-4)),
        Refinement(2, (x[6], 3e-4), (x[10], 6e-4)),
    ]
    before = IonOpticsPoisson(mesh, refinement=old)
    after = IonOpticsPoisson(mesh, refinement=new)
    weights = np.array([3.0, -2.0])
    # the coordinates (x, r)
    values = weights[0] * before.layout.x + weights[1] * before.layout.y
    expected = weights[0] * after.layout.x + weights[1] * after.layout.y
    points = np.stack([after.layout.x, after.layout.y])
    moved = sample(before.layout, values, points)
    np.testing.assert_allclose(moved, expected, rtol=0, atol=1e-12 * np.ptp(values))
    # on the last node of a refined box and of the mesh
    ends = np.array([[x[8], x[-1]], [2e-4, mesh.upper[1]]])
    np.testing.assert_allclose(
        sample(before.layout, values, ends), weights @ ends, rtol=1e-12
    )


def test_a_graded_box_gives_its_own_values_up_to_its_last_node() -> None:
    """Values that no other patch and no extrapolation gives: random ones."""
    mesh = _graded_mesh(faces={"x_min": FaceCondition("dirichlet", 0.0)})
    x = mesh.x
    layout = IonOpticsPoisson(
        mesh, refinement=[Refinement(1, (0.0, 0.0), (x[8], 4e-4))]
    ).layout
    values = np.random.default_rng(1).random(layout.size)
    base, box = layout.patches
    # at every node of the box, the last ones included
    nodes = np.meshgrid(box.mesh.x, box.mesh.h * np.arange(box.mesh.shape[1]))
    own = values[box.index].T
    np.testing.assert_allclose(
        sample(layout, values, np.stack([n.ravel() for n in nodes])),
        own.ravel(),
        rtol=1e-12,
    )
    # just past the box: between the base mesh's nodes 8 and 9
    past = np.array([[x[8] + 1e-3 * (x[9] - x[8])], [2 * mesh.h]])
    left, right = values[base.index][8:10, 2]
    expected = left + 1e-3 * (right - left)
    np.testing.assert_allclose(sample(layout, values, past), expected, rtol=1e-9)


def test_the_second_level_follows_cells_narrower_than_half_the_spacing() -> None:
    x = np.concatenate([np.linspace(0.0, 4e-4, 21), 4e-4 + 1e-4 * np.arange(1, 11)])
    mesh = IonOpticsMesh((x.size, 11), (0.0, 0.0), 1e-4, x_nodes=x)
    edge = x[10] + 0.8 * (x[11] - x[10])
    settings = AdaptiveRefinement(buffer=1, min_size=1, max_level=2)
    first, second = adapted_boxes(_step_field(edge), mesh, settings)
    assert (first.lower[0], first.upper[0]) == (x[9], x[12])
    # half a cell on either side of the right half of cell 10
    assert second.lower[0] == pytest.approx(x[10], abs=1e-15)
    assert second.upper[0] == pytest.approx(0.5 * (x[11] + x[12]), abs=1e-15)


def test_adaptive_boxes_improve_the_beam_of_a_graded_mesh() -> None:
    """The extraction on a graded axis, against a uniform mesh of a quarter of its cells."""
    coarse = _extraction(1.0).replace(iterations=60, tolerance=1e-5)
    grid = coarse.grid
    extent = {
        "lower_bound": grid.lower_bound,
        "upper_bound": grid.upper_bound,
        "coordinates": grid.coordinates,
    }
    fine = coarse.replace(grid=GridParams(num_gridpoints=(321, 121), **extent))
    graded = coarse.replace(
        grid=GridParams(
            num_gridpoints=(2, 31),
            x_spacing=[(0.0, 1e-4), (4e-3, 1e-4), (6e-3, 2e-4)],
            **extent,
        )
    )
    adaptive = graded.replace(adaptive_refinement=AdaptiveRefinementParams())
    reference, plain, refined = (
        BeamOptics(config).run() for config in (fine, graded, adaptive)
    )
    assert refined.mesh.graded and refined.state.layout.refined

    def divergence(model: BeamOptics) -> float:
        return model.beam_moments(7.5e-3).rms_angle

    exact = divergence(reference)
    assert abs(divergence(refined) - exact) < 0.6 * abs(divergence(plain) - exact)
