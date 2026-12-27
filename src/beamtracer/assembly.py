"""The whole grid assembled: every aperture's own beamlet, aimed with all that turns it.

`whole_grid` puts the parts of a grid of apertures together:

- the state of every aperture from a `beamtracer.apertures.SourceMap` (its current
  density, its electron ratio, ...), and the current its beamlet carries;
- the beamlet of that state from a `beamtracer.apertures.BeamletLibrary`;
- the push of its neighbours, the kernel of `beamtracer.neighbours.NeighbourKernel` times
  their currents, and the pull of the closed apertures in the plate around its group;
- the steering of the perturbations of its own aperture (offsets, the fields of magnets),
  through the coefficients of a `beamtracer.steering.SteeringResponse`.

The kicks become the aim of each beamlet in an `beamtracer.beamline.ApertureGrid`, whose
markers are the beam the rest of the beamline (`FieldRegion`, `Duct`, `Calorimeter`)
takes. `GridBeam.cancelling_offsets` answers the design question the other way round: the
aperture offsets that cancel the kicks, from the same coefficients.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import xarray as xr
from methodcard import method

from beamtracer.apertures import BeamletLibrary, SourceMap
from beamtracer.beamline import ApertureGrid, Markers
from beamtracer.neighbours import NeighbourKernel
from beamtracer.steering import CENTROID, SteeringResponse

__all__ = ["GridBeam", "whole_grid"]

#: The causes of the kicks besides the perturbations, which go by their own names.
NEIGHBOURS, PLATE = "neighbours", "plate"


@dataclass
@method(
    equations={
        "aim": r"\mathbf s_i = -\frac{\mathbf c_i}{\mathbf f} + \mathbf s_{\mathrm{steer}, i} + \sum_\mathrm{causes} \Delta\mathbf s_i",
        "kick": r"\Delta c_i = \sum_{j \ne i} K(\mathbf m_i - \mathbf m_j)\, I_j + \sum_{s \notin \mathrm{group}} M(\mathbf m_i - \mathbf s) + \sum_p \frac{\partial c}{\partial p}\, p_i",
        "offsets": r"\begin{pmatrix} \partial y' / \partial o_y & \partial y' / \partial o_z \\ \partial z' / \partial o_y & \partial z' / \partial o_z \end{pmatrix} \begin{pmatrix} o_{y,i} \\ o_{z,i} \end{pmatrix} = -\Delta\mathbf s_i^\mathrm{other}",
    },
    assumptions=(
        r"first order: the kicks of all causes add, and none changes a beamlet's shape or current; the coupling of an offset with the pushes (second order) is left out",
        r"a kick of position $(\Delta y, \Delta z)$ moves the beamlet, its slope kick turns it; the aim the grid's curvature gives stays that of the aperture",
        r"the apertures of a group lie on the kernel's lattice; groups are further apart than the kernel's reach and do not push each other",
    ),
)
class GridBeam:
    """The beam of a whole grid: each aperture's beamlet and where it is aimed.

    Attributes:
        grid: The apertures with their kicks: the centres moved by the position kicks,
            the steering with the slope kicks added.
        beamlets: The beamlet of every aperture about the ``x`` axis, in the order of the
            grid's centres (to be placed by ``grid``).
        data: Per aperture (dim ``aperture``): its ``y`` and ``z``, ``group``, the
            state fields, ``current`` (A), ``power`` (W), ``divergence_y`` and
            ``divergence_z`` (rms angles of its beamlet, rad), ``aim_y`` and ``aim_z``
            (the slopes of its axis), and ``kick`` over ``cause`` and ``component``
            (`beamtracer.steering.CENTROID`). With a library that has electrodes also
            ``electrode_power`` over ``electrode`` (W): what the electrons of the
            aperture put on each of them.
    """

    grid: ApertureGrid
    beamlets: list[Markers]
    data: xr.Dataset

    def markers(self) -> Markers:
        """The whole beam: every aperture's beamlet placed at its aperture and aim."""
        return self.grid.markers(self.beamlets)

    def cancelling_offsets(
        self,
        response: SteeringResponse,
        names: Sequence[str] = ("offset_y", "offset_z"),
    ) -> dict[str, np.ndarray]:
        """The aperture offsets that cancel the slope kicks of every other cause.

        ``names`` are the two perturbations of ``response`` that move an aperture in
        ``y`` and in ``z``; their own kicks in `data`, if any, are not counted, so the
        result replaces them. Returns ``{name: (M,) offsets}``, to pass to `whole_grid`
        as perturbations. First order: the offsets also change the pushes on the moved
        beamlets, by the product of the offset and the current, which this leaves out.
        """
        if len(names) != 2:
            raise ValueError("cancelling_offsets needs the offsets in y and in z")
        unknown = [n for n in names if n not in response.names]
        if unknown:
            raise KeyError(f"no response to {unknown}; known: {response.names}")
        columns = [response.names.index(name) for name in names]
        matrix = response.first[np.ix_([1, 3], columns)]
        if abs(np.linalg.det(matrix)) <= 1e-12 * np.abs(matrix).max() ** 2:
            raise ValueError(
                f"the offsets {tuple(names)} do not steer in y and z apart"
            )
        kick = self.data["kick"]
        other = [c for c in kick.cause.values if c not in names]
        slopes = kick.sel(cause=other, component=["y_slope", "z_slope"]).sum("cause")
        offsets = np.linalg.solve(
            matrix, -slopes.transpose("component", "aperture").values
        )
        return {name: offsets[k] for k, name in enumerate(names)}


def _group_kicks(
    kernel: NeighbourKernel,
    layout: ApertureGrid,
    groups: np.ndarray,
    currents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(4, M)`` the neighbours' pushes and the plate's pulls, group by group."""
    pushes, pulls = np.zeros((4, len(layout))), np.zeros((4, len(layout)))
    for label in np.unique(groups):
        members = np.flatnonzero(groups == label)
        group = ApertureGrid(layout.centres[:, members])
        pushes[:, members] = kernel.kicks(group, currents[members])
        pulls[:, members] = kernel.edge_kicks(group)
    return pushes, pulls


def whole_grid(
    layout: ApertureGrid,
    source: SourceMap,
    library: BeamletLibrary,
    area: Any,
    kernel: NeighbourKernel | None = None,
    response: SteeringResponse | None = None,
    perturbations: Mapping[str, Any] | None = None,
    groups: Sequence[int] | None = None,
    density: str = "current_density",
    method: str = "mapped",
) -> GridBeam:
    """Assemble the beam of a whole grid from the models of one aperture.

    Args:
        layout: The apertures: their centres and the aim of the grid's curvature and
            steering, as without any kick.
        source: The state of every aperture; it has every field the library is
            tabulated over, and the current density ``density`` (A/m^2).
        library: The beamlet of a state (`BeamletLibrary.beamlet` with ``method``).
        area: The emitting area of an aperture (m^2, or a Quantity): with the current
            density, the current of its beamlet, which the kernel takes.
        kernel: The neighbours' pushes and the plate's pulls, or none.
        response: The steering coefficients of the ``perturbations``.
        perturbations: ``{name: (M,) values}`` per aperture (a scalar for all), each a
            perturbation of ``response`` (an offset in m, a field integral, ...).
        groups: ``(M,)`` the group of each aperture: the kernel acts within a group, and
            the plate surrounds each group. All one group if not given.
        density: The field of ``source`` that is the current density.
        method: How the library gives a beamlet between its points (``"mapped"`` or
            ``"mixture"``).

    Returns the `GridBeam`: its `GridBeam.markers` are the beam after the grids. An
    aperture with a current density of 0 is switched off: its electrons put no power on
    the electrodes.
    """
    count = len(layout)
    states = source.states(layout)
    missing = [name for name in library.names if name not in states]
    if missing:
        raise KeyError(f"the source map has no field {missing} the library needs")
    currents = source.current(layout, area, density=density)
    label = np.zeros(count, dtype=np.int64) if groups is None else np.asarray(groups)
    if label.shape != (count,):
        raise ValueError(f"groups needs one label for each of {count} apertures")
    perturbations = dict(perturbations or {})
    if perturbations and response is None:
        raise ValueError("perturbations need the steering response")
    beamlets, power, divergence = [], np.zeros(count), np.zeros((2, count))
    electrode_power = np.zeros((count, len(library.electrodes)))
    for index in range(count):
        state = {name: float(states[name][index]) for name in library.names}
        beamlets.append(library.beamlet(state, method))
        moments = library.moments(state)
        power[index] = moments["power"]
        divergence[:, index] = np.sqrt(np.diag(moments["covariance"])[[1, 3]])
        if currents[index] != 0.0:
            electrode_power[index] = list(library.electrode_power(state).values())
    kicks: dict[str, np.ndarray] = {}
    if kernel is not None:
        kicks[NEIGHBOURS], kicks[PLATE] = _group_kicks(kernel, layout, label, currents)
    for name, values in perturbations.items():
        assert response is not None
        if name not in response.names:
            raise KeyError(f"no response to {name!r}; known: {response.names}")
        p = np.broadcast_to(np.asarray(values, dtype=float), (count,))
        kicks[name] = response.first[:, [response.names.index(name)]] * p[None, :]
    total = sum(kicks.values(), np.zeros((4, count)))
    shift = total[[0, 2]]
    focal = np.array(layout.focal_length)[:, None]
    assert layout.steering is not None
    grid = ApertureGrid(
        layout.centres + shift,
        focal_length=layout.focal_length,
        # the moved beamlet keeps the aim of its aperture: undo the curvature's change
        steering=layout.steering + total[[1, 3]] + shift / focal,
    )
    y, z = layout.centres
    data = xr.Dataset(
        {
            **{
                name: ("aperture", np.asarray(v, dtype=float))
                for name, v in states.items()
            },
            "current": ("aperture", currents, {"units": "A"}),
            "power": ("aperture", power, {"units": "W"}),
            "divergence_y": ("aperture", divergence[0], {"units": "rad"}),
            "divergence_z": ("aperture", divergence[1], {"units": "rad"}),
            "aim_y": ("aperture", grid.slopes[0], {"units": "rad"}),
            "aim_z": ("aperture", grid.slopes[1], {"units": "rad"}),
            "kick": (
                ("cause", "component", "aperture"),
                np.array(list(kicks.values())).reshape(len(kicks), 4, count),
            ),
        },
        coords={
            "aperture": np.arange(count),
            "y": ("aperture", y, {"units": "m"}),
            "z": ("aperture", z, {"units": "m"}),
            "group": ("aperture", label),
            "cause": list(kicks),
            "component": list(CENTROID),
        },
    )
    if library.electrodes:  # netCDF 3 reads no dimension of length 0 back
        data = data.assign_coords(electrode=np.array(library.electrodes, dtype=str))
        data["electrode_power"] = (
            ("aperture", "electrode"),
            electrode_power,
            {"units": "W"},
        )
    return GridBeam(grid, beamlets, data)
