"""The shared sections of the configuration: the grid, the walls and the electrodes.

They read and write the configuration-file forms of picnic's sections of the same names
(``grid``, ``bcs_field``, ``objects``), so a picnic ``BeamOptics`` configuration file
is a beamtracer one. Values are SI: lengths in m, potentials in V. Every one of them
also takes an astropy Quantity (``2.5 * u.mm``) or a string astropy parses
(``"2.5 mm"``, as in a configuration file), converted with `plasma_params.units`.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from dataclasses import dataclass
from functools import reduce
from typing import Any, Literal, TypeAlias

import astropy.units as u
import numpy as np
from plasma_params.units import (
    convert_units,
    to_unit,
    unit_field,
    with_unit,
)

ConfigDict: TypeAlias = dict[str, Any]

FaceType = Literal["dirichlet", "neumann"]

#: The 2D objects an electrode can be, by configuration-file ``type``.
OBJECT_TYPES = (
    "line",
    "rectangle",
    "triangle",
    "polygon",
    "circle",
    "aperture2d",
    "cuboid",
    "sphere",
    "cylinder",
    "tube",
    "cone",
    "emitter_tip",
    "aperture3d",
)


def plain_value(value: Any) -> Any:
    """Return ``value`` with tuples as lists, for a configuration file."""
    if isinstance(value, (tuple, list)):
        return [plain_value(item) for item in value]
    if isinstance(value, dict):
        return {key: plain_value(item) for key, item in value.items()}
    return value


def _is_number(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def _per_axis(value: Any, ndim: int = 2) -> tuple:
    if isinstance(value, (int, float, bool)):
        return (value,) * ndim
    values = tuple(np.asarray(value).ravel().tolist())
    if len(values) != ndim:
        raise ValueError(f"need one value per axis ({ndim}), got {value!r}")
    return values


@dataclass
class GridParams:
    """The grid of nodes: nodes per axis and extent in metres.

    ``ndim`` is 2 or 3. In 2D ``coordinates`` is ``"cartesian"`` (planar, per unit depth)
    or ``"cylindrical"`` (``(x, r)`` with the axis at ``r = 0``); a 3D grid is
    ``"cartesian"``. A scalar ``num_gridpoints`` or bound applies to every axis; the
    bounds are lengths in m, or Quantities or strings such as ``"5 mm"`` (also per axis,
    ``("0 mm", "5 mm")``).

    ``x_spacing`` grades the beam axis of a 2D grid: ``(x, dx)`` pairs [m], the node
    spacing wanted at ``x``, linear between the pairs and constant beyond. The nodes along
    ``x`` then follow it (`patchwork.graded_nodes`), and ``num_gridpoints`` along ``x`` is
    their number; the spacing along ``y`` is that of ``num_gridpoints`` along ``y``.
    ``x_through`` [m] are positions along ``x`` that must be nodes (electrode faces and
    aperture edges), each stretch between them graded on its own.
    """

    ndim: int = 2
    num_gridpoints: Any = 64
    lower_bound: Any = unit_field("m", 0.0)
    upper_bound: Any = unit_field("m", 32.0e-3)
    coordinates: str = "cartesian"
    x_spacing: Any = None
    x_through: Any = ()

    def __post_init__(self) -> None:
        """Convert the bounds to metres, normalize every per-axis value to a tuple."""
        convert_units(self)
        if int(self.ndim) not in (2, 3):
            raise ValueError(
                f"the beam tracer needs a 2D or 3D grid, got ndim={self.ndim}"
            )
        self.ndim = int(self.ndim)
        if self.ndim == 3 and self.coordinates != "cartesian":
            raise ValueError("a 3D grid is cartesian")
        n = self.ndim
        self.num_gridpoints = tuple(int(k) for k in _per_axis(self.num_gridpoints, n))
        self.lower_bound = _per_axis(self.lower_bound, n)
        self.upper_bound = _per_axis(self.upper_bound, n)
        if any(
            hi <= lo for lo, hi in zip(self.lower_bound, self.upper_bound, strict=True)
        ):
            raise ValueError(
                f"upper_bound {self.upper_bound} must exceed lower_bound "
                f"{self.lower_bound} on every axis"
            )
        if self.x_spacing is None and len(np.ravel(self.x_through)):
            raise ValueError("x_through needs x_spacing")
        if self.x_spacing is not None:
            if n != 2:
                raise ValueError("x_spacing grades the x axis of a 2D grid")
            pairs = tuple(
                (float(x), float(dx))
                for x, dx in np.asarray(self.x_spacing, dtype=float)
            )
            if not pairs:
                raise ValueError("x_spacing needs at least one (x, dx) pair")
            self.x_spacing = pairs
            self.x_through = tuple(float(x) for x in np.ravel(self.x_through))
            nodes = self.x_nodes
            assert nodes is not None
            self.num_gridpoints = (nodes.size, self.num_gridpoints[1])

    @property
    def graded(self) -> bool:
        """Whether the x axis is graded (``x_spacing``)."""
        return self.x_spacing is not None

    @property
    def x_nodes(self) -> np.ndarray | None:
        """The node positions along a graded x axis; None for a uniform one."""
        if self.x_spacing is None:
            return None
        from patchwork import graded_nodes

        return graded_nodes(
            self.lower_bound[0],
            self.upper_bound[0],
            self.x_spacing,
            through=self.x_through,
        )

    @property
    def deltas(self) -> list[float]:
        """Return the node spacing along each axis, ``(upper - lower) / (n - 1)``.

        Along a graded x axis the mean spacing.
        """
        return [
            (b1 - b0) / (n - 1)
            for b0, b1, n in zip(
                self.lower_bound, self.upper_bound, self.num_gridpoints, strict=True
            )
        ]

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form (bounds in metres)."""
        return {
            "ndim": self.ndim,
            "num_gridpoints": list(self.num_gridpoints),
            "lower_bound": with_unit(self.lower_bound, "m"),
            "upper_bound": with_unit(self.upper_bound, "m"),
            "coordinates": self.coordinates,
            **(
                {
                    "x_spacing": [list(pair) for pair in self.x_spacing],
                    "x_through": list(self.x_through),
                }
                if self.x_spacing is not None
                else {}
            ),
        }

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> GridParams:
        """Create the grid from its configuration-file entry.

        picnic's entries ``nvel`` and ``domain_decomposition`` are accepted and ignored.
        """
        keys = (
            "ndim",
            "num_gridpoints",
            "lower_bound",
            "upper_bound",
            "coordinates",
            "x_spacing",
            "x_through",
        )
        unknown = set(params) - set(keys) - {"nvel", "domain_decomposition"}
        if unknown:
            raise KeyError(f"unknown grid entries {sorted(unknown)}")
        return cls(**{key: params[key] for key in keys if key in params})


class SymbolicSpaceFunction:
    """A number or a symbolic expression of ``x``, ``y`` (and ``z``, ``t``) in SI units.

    ``unit`` scales the value (``"kV"``: the expression is in kilovolts); ``variables``
    gives the units of the coordinates in the expression, e.g. ``{"y": {"unit": "mm"}}``.
    Expressions are parsed with sympy. ``expression`` may also be an astropy Quantity,
    e.g. ``5 * u.kV``: a constant, converted to ``unit`` (or kept in its own unit
    without one).
    """

    def __init__(
        self,
        expression: float | str,
        unit: str | None = None,
        variables: Mapping[str, Any] | None = None,
    ) -> None:
        """Parse the expression and its units."""
        if isinstance(expression, u.Quantity):
            if unit is None:
                unit = str(expression.unit)
            expression = to_unit(expression, unit, "value")
        self._expression = expression
        self._unit = unit
        self._variables = None if variables is None else dict(variables)
        self._factor = 1.0 if not unit else float(u.Quantity(1.0, unit).si.value)
        self._si_factors = {"x": 1.0, "y": 1.0, "z": 1.0, "t": 1.0}
        for name, variable in (self._variables or {}).items():
            if name not in self._si_factors:
                raise ValueError(f"unknown variable {name!r} (x, y, z, t)")
            self._si_factors[name] = 1.0 / float(
                u.Quantity(1.0, variable["unit"]).si.value
            )
        if self._variables is None and _is_number(expression):
            value = float(expression)
            # a constant, like sympy's lambdify of a number
            self._f = lambda x, y, z, t: value
        else:
            import sympy as sp

            symbols = sp.symbols("x y z t")
            self._f = sp.lambdify(symbols, sp.sympify(expression), modules=["numpy"])

    def evaluate(
        self, x: Any = None, y: Any = None, z: Any = None, t: Any = None
    ) -> Any:
        """Evaluate the value at the points ``(x, y, z)`` and time ``t`` [SI]."""
        factors = self._si_factors

        def scaled(value: Any, name: str) -> Any:
            return None if value is None else value * factors[name]

        return (
            self._f(
                scaled(x, "x"),
                scaled(y, "y"),
                scaled(z, "z"),
                0.0 if t is None else t * factors["t"],
            )
            * self._factor
        )

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form (``value`` or ``func``)."""
        if self._variables is None and _is_number(self._expression):
            return {"value": with_unit(float(self._expression), self._unit or "")}
        func: ConfigDict = {"expression": str(self._expression), "unit": self._unit}
        if self._variables is not None:
            func["variables"] = self._variables
        return {"func": func}

    @classmethod
    def from_dict(
        cls, params: Mapping[str, Any], unit: str = "V"
    ) -> SymbolicSpaceFunction:
        """Create the value from ``{"value": ...}`` or ``{"func": {...}}``.

        A value is a number in ``unit`` or a quantity such as ``"5 kV"``, converted
        to ``unit``.
        """
        if "value" in params:
            if "unit" in params:
                raise ValueError(
                    "write the value of a field boundary with its unit, e.g. "
                    "value: 5 kV"
                )
            return cls(to_unit(params["value"], unit, "value"), unit)
        if "func" in params:
            func = params["func"]
            return cls(func["expression"], func.get("unit"), func.get("variables"))
        raise ValueError("a field boundary needs a value or a func")


class FaceProfile:
    """A face value tabulated along one coordinate, linear between the points.

    ``coordinate`` is the axis the value varies along on the face (``"x"``, ``"y"`` or
    ``"z"``), ``points`` [m] the increasing positions on it and ``values`` the values
    there in ``unit``; beyond the ends the value of the nearer end. It hands a
    potential computed elsewhere to a face, such as the potential of a PIC run on the
    plane where the beam optics starts (``picnic.coupling.BeamOpticsCoupling``).
    """

    def __init__(
        self,
        coordinate: str,
        points: Any,
        values: Any,
        unit: str | None = "V",
    ) -> None:
        """Check and store the table."""
        if coordinate not in ("x", "y", "z"):
            raise ValueError(f"a profile varies along x, y or z, got {coordinate!r}")
        points = np.asarray(points, dtype=float).ravel()
        values = np.asarray(values, dtype=float).ravel()
        if points.size < 2 or points.shape != values.shape:
            raise ValueError("a profile needs two or more points, one value each")
        if np.any(np.diff(points) <= 0.0):
            raise ValueError("the points of a profile must increase")
        self.coordinate = coordinate
        self.points = points
        self.values = values
        self.unit = unit
        self._factor = 1.0 if not unit else float(u.Quantity(1.0, unit).si.value)

    def evaluate(
        self, x: Any = None, y: Any = None, z: Any = None, t: Any = None
    ) -> Any:
        """Return the value [SI] at the points, interpolated along `coordinate`."""
        position = {"x": x, "y": y, "z": z}[self.coordinate]
        if position is None:
            raise ValueError(f"the profile needs the {self.coordinate} coordinate")
        position = np.asarray(position, dtype=float)
        return np.interp(position, self.points, self.values) * self._factor

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, ``{"profile": {...}}``."""
        return {
            "profile": {
                "coordinate": self.coordinate,
                "points": self.points.tolist(),
                "values": self.values.tolist(),
                "unit": self.unit,
            }
        }

    @classmethod
    def from_dict(cls, params: Mapping[str, Any], unit: str = "V") -> FaceProfile:
        """Create the profile from ``{coordinate, points [m], values, unit}``."""
        return cls(
            params["coordinate"],
            params["points"],
            params["values"],
            params.get("unit", unit),
        )


class Periodic:
    """A periodic face: the axis wraps to the opposite face. It has no value."""

    bc_type = "periodic"

    def evaluate(self, *args: Any, **kwargs: Any) -> Any:
        """Raise: a periodic face has no value to evaluate."""
        raise ValueError("a periodic boundary condition has no value")

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form."""
        return {"type": "periodic"}


class FieldBoundaryCondition:
    """A Dirichlet (potential) or Neumann (normal derivative) condition on a face."""

    def __init__(
        self, bc_type: FaceType, value: SymbolicSpaceFunction | FaceProfile | None
    ) -> None:
        """Store the type and the value."""
        if bc_type not in ("dirichlet", "neumann"):
            raise ValueError(
                f"the beam tracer's faces are dirichlet or neumann, got {bc_type!r}"
            )
        assert value is not None
        self._bc_type: FaceType = bc_type
        self._value = value

    @staticmethod
    def periodic() -> Periodic:
        """Return a periodic face condition (allowed on a 3D grid's y and z axes)."""
        return Periodic()

    @staticmethod
    def dirichlet(
        value: float | str = 0.0, unit: str = "V", variables: Mapping | None = None
    ) -> FieldBoundaryCondition:
        """Return a Dirichlet condition: a potential or an expression of x, y.

        ``value`` is a number or an expression in ``unit``, or a Quantity such as
        ``5 * u.kV``.
        """
        return FieldBoundaryCondition(
            "dirichlet", SymbolicSpaceFunction(value, unit, variables)
        )

    @staticmethod
    def neumann(
        normal_derivative: float | str = 0.0,
        unit: str = "V/m",
        variables: Mapping | None = None,
    ) -> FieldBoundaryCondition:
        """Return a Neumann condition on the normal derivative of the potential.

        ``normal_derivative`` is a number or an expression in ``unit``, or a Quantity
        such as ``1 * u.kV / u.mm``.
        """
        return FieldBoundaryCondition(
            "neumann", SymbolicSpaceFunction(normal_derivative, unit, variables)
        )

    @staticmethod
    def profile(
        coordinate: str, points: Any, values: Any, unit: str = "V"
    ) -> FieldBoundaryCondition:
        """Return a Dirichlet condition tabulated along ``coordinate`` (`FaceProfile`).

        ``points`` [m] increase; ``values`` are in ``unit``, one per point.
        """
        return FieldBoundaryCondition(
            "dirichlet", FaceProfile(coordinate, points, values, unit)
        )

    @property
    def bc_type(self) -> FaceType:
        """Return ``"dirichlet"`` or ``"neumann"``."""
        return self._bc_type

    @property
    def value(self) -> SymbolicSpaceFunction | FaceProfile:
        """Return the value of the condition."""
        return self._value

    def evaluate(
        self, x: Any = None, y: Any = None, z: Any = None, t: Any = None
    ) -> Any:
        """Evaluate the value at the points ``(x, y)``."""
        return self._value.evaluate(x=x, y=y, z=z, t=t)


class FieldBCs:
    """The conditions on the faces of the grid: four in 2D, six with ``z`` in 3D."""

    def __init__(
        self,
        x_lower: Any,
        x_upper: Any,
        y_lower: Any,
        y_upper: Any,
        z_lower: Any = None,
        z_upper: Any = None,
    ) -> None:
        """Store the faces; the ``z`` ones only for a 3D grid (both or neither)."""
        self._bc = {
            "x": {"min": x_lower, "max": x_upper},
            "y": {"min": y_lower, "max": y_upper},
        }
        if (z_lower is None) != (z_upper is None):
            raise ValueError("give both z faces or neither")
        if z_lower is not None:
            self._bc["z"] = {"min": z_lower, "max": z_upper}
        for axis, sides in self._bc.items():
            lower, upper = sides["min"], sides["max"]
            if isinstance(lower, Periodic) != isinstance(upper, Periodic):
                raise ValueError(f"axis {axis} is periodic on both faces or neither")

    @property
    def periodic_axes(self) -> tuple[bool, ...]:
        """Whether each axis is periodic (True for both faces of an axis)."""
        return tuple(
            isinstance(self._bc[axis]["min"], Periodic)
            for axis in ("x", "y", "z")
            if axis in self._bc
        )

    @property
    def has_z(self) -> bool:
        """Whether the ``z`` faces are given (a 3D grid)."""
        return "z" in self._bc

    @staticmethod
    def grounded(ndim: int = 2) -> FieldBCs:
        """Return 0 V on every face of a ``ndim``-dimensional grid."""
        zero = FieldBoundaryCondition.dirichlet(0.0)
        return FieldBCs(*([zero] * (2 * ndim)))

    def get_bc(self, dir: str, side: str) -> FieldBoundaryCondition:
        """Return the condition of one side (``"min"``, ``"max"``) of one axis."""
        return self._bc[dir][side]

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form, the inverse of `from_dict`."""
        params: ConfigDict = {}
        for axis, sides in self._bc.items():
            lower = sides["min"]
            if isinstance(lower, Periodic):
                params[axis] = {"type": "periodic"}
                continue
            entry: ConfigDict = {"type": lower.bc_type}
            for key, bc in sides.items():
                side = bc.value.to_dict()
                if bc.bc_type != lower.bc_type:
                    side["type"] = bc.bc_type
                entry[key] = side["value"] if list(side) == ["value"] else side
            params[axis] = entry
        return params

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> FieldBCs:
        """Create the faces from ``{axis: {"type", "min": ..., "max": ...}}``.

        A side is a value (``5 kV``, or a number in V, V/m for Neumann),
        ``{value: ..., type: ...}`` for a side of another type, or
        ``{func: {expression, unit, variables}}`` for an expression of x and y, or
        ``{profile: {coordinate, points, values, unit}}`` for a tabulated value
        (`FaceProfile`)::

            x: {type: dirichlet, min: 0 V, max: 5 kV}
        """
        faces: dict[str, Any] = {}
        for axis in ("x", "y", "z"):
            if axis not in params:
                if axis == "z":
                    continue  # a 2D grid
                raise ValueError(f"field boundaries need the {axis!r} axis")
            item = params[axis]
            axis_type = item.get("type")
            if axis_type == "periodic":
                faces[f"{axis}_lower"] = Periodic()
                faces[f"{axis}_upper"] = Periodic()
                continue
            for key, name in (("min", "lower"), ("max", "upper")):
                side = item[key]
                if not isinstance(side, Mapping):
                    side = {"value": side}  # a bare value, e.g. ``min: 5 kV``
                bc_type = side.get("type", axis_type)
                if bc_type is None:
                    raise ValueError(f"field boundary '{axis}/{key}' needs a type")
                unit = "V/m" if bc_type == "neumann" else "V"
                value = (
                    FaceProfile.from_dict(side["profile"], unit)
                    if "profile" in side
                    else SymbolicSpaceFunction.from_dict(side, unit)
                )
                faces[f"{axis}_{name}"] = FieldBoundaryCondition(bc_type, value)
        return cls(**faces)


#: The geometry entries each shape type takes (simgeometry's constructor arguments).
_OBJECT_ARGUMENTS = {
    "line": ("midpoint", "side_lengths"),
    "rectangle": ("midpoint", "side_lengths"),
    "triangle": ("vertices",),
    "polygon": ("vertices",),
    "circle": ("midpoint", "radius"),
    "aperture2d": ("axis", "position", "vertices"),
    "cuboid": ("midpoint", "side_lengths"),
    "sphere": ("midpoint", "radius"),
    "cylinder": ("start", "end", "radius"),
    "tube": ("start", "end", "inner_radius", "outer_radius"),
    "cone": ("start", "end", "start_radius", "end_radius"),
    "emitter_tip": ("axis", "position", "base", "apex", "apex_radius", "half_angle"),
    "aperture3d": ("axis", "center_coords", "vertices", "lower_bound", "upper_bound"),
}

#: The geometry entries of a shape, in the order of `ShapeParams`.
_GEOMETRY = (
    "vertices",
    "midpoint",
    "side_lengths",
    "radius",
    "axis",
    "position",
    "start",
    "end",
    "inner_radius",
    "outer_radius",
    "start_radius",
    "end_radius",
    "base",
    "apex",
    "apex_radius",
    "half_angle",
    "center_coords",
    "lower_bound",
    "upper_bound",
)

#: The shapes of a 3D grid (the others are 2D).
OBJECT_TYPES_3D = ("cuboid", "sphere", "cylinder", "tube", "cone", "aperture3d")


@dataclass
class ShapeParams:
    """One simgeometry shape of an electrode, without a potential.

    ``type`` is one of `OBJECT_TYPES`; the geometry entries are those of the
    simgeometry class, lengths in m (or Quantities, or strings such as
    ``"2.5 mm"``). An electrode of several shapes, `ObjectParams.union`, lists
    them.
    """

    type: str
    vertices: Any = unit_field("m", None)
    midpoint: Any = unit_field("m", None)
    side_lengths: Any = unit_field("m", None)
    radius: float | None = unit_field("m", None)
    axis: int | str | None = None
    position: float | None = unit_field("m", None)
    start: Any = unit_field("m", None)
    end: Any = unit_field("m", None)
    inner_radius: float | None = unit_field("m", None)
    outer_radius: float | None = unit_field("m", None)
    start_radius: float | None = unit_field("m", None)
    end_radius: float | None = unit_field("m", None)
    base: float | None = unit_field("m", None)
    apex: float | None = unit_field("m", None)
    apex_radius: float | None = unit_field("m", None)
    half_angle: float | None = unit_field("deg", None)
    center_coords: Any = unit_field("m", None)
    lower_bound: Any = unit_field("m", None)
    upper_bound: Any = unit_field("m", None)

    def __post_init__(self) -> None:
        """Convert the lengths to metres and check the type."""
        convert_units(self)
        if self.type not in OBJECT_TYPES:
            raise ValueError(
                f"shape type must be one of {OBJECT_TYPES}, got {self.type!r}"
            )

    def arguments(self) -> dict[str, Any]:
        """Return the simgeometry constructor arguments of the shape."""
        return {name: getattr(self, name) for name in _OBJECT_ARGUMENTS[self.type]}

    def build(self, bc: Any = None) -> Any:
        """Return the simgeometry object (with ``contains_points``)."""
        from simgeometry.objects import (
            Aperture2D,
            Aperture3D,
            Circle,
            Cone,
            Cuboid,
            Cylinder,
            EmitterTip2D,
            Line,
            Polygon,
            Rectangle,
            Sphere,
            Triangle,
            Tube,
        )

        classes = {
            "line": Line,
            "rectangle": Rectangle,
            "triangle": Triangle,
            "polygon": Polygon,
            "circle": Circle,
            "aperture2d": Aperture2D,
            "cuboid": Cuboid,
            "sphere": Sphere,
            "cylinder": Cylinder,
            "tube": Tube,
            "cone": Cone,
            "emitter_tip": EmitterTip2D,
            "aperture3d": Aperture3D,
        }
        return classes[self.type](**self.arguments(), bc=bc)

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form (lengths in m)."""
        params: ConfigDict = {"type": self.type}
        if self.axis is not None:
            params["axis"] = self.axis
        for key in _GEOMETRY:
            if key == "axis":
                continue
            value = getattr(self, key)
            if value is not None:
                params[key] = with_unit(value, "deg" if key == "half_angle" else "m")
        return params

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> ShapeParams:
        """Create the shape from its configuration-file entry (``bc`` is ignored)."""
        return cls(
            type=params["type"],
            axis=params.get("axis"),
            **{name: params.get(name) for name in _GEOMETRY if name != "axis"},
        )


@dataclass
class ObjectParams:
    """An electrode: a simgeometry object held at a potential (``bc_type="dirichlet"``).

    ``type`` is one of `OBJECT_TYPES`; the geometry entries are those of the
    simgeometry class, lengths in m. ``bc_value`` is the potential in V (the
    normal derivative in V/m for ``bc_type="neumann"``). Each takes a Quantity or a
    string such as ``"2.5 mm"`` or ``"5 kV"`` too. ``type="union"`` is an electrode of several
    shapes at one potential, the `ShapeParams` (or their configuration-file
    entries) in ``shapes``, e.g. a tube with rounded ends from a rectangle and two
    circles; see `union`. It is one electrode for the field, the hits and the
    diagnostics.
    """

    type: str
    bc_type: str
    bc_value: float | None = None
    vertices: Any = unit_field("m", None)
    midpoint: Any = unit_field("m", None)
    side_lengths: Any = unit_field("m", None)
    radius: float | None = unit_field("m", None)
    axis: int | str | None = None
    position: float | None = unit_field("m", None)
    start: Any = unit_field("m", None)
    end: Any = unit_field("m", None)
    inner_radius: float | None = unit_field("m", None)
    outer_radius: float | None = unit_field("m", None)
    start_radius: float | None = unit_field("m", None)
    end_radius: float | None = unit_field("m", None)
    base: float | None = unit_field("m", None)
    apex: float | None = unit_field("m", None)
    apex_radius: float | None = unit_field("m", None)
    half_angle: float | None = unit_field("deg", None)
    center_coords: Any = unit_field("m", None)
    lower_bound: Any = unit_field("m", None)
    upper_bound: Any = unit_field("m", None)
    shapes: list[ShapeParams] | None = None

    def __post_init__(self) -> None:
        """Convert the lengths and the potential, check the type, read the shapes."""
        convert_units(self)
        self.bc_value = to_unit(self.bc_value, self.bc_unit, "bc_value")
        if self.type == "union":
            if not self.shapes:
                raise ValueError("a union needs at least one shape")
            given = {name for name in _GEOMETRY if getattr(self, name) is not None}
            if given:
                raise ValueError(
                    f"the geometry of a union is in its shapes, got {sorted(given)}"
                )
            self.shapes = [
                shape
                if isinstance(shape, ShapeParams)
                else ShapeParams.from_dict(shape)
                for shape in self.shapes
            ]
            return
        if self.type not in OBJECT_TYPES:
            raise ValueError(
                f"object type must be one of {OBJECT_TYPES} or 'union', "
                f"got {self.type!r}"
            )
        if self.shapes is not None:
            raise ValueError(f"only a union has shapes, not a {self.type!r}")

    @property
    def bc_unit(self) -> str:
        """Return the unit of ``bc_value``: V/m for Neumann, V otherwise."""
        return "V/m" if self.bc_type == "neumann" else "V"

    @classmethod
    def union(
        cls,
        shapes: list[ShapeParams],
        bc_value: float,
        bc_type: str = "dirichlet",
    ) -> ObjectParams:
        """Return one electrode made of ``shapes``, all at ``bc_value``."""
        return cls(type="union", bc_type=bc_type, bc_value=bc_value, shapes=shapes)

    @property
    def shape_list(self) -> list[ShapeParams]:
        """Return the shapes of the electrode: those of a union, else its own."""
        if self.shapes is not None:
            return list(self.shapes)
        geometry = {name: getattr(self, name) for name in _GEOMETRY}
        return [ShapeParams(self.type, **geometry)]

    def build(self) -> Any:
        """Return the simgeometry object (with ``contains_points``).

        A union is simgeometry's Boolean union (``|``) of its shapes.
        """
        objects = [shape.build(bc=self.bc_value) for shape in self.shape_list]
        return reduce(operator.or_, objects)

    def get_filtered_obj_params(self) -> dict[str, Any]:
        """Return the simgeometry constructor arguments of the object, with ``bc``.

        A union has none: build it with `build`.
        """
        if self.type == "union":
            raise ValueError("a union has no constructor arguments; use build()")
        arguments = self.shape_list[0].arguments()
        arguments["bc"] = self.bc_value
        return arguments

    def to_dict(self) -> ConfigDict:
        """Return the configuration-file form (lengths in m, the potential in V)."""
        if self.shapes is not None:
            params: ConfigDict = {
                "type": self.type,
                "shapes": [shape.to_dict() for shape in self.shapes],
            }
        else:
            params = self.shape_list[0].to_dict()
        key = "normal_derivative" if self.bc_type == "neumann" else "potential"
        params["bc"] = {
            "type": self.bc_type,
            key: with_unit(self.bc_value, self.bc_unit),
        }
        return params

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> ObjectParams:
        """Create the object from its configuration-file entry.

        A ``"union"`` lists the entries of its shapes (without ``bc``) in ``shapes``.
        """
        bc_type = params["bc"]["type"]
        key = "normal_derivative" if bc_type == "neumann" else "potential"
        if key not in params["bc"]:
            raise ValueError(f"an object with a {bc_type!r} condition needs bc.{key}")
        bc_value = params["bc"][key]
        if params["type"] == "union":
            return cls.union(
                [ShapeParams.from_dict(shape) for shape in params["shapes"]],
                bc_value,
                bc_type,
            )
        shape = ShapeParams.from_dict(params)
        geometry = {name: getattr(shape, name) for name in _GEOMETRY}
        return cls(type=shape.type, bc_type=bc_type, bc_value=bc_value, **geometry)
