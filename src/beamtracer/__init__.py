"""Steady ion beams in a self-consistent field: extraction, acceleration, charge changes.

`BeamOptics` traces a beam self-consistently (a Vlasov iteration of field
solve, trajectory tracing and space-charge deposition) in planar or cylindrical
geometry, from the plasma it is extracted from through electrodes and solenoids;
`BeamOpticsConfig` describes the run; imposed E and B fields come from the
shared netCDF field maps of takeout (`takeout.FieldMap`, `FieldMapParams`). `beamtracer.neutralizer` couples the
traced beam to the plasma of a neutralizer, and `beamtracer.solver` holds the
numerics.
"""

from importlib.metadata import PackageNotFoundError, version

import scope_profiler as sp

from beamtracer._profiling import PROFILE_TAGS
from beamtracer.config import (
    AdaptiveRefinementParams,
    AxialField,
    BeamOpticsConfig,
    BeamSpecies,
    ChargeChangingParams,
    ExtractionPlasma,
    FieldMapParams,
    FragmentationParams,
    NegativeExtractionPlasma,
    ParticleBeam,
    RefinementParams,
    Solenoid,
    SpaceChargeCompensation,
    UniformField,
    VolumeSource,
)
from beamtracer.model import BeamOptics
from beamtracer.sections import (
    FaceProfile,
    FieldBCs,
    FieldBoundaryCondition,
    GridParams,
    ObjectParams,
    ShapeParams,
    SymbolicSpaceFunction,
)

try:
    __version__ = version("beamtracer")
except PackageNotFoundError:  # not installed, e.g. run from a source tree
    __version__ = "0.0.0+unknown"

# The decorated functions pick the tag up, so registering after the imports is in time.
sp.register_opt_in_tag(*PROFILE_TAGS)

__all__ = [
    "AxialField",
    "BeamOptics",
    "BeamOpticsConfig",
    "BeamSpecies",
    "ChargeChangingParams",
    "ExtractionPlasma",
    "FragmentationParams",
    "FaceProfile",
    "FieldBCs",
    "FieldBoundaryCondition",
    "FieldMapParams",
    "GridParams",
    "NegativeExtractionPlasma",
    "ObjectParams",
    "ParticleBeam",
    "ShapeParams",
    "VolumeSource",
    "Solenoid",
    "AdaptiveRefinementParams",
    "RefinementParams",
    "SpaceChargeCompensation",
    "UniformField",
    "SymbolicSpaceFunction",
]
