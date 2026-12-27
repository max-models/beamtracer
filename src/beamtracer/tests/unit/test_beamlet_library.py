"""The beamlet library: beamlets tabulated over the state of an aperture, interpolated."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from beamtracer.apertures import BeamletLibrary, beamlet_moments
from beamtracer.beamline import Markers, gaussian_beam

SPEED = 1e7


def divergence_of(current: float) -> float:
    """An assumed divergence law: matched at 2, growing to both sides (rad)."""
    return 5e-3 * np.sqrt(1.0 + ((current - 2.0) / 0.8) ** 2)


def beamlet(state: dict[str, float]) -> Markers:
    """A Gaussian beamlet whose power, divergence and aim follow the state."""
    current = state["current"]
    ratio = state.get("ratio", 0.0)
    beam = gaussian_beam(
        20_000, power=100.0 * current, speed=SPEED * (1.0 + 0.05 * current),
        width=2e-3 * (1.0 + ratio), divergence=divergence_of(current),
        state="-", seed=7,
    )  # fmt: skip
    # a slope that grows with the electron ratio, and a quarter of the power as neutrals
    beam.velocity[2] += 1e-3 * ratio * beam.velocity[0]
    beam.state[: len(beam) // 4] = 1
    return beam


def test_exact_at_the_points():
    library = BeamletLibrary.build({"current": [1.0, 2.0, 3.0]}, beamlet)
    for point, own in zip(library.points(), library.beamlets, strict=True):
        assert library.beamlet(point) is own
        assert np.array_equal(own.position, beamlet(point).position)
    moments = library.moments({"current": 2.0})
    direct = beamlet_moments(beamlet({"current": 2.0}))
    for key in ("power", "x", "speed"):
        assert moments[key] == pytest.approx(direct[key], rel=1e-14)
    assert np.allclose(moments["covariance"], direct["covariance"], rtol=1e-12)
    assert np.allclose(moments["fractions"], [0.75, 0.25, 0.0])


def test_mapped_beamlets_have_the_interpolated_moments():
    library = BeamletLibrary.build(
        {"current": [1.0, 2.0, 3.0], "ratio": [0.0, 0.5]}, beamlet
    )
    state = {"current": 1.3, "ratio": 0.2}
    mapped = library.beamlet(state)
    asked = library.moments(state)
    got = beamlet_moments(mapped)
    assert got["power"] == pytest.approx(asked["power"], rel=1e-12)
    assert got["x"] == pytest.approx(asked["x"], abs=1e-15)
    assert got["speed"] == pytest.approx(asked["speed"], rel=1e-12)
    assert np.allclose(got["fractions"], asked["fractions"], rtol=1e-12)
    assert np.allclose(got["mean"], asked["mean"], rtol=1e-10, atol=1e-15)
    assert np.allclose(got["covariance"], asked["covariance"], rtol=1e-9, atol=1e-20)
    # the markers of the nearest point, each still one marker with its share of its state
    nearest = library.beamlet({"current": 1.0, "ratio": 0.0})
    assert len(mapped) == len(nearest)
    share = mapped.power / nearest.power
    for state_index in (0, 1):
        own = share[mapped.state == state_index]
        assert np.allclose(own, own[0], rtol=1e-12)


def test_between_the_points_the_error_falls_as_the_table_is_refined():
    """A held-out state against its direct beamlet, on coarser and finer tables."""
    held_out = {"current": 1.7}
    direct = beamlet_moments(beamlet(held_out))
    errors = []
    for count in (3, 5, 9, 17, 33):
        library = BeamletLibrary.build(
            {"current": np.linspace(1.0, 3.0, count)}, beamlet
        )
        got = beamlet_moments(library.beamlet(held_out))
        angle = np.sqrt(got["covariance"][1, 1])
        errors.append(abs(angle / np.sqrt(direct["covariance"][1, 1]) - 1.0))
    assert errors[-1] < 1e-3
    assert all(a > b for a, b in zip(errors[:-1], errors[1:], strict=True))
    # second order: three halvings of the spacing take off more than 4**3 / 2
    assert errors[1] / errors[4] > 32.0


def test_the_mixture_is_two_beams():
    library = BeamletLibrary.build({"current": [1.0, 3.0]}, beamlet)
    state = {"current": 2.0}
    mixture = library.beamlet(state, method="mixture")
    mapped = library.beamlet(state)
    assert mixture.total_power == pytest.approx(mapped.total_power, rel=1e-12)
    assert len(mixture) == 2 * len(mapped)
    # both average the corners' covariances (their means agree here), so the rms is the
    # same; the mixture is the two corners' beams on top of each other all the same
    rms = [np.sqrt(beamlet_moments(b)["covariance"][1, 1]) for b in (mixture, mapped)]
    assert rms[0] == pytest.approx(rms[1], rel=1e-3)
    with pytest.raises(ValueError, match="method"):
        library.beamlet(state, method="nearest")


def test_outside_the_table_and_refused_libraries():
    library = BeamletLibrary.build({"current": [1.0, 2.0]}, beamlet)
    library.beamlet({"current": 2.0 + 1e-14})  # the end, to rounding
    with pytest.raises(ValueError, match="outside the library"):
        library.beamlet({"current": 2.1})
    with pytest.raises(KeyError, match="needs"):
        library.beamlet({"ratio": 0.0})
    with pytest.raises(ValueError, match="increasing"):
        BeamletLibrary({"current": [2.0, 1.0]}, library.beamlets)
    with pytest.raises(ValueError, match="1 beamlets for 2 points"):
        BeamletLibrary({"current": [1.0, 2.0]}, library.beamlets[:1])
    with pytest.raises(ValueError, match="carry power"):
        beamlet_moments(library.beamlets[0].subset(slice(0, 0)))


def test_stored_as_one_dataset(tmp_path):
    library = BeamletLibrary.build(
        {"current": [1.0, 2.0], "ratio": [0.0, 0.5, 1.0]}, beamlet
    )
    library.beamlets[3] = library.beamlets[3].subset(slice(0, 1000))  # uneven counts
    library = BeamletLibrary(library.axes, library.beamlets)
    path = tmp_path / "library.nc"
    library.to_dataset().to_netcdf(path, engine="scipy")
    with xr.open_dataset(path, engine="scipy") as stored:
        again = BeamletLibrary.from_dataset(stored.load())
    assert again.names == ("current", "ratio")
    for a, b in zip(library.beamlets, again.beamlets, strict=True):
        assert np.array_equal(a.position, b.position)
        assert np.array_equal(a.power, b.power)
        assert np.array_equal(a.state, b.state)
        assert a.states == b.states
    state = {"current": 1.4, "ratio": 0.7}
    assert np.array_equal(
        library.beamlet(state).position, again.beamlet(state).position
    )


def with_power(state: dict[str, float]) -> tuple[Markers, dict[str, float]]:
    """The beamlet, and electrons on two electrodes, linear in each state variable."""
    current, ratio = state["current"], state.get("ratio", 0.0)
    return beamlet(state), {"grid": 3.0 * current * (1.0 + ratio), "plate": 0.0}


def test_the_electrons_power_is_interpolated_and_stored(tmp_path):
    library = BeamletLibrary.build(
        {"current": [1.0, 2.0, 4.0], "ratio": [0.0, 0.5]}, with_power
    )
    assert library.electrodes == ("grid", "plate")
    assert library.electrode_power({"current": 2.0, "ratio": 0.5})["grid"] == 9.0
    state = {"current": 2.5, "ratio": 0.2}
    power = library.electrode_power(state)
    assert power == pytest.approx({"grid": 3.0 * 2.5 * 1.2, "plate": 0.0}, rel=1e-14)
    with pytest.raises(ValueError, match="outside the library"):
        library.electrode_power({"current": 5.0, "ratio": 0.2})
    path = tmp_path / "library.nc"
    library.to_dataset().to_netcdf(path, engine="scipy")
    with xr.open_dataset(path, engine="scipy") as stored:
        dataset = stored.load()
    again = BeamletLibrary.from_dataset(dataset)
    assert again.electrodes == library.electrodes
    assert again.electrode_power(state) == power
    # a file of before this column, and one that lost it
    lost = dataset.drop_vars("electrode_power")
    old = lost.copy()
    del old.attrs["electrodes"]
    for incomplete in (old, lost):
        with pytest.raises(
            KeyError, match="'electrode_power'.*build the library again"
        ):
            BeamletLibrary.from_dataset(incomplete)


def test_a_library_of_markers_alone_has_no_electrodes(tmp_path):
    library = BeamletLibrary.build({"current": [1.0, 2.0]}, beamlet)
    assert library.electrodes == () and library.electrode_power({"current": 1.5}) == {}
    path = tmp_path / "library.nc"
    library.to_dataset().to_netcdf(path, engine="scipy")
    with xr.open_dataset(path, engine="scipy") as stored:
        dataset = stored.load()
    assert "electrode_power" not in dataset and dataset.attrs["electrodes"] == ""
    assert BeamletLibrary.from_dataset(dataset).electrode_power({"current": 1.5}) == {}


@pytest.mark.parametrize(
    ("powers", "message"),
    [
        ([{"grid": 1.0}], "1 points for 2"),
        ([{"grid": 1.0}, {"plate": 1.0}], "same electrodes"),
        ([{"grid": 1.0}, {}], "same electrodes"),
        ([{"grid": 1.0}, {"grid": -1.0}], ">= 0"),
        ([{"grid": 1.0}, {"grid": np.nan}], "finite"),
        ([{"grid": np.inf}, {"grid": 1.0}], "finite"),
    ],
)
def test_wrong_electrode_powers_are_refused(powers, message):
    beamlets = [beamlet({"current": c}) for c in (1.0, 2.0)]
    with pytest.raises(ValueError, match=message):
        BeamletLibrary({"current": [1.0, 2.0]}, beamlets, powers)


def test_built_in_worker_processes():
    axes = {"current": [1.0, 2.0, 3.0]}
    serial = BeamletLibrary.build(axes, beamlet)
    pooled = BeamletLibrary.build(axes, beamlet, workers=2)
    for a, b in zip(serial.beamlets, pooled.beamlets, strict=True):
        assert np.array_equal(a.velocity, b.velocity)
