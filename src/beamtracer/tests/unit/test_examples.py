"""The example scripts: their command line, their scans and what their figures show."""

from __future__ import annotations

import base64
import json
import sys
from dataclasses import replace
from functools import partial

import numpy as np
import plotly.graph_objects as go
import pytest
import xarray as xr

from beamtracer.examples import (
    beam_optics_extraction_2d,
    negative_ion_extraction_optics,
    neutralizer_channel_2d,
)

EXAMPLES = pytest.mark.parametrize(
    "example",
    [beam_optics_extraction_2d, negative_ion_extraction_optics, neutralizer_channel_2d],
    ids=lambda module: module.__name__.rpartition(".")[2],
)


@pytest.fixture(autouse=True)
def _in_a_folder_of_its_own(tmp_path, monkeypatch):
    """The scripts write ``runs/`` and their figures to the working directory."""
    monkeypatch.chdir(tmp_path)


def _figure(path) -> go.Figure:
    return go.Figure(json.loads(path.read_text()))


def _traces(figure: go.Figure) -> dict[str, go.Scatter]:
    return {trace.name: trace for trace in figure.data if trace.name}


def _values(data) -> np.ndarray:
    """The numbers of a trace; Plotly writes a NumPy array as base64."""
    if isinstance(data, dict):
        return np.frombuffer(base64.b64decode(data["bdata"]), data["dtype"]).astype(
            float
        )
    return np.asarray(data, dtype=float)


def _written(folder) -> set[str]:
    return {path.name for path in folder.iterdir() if path.is_file()}


# -- the command line ------------------------------------------------------------------


@EXAMPLES
def test_a_run_is_kept_and_redrawn_without_solving_again(example, tmp_path) -> None:
    solved, drawn = [], []

    def simulate():
        solved.append(1)
        return {"value": np.arange(3)}

    def pproc(result, show, formats):
        drawn.append((result["value"].tolist(), show, formats))

    run = partial(example.main, "gallery/my_beam.py", simulate, pproc)
    run([])
    assert (tmp_path / "runs" / "my-beam" / "result.pkl").is_file()
    run(["--pproc-only", "--show", "--formats", "svg, plotly.json,"])
    assert len(solved) == 1
    assert drawn == [
        ([0, 1, 2], False, ("plotly.json", "png")),
        ([0, 1, 2], True, ("svg", "plotly.json")),
    ]


@EXAMPLES
def test_redrawing_needs_a_previous_run(example) -> None:
    with pytest.raises(SystemExit, match="no previous run of my-beam"):
        example.main("my_beam.py", dict, lambda result, **_: None, ["--pproc-only"])


@EXAMPLES
def test_a_result_that_cannot_be_kept_is_still_drawn(example, tmp_path) -> None:
    drawn = []
    example.main(
        "my_beam.py",
        lambda: {"function": lambda: None},
        lambda result, **_: drawn.append(sorted(result)),
        [],
    )
    assert drawn == [["function"]]
    assert not (tmp_path / "runs" / "my-beam" / "result.pkl").exists()


@EXAMPLES
@pytest.mark.parametrize("kaleido", [True, False])
def test_a_png_is_only_asked_for_with_kaleido(
    example, kaleido, monkeypatch, capsys
) -> None:
    saved = []
    monkeypatch.setattr(
        "plasma_plots.save_figure",
        lambda figure, name, formats, show: saved.append((name, formats, show)),
    )
    # None in sys.modules makes the import fail
    monkeypatch.setitem(sys.modules, "kaleido", object() if kaleido else None)
    example.save(go.Figure(), "beam")
    assert saved == [
        ("beam", ("plotly.json", "png") if kaleido else ("plotly.json",), False)
    ]
    assert ("no PNG written" in capsys.readouterr().out) is not kaleido


# -- the planar proton extraction ------------------------------------------------------


def test_the_proton_extraction_is_solved_and_drawn(tmp_path, monkeypatch) -> None:
    example = beam_optics_extraction_2d
    small = partial(example.create_model, num_particles=12, iterations=4)
    monkeypatch.setattr(example, "create_model", small)
    result = example.simulate()
    assert result["stats"]["launched"] == 12
    # the first iteration has no change of the potential
    assert result["convergence"].size == result["stats"]["iterations"] - 1
    assert result["potential"].shape == result["charge"].shape == (81, 41)

    example.pproc(result, formats=("plotly.json",))
    stem = "beam-optics-extraction-2d"
    assert _written(tmp_path) == {
        f"{stem}.plotly.json",
        f"{stem}-charge.plotly.json",
        f"{stem}-convergence.plotly.json",
    }
    figure = _figure(tmp_path / f"{stem}.plotly.json")
    title = f"{result['stats']['transmitted']} of 12 transmitted"
    assert title in figure.to_json()
    traces = _traces(figure)
    assert {"plasma grid", "extraction grid", "trajectories"} <= set(traces)
    # in millimetres, over the whole box
    x = _values(traces["trajectories"].x)
    assert np.nanmin(x) == pytest.approx(0.0, abs=1e-6)
    assert 14.0 < np.nanmax(x) < 41.0
    curve = _figure(tmp_path / f"{stem}-convergence.plotly.json").data[0]
    assert _values(curve.y) == pytest.approx(np.abs(result["convergence"]))


def test_electrode_outlines_are_closed_loops_apart() -> None:
    outlines = beam_optics_extraction_2d.object_outlines(
        beam_optics_extraction_2d.create_config()
    )
    assert set(outlines) == {"pg", "eg"}
    x, y = outlines["pg"]
    ends = np.flatnonzero(np.isnan(x))
    assert np.array_equal(ends, np.flatnonzero(np.isnan(y)))
    for loop in np.split(np.stack([x, y], axis=1), ends):
        loop = loop[~np.isnan(loop[:, 0])]
        assert len(loop) >= 4
        assert np.array_equal(loop[0], loop[-1])
    assert (np.nanmin(x), np.nanmax(x)) == pytest.approx((0.014, 0.018))


@pytest.mark.parametrize(
    "example", [beam_optics_extraction_2d, negative_ion_extraction_optics]
)
def test_joined_paths_are_one_line_with_gaps_in_millimetres(example) -> None:
    paths = [np.array([[0.0, 1e-3], [2e-3, 3e-3]]), np.array([[4e-3, 5e-3]])]
    x, y = example.joined(paths)
    np.testing.assert_allclose(x, [0.0, 2.0, np.nan, 4.0])
    np.testing.assert_allclose(y, [1.0, 3.0, np.nan, 5.0])


# -- the negative-ion beamlet ----------------------------------------------------------


def test_the_scan_solves_the_beamlet_at_every_voltage(monkeypatch, capsys) -> None:
    example = negative_ion_extraction_optics
    coarse = replace(example.CASE, cell=0.5e-3, num_particles=20, iterations=3)
    monkeypatch.setattr(example, "CASE", coarse)
    monkeypatch.setattr(example, "SCAN_VOLTAGES", (5.0e3, 10.0e3))
    assert example.create_config().grid.num_gridpoints == (49, 13)
    low, high = example.simulate()["runs"]
    assert [low["extraction_voltage"], high["extraction_voltage"]] == [5.0e3, 10.0e3]
    # Child and Langmuir: the limiting current grows as U^(3/2)
    assert low["perveance_ratio"] / high["perveance_ratio"] == pytest.approx(2.0**1.5)
    assert low["history"].size == low["iterations"] - 1
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 2
    assert "U_ex 10.0 kV" in printed[1]
    assert "not converged in 3 iterations" in printed[1]


def _beamlet_run(voltage: float, divergence: float, converged: bool) -> dict:
    x, y = np.linspace(0.0, 24e-3, 5), np.linspace(0.0, 6e-3, 4)
    potential = xr.DataArray(
        np.add.outer(x, y), coords={"x": x, "y": y}, dims=("x", "y"), name="potential"
    )
    path = np.array([[0.0, 1e-3], [24e-3, 2e-3]])
    return {
        "extraction_voltage": voltage,
        "perveance_ratio": 0.25,
        "converged": converged,
        "transmitted": 0.9,
        "divergence": divergence,
        "history": np.array([10.0, 1.0]),
        "potential": potential,
        "trajectories": [path, 2.0 * path],
        "trajectory_species": np.array([0, 1]),
    }


def test_the_scan_figures_mark_the_unconverged_runs(tmp_path) -> None:
    """The beamlet shown is the best of the converged runs, not of all."""
    example = negative_ion_extraction_optics
    runs = [
        _beamlet_run(4e3, 0.016, True),
        _beamlet_run(5e3, 0.010, False),
        _beamlet_run(8e3, 0.030, True),
    ]
    example.pproc({"runs": runs}, formats=("plotly.json",))
    stem = "negative-ion-extraction-optics"
    beamlet = _figure(tmp_path / f"{stem}.plotly.json")
    assert "U_ex = 4 kV" in beamlet.to_json()
    traces = _traces(beamlet)
    assert {"PG", "EG", "GG", "H-", "electrons"} <= set(traces)
    assert _values(traces["H-"].y) == pytest.approx([1.0, 2.0])
    assert _values(traces["electrons"].y) == pytest.approx([2.0, 4.0])

    scan = _traces(_figure(tmp_path / f"{stem}-scan.plotly.json"))
    divergence = scan["rms divergence [mrad]"]
    assert _values(divergence.x).tolist() == [4.0, 5.0, 8.0]
    assert _values(divergence.y).tolist() == pytest.approx([16.0, 10.0, 30.0])
    assert list(divergence.marker.symbol) == ["circle", "x", "circle"]
    assert list(scan["H- transmitted [%]"].y) == pytest.approx([90.0] * 3)

    convergence = _figure(tmp_path / f"{stem}-convergence.plotly.json")
    assert [trace.name for trace in convergence.data] == ["4 kV", "5 kV", "8 kV"]
    assert _values(convergence.data[0].x).tolist() == [1, 2]


def test_a_scan_without_a_converged_run_shows_the_best_of_all(tmp_path) -> None:
    runs = [_beamlet_run(4e3, 0.016, False), _beamlet_run(5e3, 0.010, False)]
    runs[1]["trajectory_species"] = np.array([0, 0])  # no electrons to draw
    negative_ion_extraction_optics.pproc({"runs": runs}, formats=("plotly.json",))
    figure = _figure(tmp_path / "negative-ion-extraction-optics.plotly.json")
    assert "U_ex = 5 kV" in figure.to_json()
    assert "electrons" not in _traces(figure)


def test_the_grids_are_drawn_closed_and_inside_the_box() -> None:
    example = negative_ion_extraction_optics
    case = example.BeamletCase()
    outlines = example.grid_outlines(case)
    assert list(outlines) == ["PG", "EG", "GG"]
    for (x, y), span, radius in zip(
        outlines.values(),
        (case.pg, case.eg, case.gg),
        (case.pg_radius, case.eg_radius, case.gg_radius),
        strict=True,
    ):
        assert (x[0], y[0]) == (x[-1], y[-1])
        assert (x.min(), x.max()) == pytest.approx(tuple(1e3 * s for s in span))
        # the plates reach past the box, their outlines do not
        assert (y.min(), y.max()) == pytest.approx((1e3 * radius, 1e3 * case.radius))


# -- the neutralizer channel -----------------------------------------------------------


@pytest.mark.slow
def test_the_channel_loses_neutrals_as_the_beam_diverges(
    tmp_path, monkeypatch, capsys
) -> None:
    pytest.importorskip("globalplasma.cr")
    example = neutralizer_channel_2d
    assert example.create_config().diagnostic_planes

    def small(divergence):
        channel = example.NeutralizerChannel(
            example.neutralizer(),
            beam_width=example.BEAM_WIDTH,
            divergence=divergence,
            num_particles=30,
        )
        return channel

    monkeypatch.setattr(example, "channel", small)
    monkeypatch.setattr(example, "DIVERGENCES", (0.0, 0.01))
    result = example.simulate()
    parallel, wide = result["runs"]
    assert parallel["transmission"] == pytest.approx(1.0)
    assert parallel["neutral"] == pytest.approx(parallel["axis_neutral"], abs=1e-3)
    assert wide["transmission"] < 0.95
    assert wide["neutral"] < parallel["neutral"]
    assert "divergence 10.0 mrad" in capsys.readouterr().out

    example.pproc(result, formats=("plotly.json",))
    stem = "neutralizer-channel-2d"
    beam = _figure(tmp_path / f"{stem}.plotly.json")
    assert "10 mrad rms" in beam.layout.title.text
    # the two walls and every trajectory
    assert len(beam.data) == 2 + len(wide["trajectories"])
    shares = _traces(_figure(tmp_path / f"{stem}-divergence.plotly.json"))
    transmitted = shares["neutrals in the transmitted beam"]
    assert _values(transmitted.x).tolist() == pytest.approx([0.0, 10.0])
    assert _values(transmitted.y).tolist() == pytest.approx(
        [run["neutral"] / run["transmission"] for run in (parallel, wide)]
    )
    states = _traces(_figure(tmp_path / f"{stem}-states.plotly.json"))
    at_exit = [
        _values(states[f"{state} at the exit, traced"].y) for state in ("-", "0", "+")
    ]
    assert np.sum(at_exit, axis=0) == pytest.approx(
        [parallel["transmission"], wide["transmission"]]
    )
