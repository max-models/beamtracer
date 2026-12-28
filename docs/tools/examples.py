"""Build the example script pages from Python scripts and their figures, as web figures.

``--changed REF`` runs only the scripts that differ from the git revision ``REF`` (all of them if
this file or the data differ); the pages of the others show their source without plots.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]

# The MDX escaping of the theme's notebook tool (installed with the npm packages)
sys.path.insert(0, str(DOCS / "node_modules" / "@max-models" / "maxpages" / "tools"))
from notebooks import sanitize_markdown  # noqa: E402

ROOT = DOCS.parent
SOURCES = ROOT / "examples"
# the script pages, placed in the sidebar by astro.config.mjs next to the notebook pages of their section
CONTENT = DOCS / "src" / "content" / "docs" / "example-scripts"
PUBLIC = DOCS / "public" / "example-scripts"
# site-root path of PUBLIC; the PlotlyFigure component adds the base path
URL = "/example-scripts"
PLOTLY_FIGURE = (
    "import PlotlyFigure from '@max-models/maxpages/components/PlotlyFigure.astro';"
)


def source_fence(code: str) -> str:
    """Wrap the complete source without truncating long scripts."""
    ticks = "```"
    while ticks in code:
        ticks += "`"
    return f"{ticks}python\n{code.rstrip()}\n{ticks}"


def figure_alt(fig, fallback: str) -> str:
    """A text alternative for a figure: its title, or the titles of its panels."""
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    panels = ", ".join(dict.fromkeys(titles))  # each once, in order
    return fig.get_suptitle() or (panels if len(titles) <= 6 else "") or fallback


def web_figure(fig, stem: Path, alt: str) -> list[str]:
    """Write a Matplotlib figure as a web figure ``<stem>.plotly.json`` with its posters.

    The figure is converted with plasma-plots (the same conversion as ``backend="plotly"``),
    so the page embeds it interactively in the site's colours; the posters (``<stem>.png`` and
    ``<stem>.dark.png``) are shown until it has loaded. Returns the attributes of the
    ``PlotlyFigure`` tag.
    """
    from plasma_plots.plotly_backend import save_posters
    from plasma_plots.plotting import PlotResult

    result = PlotResult(fig).to_plotly()
    result.save(f"{stem}.plotly.json", alt=alt)
    attributes = [f'src="{URL}/{stem.parent.name}/{stem.name}.plotly.json"']
    try:
        posters = save_posters(result.fig, stem)
    except Exception as error:  # noqa: BLE001  (kaleido or its browser missing)
        warnings.warn(f"{stem.name}: no posters written: {error}", stacklevel=2)
        posters = []
    for poster in posters:
        name = Path(poster).name
        attribute = "posterDark" if name.endswith(".dark.png") else "poster"
        attributes.append(f'{attribute}="{URL}/{stem.parent.name}/{name}"')
    attributes.append(f"alt={json.dumps(alt)}")
    return attributes


def changed_scripts(ref: str) -> set[Path]:
    """The example scripts that differ from the git revision ``ref``.

    All of them if this file or something else than a script (the data) differs.
    """
    tool = Path(__file__).resolve()
    names = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "--relative",
            ref,
            "--",
            str(SOURCES),
            str(tool),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    changed = {ROOT / name for name in names.splitlines()}
    scripts = set(SOURCES.glob("*.py"))
    others = {path for path in changed - scripts if path == tool or path.exists()}
    return scripts if others else changed & scripts


def run_example(source: Path, output: Path, title: str) -> list[str]:
    """Run one script and write its open figures; returns their ``PlotlyFigure`` tags."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True)
    plt.close("all")
    previous = Path.cwd()
    try:
        os.chdir(source.parent)
        runpy.run_path(str(source), run_name="__main__")
    finally:
        os.chdir(previous)
    plots = []
    for index, number in enumerate(plt.get_fignums(), start=1):
        fig = plt.figure(number)
        alt = figure_alt(fig, f"Plot {index} of {title}")
        attributes = web_figure(fig, output / f"plot-{index}", alt)
        plots.append(f"<PlotlyFigure {' '.join(attributes)} />")
    plt.close("all")
    return plots


def build_example(source: Path, order: int, *, run: bool = True) -> tuple[str, str]:
    """Publish the docstring and source of one script and, with ``run``, its figures."""
    slug = re.sub(r"[^a-z0-9]+", "-", source.stem.lower()).strip("-")
    code = source.read_text()
    docstring = ast.get_docstring(ast.parse(code))
    if not docstring:
        raise ValueError(f"{source}: a module docstring is required")
    title, _, description = docstring.partition("\n")
    title = title.strip().rstrip(".")
    description = description.strip()
    summary = description.split("\n\n", 1)[0].replace("\n", " ") or title
    plots = run_example(source, PUBLIC / slug, title) if run else []
    none = "This example does not produce plots." if run else "Not run in this build."
    page = [
        "---",
        f"title: {json.dumps(title)}",
        f"description: {json.dumps(summary)}",
        "sidebar:",
        f"  order: {order}",
        "---",
        "",
        PLOTLY_FIGURE if plots else "",
        "",
        sanitize_markdown(description) if description else "",
        "",
        "## Python source",
        "",
        source_fence(code),
        "",
        "## Plots",
        "",
        "\n\n".join(plots) if plots else none,
        "",
    ]
    CONTENT.mkdir(parents=True, exist_ok=True)
    (CONTENT / f"{slug}.mdx").write_text("\n".join(page))
    return title, summary


def main() -> None:
    """Regenerate all example script pages and assets."""
    parser = argparse.ArgumentParser(description="Build the example script pages.")
    parser.add_argument(
        "--changed", metavar="REF", help="run only the scripts that differ from REF"
    )
    ref = parser.parse_args().changed

    import plasma_plots

    # the figures' formulas as LaTeX, typeset by the theme's PlotlyFigure (MathJax)
    plasma_plots.set_math("latex")
    shutil.rmtree(CONTENT, ignore_errors=True)
    shutil.rmtree(PUBLIC, ignore_errors=True)
    examples = sorted(SOURCES.glob("*.py"))
    to_run = set(examples) if ref is None else changed_scripts(ref)
    listing = []
    for order, source in enumerate(examples, start=1):
        title, summary = build_example(source, order, run=source in to_run)
        slug = re.sub(r"[^a-z0-9]+", "-", source.stem.lower()).strip("-")
        listing.append(f"- [{title}](/beamtracer/example-scripts/{slug}/): {summary}")
        print(f"[examples] {source} -> {CONTENT / slug}.mdx")
    CONTENT.mkdir(parents=True, exist_ok=True)
    (CONTENT / "index.md").write_text(
        "---\ntitle: Scripts\ndescription: Complete Python scripts and their plots.\n"
        "sidebar:\n  order: 0\n---\n\n"
        "Complete Python scripts are listed below. Each page shows the script and its plots, "
        "interactive and in the site's colours.\n\n" + "\n".join(listing) + "\n"
    )


if __name__ == "__main__":
    main()
