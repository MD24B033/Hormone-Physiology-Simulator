"""Streamlit application tests.

These run each page through Streamlit's own test harness, which executes the script as
the server would and exposes the resulting widget tree. They catch what a unit test on
the model layer cannot: a page that raises on load, a widget wired to a parameter that
no longer exists, a chart built from a column that was renamed.

They are smoke tests of the interface, not of the physiology; the model behaviour is
covered by the other modules.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="the application tests need Streamlit installed")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP_ROOT = Path(__file__).resolve().parents[1] / "app"
HOME = APP_ROOT / "Home.py"
PAGES = sorted(APP_ROOT.glob("pages/*.py"))
ALL_SCRIPTS = [HOME, *PAGES]

#: Pages solve stiff systems on load, and the first one pays for the imports too.
TIMEOUT = 300


def run(script: Path) -> AppTest:
    """Execute one page and return the resulting app.

    Parameters
    ----------
    script : pathlib.Path
        The page to run.

    Returns
    -------
    streamlit.testing.v1.AppTest
        The executed app.
    """
    app = AppTest.from_file(str(script), default_timeout=TIMEOUT)
    app.run()
    return app


@pytest.fixture(scope="module")
def pages() -> dict[str, AppTest]:
    """Run every page once and share the results across the module."""
    return {script.stem: run(script) for script in ALL_SCRIPTS}


class TestPagesRun:
    """Every page loads without raising."""

    def test_all_seven_pages_exist(self) -> None:
        assert len(PAGES) == 7
        assert [p.stem for p in PAGES] == [
            "1_Overview",
            "2_Simulator",
            "3_Propagation",
            "4_Receptor_Lab",
            "5_Sensitivity",
            "6_Scenarios",
            "7_Calibration",
        ]

    @pytest.mark.parametrize("script", ALL_SCRIPTS, ids=lambda p: p.stem)
    def test_page_runs_without_exception(self, script: Path) -> None:
        app = run(script)
        assert not app.exception, "\n".join(str(e.message) for e in app.exception)

    @pytest.mark.parametrize("script", ALL_SCRIPTS, ids=lambda p: p.stem)
    def test_page_has_a_title(self, script: Path) -> None:
        app = run(script)
        assert app.title, f"{script.stem} renders no title"

    @pytest.mark.parametrize("script", PAGES, ids=lambda p: p.stem)
    def test_page_offers_its_data_as_a_download(self, script: Path) -> None:
        # Make the values accessible independently of chart colours.
        app = run(script)
        assert app.download_button, f"{script.stem} offers no download"

    @pytest.mark.parametrize("script", ALL_SCRIPTS, ids=lambda p: p.stem)
    def test_page_has_an_explanatory_caption(self, script: Path) -> None:
        # Every page is required to say what it is for.
        app = run(script)
        captions = [c.value for c in app.caption]
        assert any(len(c) > 60 for c in captions), f"{script.stem} has no real caption"


class TestHome:
    """The landing page."""

    def test_states_the_clinical_disclaimer(self, pages: dict[str, AppTest]) -> None:
        app = pages["Home"]
        warnings = " ".join(w.value for w in app.warning)
        assert "not for clinical use" in warnings.lower()

    def test_shows_the_baseline(self, pages: dict[str, AppTest]) -> None:
        app = pages["Home"]
        assert len(app.metric) >= 9


class TestOverview:
    """The graph page."""

    def test_renders_the_graph_and_a_node_table(self, pages: dict[str, AppTest]) -> None:
        app = pages["1_Overview"]
        assert len(app.dataframe) >= 1
        assert app.selectbox, "the node selector is missing"

    def test_node_selector_lists_every_node(self, pages: dict[str, AppTest]) -> None:
        from hpa.graph.build import build_system

        app = pages["1_Overview"]
        options = list(app.selectbox[0].options)
        assert set(options) == set(build_system().node_names())

    def test_shows_equations_for_the_selected_node(self, pages: dict[str, AppTest]) -> None:
        app = pages["1_Overview"]
        assert app.latex, "no equations rendered"


class TestSimulator:
    """The axis simulator."""

    def test_axis_selector_lists_the_configured_axes(self, pages: dict[str, AppTest]) -> None:
        from hpa.core.registry import load_axes

        # The widget shows display names and carries the key as its value.
        app = pages["2_Simulator"]
        selector = app.sidebar.selectbox[0]
        assert set(selector.options) == {spec.display_name for spec in load_axes().values()}
        assert selector.value in load_axes()

    def test_renders_steady_state_metrics(self, pages: dict[str, AppTest]) -> None:
        assert len(pages["2_Simulator"].metric) >= 3

    def test_changing_a_parameter_reruns_cleanly(self) -> None:
        app = run(APP_ROOT / "pages" / "2_Simulator.py")
        slider = app.sidebar.slider[0]
        slider.set_value(slider.value * 0.5 if slider.value else 0.5).run()
        assert not app.exception, "\n".join(str(e.message) for e in app.exception)

    def test_switching_axis_reruns_cleanly(self) -> None:
        app = run(APP_ROOT / "pages" / "2_Simulator.py")
        app.sidebar.selectbox[0].set_value("glucose").run()
        assert not app.exception, "\n".join(str(e.message) for e in app.exception)


class TestPropagation:
    """The propagation page."""

    def test_renders_a_ranked_table(self, pages: dict[str, AppTest]) -> None:
        app = pages["3_Propagation"]
        assert len(app.dataframe) >= 1

    def test_component_selector_lists_the_components(self, pages: dict[str, AppTest]) -> None:
        from hpa.graph.build import build_system

        app = pages["3_Propagation"]
        assert set(app.sidebar.selectbox[0].options) == set(build_system().components)

    def test_offers_downloads(self, pages: dict[str, AppTest]) -> None:
        labels = [b.label for b in pages["3_Propagation"].download_button]
        assert any("CSV" in label for label in labels)
        assert any("HTML" in label for label in labels)

    def test_changing_the_multiplier_reruns_cleanly(self) -> None:
        app = run(APP_ROOT / "pages" / "3_Propagation.py")
        app.sidebar.select_slider[0].set_value(2.0).run()
        assert not app.exception, "\n".join(str(e.message) for e in app.exception)


class TestReceptorLab:
    """The receptor page."""

    def test_receptor_selector_lists_the_configured_receptors(
        self, pages: dict[str, AppTest]
    ) -> None:
        from hpa.core.registry import load_receptors

        app = pages["4_Receptor_Lab"]
        selector = app.sidebar.selectbox[0]
        assert set(selector.options) == {s.display_name for s in load_receptors().values()}
        assert selector.value in load_receptors()

    def test_reports_the_reserve_landmarks(self, pages: dict[str, AppTest]) -> None:
        app = pages["4_Receptor_Lab"]
        labels = [m.label for m in app.metric]
        assert "EC50" in labels
        assert any("Occupancy" in label for label in labels)

    def test_lowering_receptor_density_reruns_cleanly(self) -> None:
        app = run(APP_ROOT / "pages" / "4_Receptor_Lab.py")
        app.sidebar.slider[0].set_value(0.2).run()
        assert not app.exception, "\n".join(str(e.message) for e in app.exception)

    def test_switching_to_the_insulin_receptor_reports_a_reserve(self) -> None:
        app = run(APP_ROOT / "pages" / "4_Receptor_Lab.py")
        app.sidebar.selectbox[0].set_value("ir").run()
        assert not app.exception
        assert any("Spare receptors" in s.value for s in app.success)


class TestSensitivity:
    """The sensitivity page."""

    def test_renders_a_tornado_table(self, pages: dict[str, AppTest]) -> None:
        assert len(pages["5_Sensitivity"].dataframe) >= 1

    def test_expensive_analyses_are_behind_buttons(self, pages: dict[str, AppTest]) -> None:
        # Sobol and the two-dimensional sweep must not run on page load.
        labels = [b.label for b in pages["5_Sensitivity"].button]
        assert "Run Sobol analysis" in labels
        assert "Compute heatmap" in labels

    def test_warns_about_the_cost(self, pages: dict[str, AppTest]) -> None:
        warnings = " ".join(w.value for w in pages["5_Sensitivity"].warning)
        assert "slowest" in warnings.lower()


class TestScenarios:
    """The scenarios page."""

    def test_scenario_selector_lists_the_presets(self, pages: dict[str, AppTest]) -> None:
        from hpa.analysis.scenarios import load_scenarios

        app = pages["6_Scenarios"]
        selector = app.selectbox[0]
        assert set(selector.options) == {s.display_name for s in load_scenarios().values()}
        assert selector.value in load_scenarios()

    def test_shows_the_explanation(self, pages: dict[str, AppTest]) -> None:
        app = pages["6_Scenarios"]
        text = " ".join(m.value for m in app.markdown)
        assert len(text) > 400, "the scenario explanation is missing"

    def test_switching_scenario_reruns_cleanly(self) -> None:
        app = run(APP_ROOT / "pages" / "6_Scenarios.py")
        app.selectbox[0].set_value("addisons_disease").run()
        assert not app.exception, "\n".join(str(e.message) for e in app.exception)

    def test_reports_the_headline_numbers(self, pages: dict[str, AppTest]) -> None:
        assert len(pages["6_Scenarios"].metric) >= 5


class TestTheme:
    """The palette is the validated one."""

    def test_categorical_slots_are_in_the_validated_order(self) -> None:
        import sys

        sys.path.insert(0, str(APP_ROOT))
        from components.theme import CATEGORICAL

        # This exact order is what clears the colour-vision separation gates; a
        # reorder has to be re-validated rather than made by eye.
        assert CATEGORICAL[:3] == ("#2a78d6", "#eb6834", "#1baf7a")

    def test_network_uses_only_the_all_pairs_safe_slots(self) -> None:
        import sys

        sys.path.insert(0, str(APP_ROOT))
        from components.theme import CATEGORICAL, NETWORK_GROUPS

        # Scatter-like forms put arbitrary colour pairs together, and only the first
        # three slots clear that stricter gate.
        colours = {group["colour"] for group in NETWORK_GROUPS.values()}
        assert colours <= set(CATEGORICAL[:3])
        assert len({group["symbol"] for group in NETWORK_GROUPS.values()}) == len(
            NETWORK_GROUPS
        ), "each group needs its own marker symbol so colour is not the only cue"
