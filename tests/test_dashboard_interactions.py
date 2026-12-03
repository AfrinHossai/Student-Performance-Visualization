"""Exercise dashboard controls with temporary software fixtures and inference stubs."""

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from student_performance import dashboard_logic as logic


APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _button(app, label):
    return next(button for button in app.button if button.label == label)


def _plots(app):
    return [json.loads(node.proto.spec) for node in app.get("plotly_chart")]


def _array(value):
    if isinstance(value, dict) and "bdata" in value:
        values = np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])
        return values.reshape(tuple(int(part) for part in value.get("shape", str(len(values))).split(",")))
    return np.asarray(value)


@pytest.fixture
def environment(subject_csv_directory, tmp_path, monkeypatch):
    frames = {}
    paths = {}
    metrics = []
    manifest = {"subjects": {}}
    predictions = []
    for index, (subject, filename) in enumerate(logic.SUBJECT_FILES.items()):
        frame = pd.read_csv(subject_csv_directory / filename, sep=";")
        positions = np.arange(len(frame))
        frame["school"] = np.where(positions % 3 == 0, "MS", "GP")
        frame["sex"] = np.where(positions % 2 == 0, "F", "M")
        frame["studytime"] = positions % 4 + 1
        frame["failures"] = positions % 4
        frame["Medu"] = positions % 5
        frame["Fedu"] = (positions // 5) % 5
        frame["age"] = 15 + positions % 8
        frames[subject] = frame
        columns = tuple(column for column in frame if column not in logic.EXCLUDED_PREDICTORS)
        assert len(columns) == 29
        artifacts = {}
        for number, name in enumerate(logic.MODEL_ORDER):
            path = tmp_path / f"{subject.lower()}_{name.lower().replace(' ', '_')}.joblib"
            path.touch()
            paths[subject, name] = path
            artifacts[name] = str(path)
            metrics.append({"subject": subject, "model": name, "mae": 4. - number + index,
                            "rmse": 5. - number + index, "r2": -.1 + number * .2,
                            "train_n": len(frame) - 20, "test_n": 20})
        manifest["subjects"][subject] = {"predictor_columns": list(columns), "artifacts": artifacts}

    original_path = logic.model_artifact_path

    class InferenceOnly:
        def __init__(self, subject, name):
            self.subject, self.name = subject, name
            self.feature_names_in_ = np.asarray(manifest["subjects"][subject]["predictor_columns"])

        def fit(self, *args, **kwargs):
            raise AssertionError("Dashboard must never fit a model.")

        def predict(self, frame):
            predictions.append((self.subject, self.name, frame.copy(deep=True)))
            return np.asarray([10.25 + list(logic.MODEL_ORDER).index(self.name)])

    def load(path):
        subject, name = next(key for key, value in paths.items() if value == Path(path))
        return InferenceOnly(subject, name)

    monkeypatch.setattr(logic, "load_validated_subject_data", lambda *args: frames)
    monkeypatch.setattr(logic, "load_model_metrics", lambda *args: pd.DataFrame(metrics))
    monkeypatch.setattr(logic, "load_artifact_manifest", lambda *args: manifest)
    monkeypatch.setattr(logic, "model_artifact_path", lambda directory, *args: original_path(tmp_path, *args))
    monkeypatch.setattr(logic, "load_model_artifact", load)
    st.cache_data.clear()
    st.cache_resource.clear()
    yield SimpleNamespace(frames=frames, metrics=pd.DataFrame(metrics), manifest=manifest,
                          paths=paths, predictions=predictions)
    st.cache_data.clear()
    st.cache_resource.clear()


def _app(page):
    app = AppTest.from_file(APP, default_timeout=20).run()
    app.radio(key="page_navigation").set_value(page).run()
    assert not app.exception
    return app


def test_top_navigation_has_four_destinations_and_no_sidebar_checklist(environment):
    app = _app("Overview")
    navigation = app.radio(key="page_navigation")
    assert navigation.proto.horizontal
    assert navigation.label == "Navigate"
    assert navigation.options == ["Overview", "Exploratory Analysis", "Model Comparison", "Prediction Demo"]
    assert not app.sidebar.radio and not app.sidebar.markdown
    for page in navigation.options:
        app.radio(key="page_navigation").set_value(page).run()
        assert not app.exception
        visible = " ".join(item.value for item in app.markdown)
        for message in ("Both datasets validated", "Saved metrics loaded", "Saved model files available"):
            assert message not in visible


def test_overview_subject_cards_and_donuts_use_only_selected_validated_records(environment):
    app = _app("Overview")
    for subject in logic.SUBJECTS:
        app.selectbox(key="overview_subject").set_value(subject).run()
        source = environment.frames[subject]
        assert [m.value for m in app.metric[:2]] == ["395", "649"]
        assert [m.value for m in app.metric[2:]] == [
            f"{source.G3.mean():.2f} / 20", f"{source.G3.median():.2f} / 20",
            f"{source.G3.std(ddof=1):.2f} points",
        ]
        plots = _plots(app)
        assert len(plots) == 5
        assert _array(plots[0]["data"][0]["customdata"]).sum() == len(source)
        for plot, field in zip(plots[1:], ("sex", "school", "schoolsup", "failures")):
            trace = plot["data"][0]
            expected = logic.attribute_distribution(source, field)
            assert trace["type"] == "pie" and trace["hole"] > 0
            assert list(trace["labels"]) == expected.category.tolist()
            np.testing.assert_array_equal(_array(trace["values"]), expected["count"])
            assert _array(trace["values"]).sum() == len(source)
            assert "%{value" in trace["hovertemplate"] and "%{percent" in trace["hovertemplate"]
    app.radio(key="page_navigation").set_value("Model Comparison").run()
    app.radio(key="page_navigation").set_value("Overview").run()
    assert app.selectbox(key="overview_subject").value == "Portuguese"


def test_unavailable_overview_does_not_display_archive_counts_as_loaded_students(environment, monkeypatch):
    def missing(*args):
        raise FileNotFoundError("Restore official source files")
    monkeypatch.setattr(logic, "load_validated_subject_data", missing)
    app = _app("Overview")
    assert [m.value for m in app.metric] == ["Unavailable", "Unavailable"]
    assert not _plots(app)
    assert any("Archive expects 395" in item.value for item in app.caption)
    assert any("Overview charts require" in item.value for item in app.warning)


def test_apply_all_filters_reset_and_subject_navigation_preserve_committed_cohorts(environment):
    app = _app("Exploratory Analysis")
    assert app.metric[0].value == "395"
    settings = {"school": ["MS"], "sex": ["F"], "studytime": [1, 2],
                "failures": [0, 1], "medu": [0, 1, 2, 3], "fedu": [0, 1, 2]}
    for name, values in settings.items():
        app.multiselect(key=f"{name}_Mathematics").set_value(values)
    app.slider(key="absences_Mathematics").set_value((0, 8))
    _button(app, "Apply filters").click().run()
    assert not app.exception
    source = environment.frames["Mathematics"]
    expected = source.loc[(source.school == "MS") & (source.sex == "F") &
        source.studytime.isin([1, 2]) & source.failures.isin([0, 1]) &
        source.Medu.isin([0, 1, 2, 3]) & source.Fedu.isin([0, 1, 2]) & source.absences.between(0, 8)]
    assert app.metric[0].value == str(len(expected))
    grade = _plots(app)[0]
    assert _array(grade["data"][0]["customdata"]).sum() == len(expected)
    assert _array(grade["data"][0]["y"]).sum() == pytest.approx(100)
    assert f"n={len(expected)}" in grade["layout"]["title"]["text"]
    app.selectbox(key="eda_subject").set_value("Portuguese").run()
    assert app.metric[0].value == "649"
    assert "Portuguese" in _plots(app)[0]["layout"]["title"]["text"]
    app.radio(key="page_navigation").set_value("Overview").run()
    app.radio(key="page_navigation").set_value("Exploratory Analysis").run()
    assert app.selectbox(key="eda_subject").value == "Portuguese"
    assert app.metric[0].value == "649"
    app.selectbox(key="eda_subject").set_value("Mathematics").run()
    assert app.metric[0].value == str(len(expected))
    app.radio(key="page_navigation").set_value("Overview").run()
    app.radio(key="page_navigation").set_value("Exploratory Analysis").run()
    assert app.metric[0].value == str(len(expected))
    _button(app, "Reset filters").click().run()
    assert not app.exception
    assert app.metric[0].value == "395"
    assert app.multiselect(key="school_Mathematics").value == ["GP", "MS"]
    assert app.slider(key="absences_Mathematics").value == (0, 18)


def test_unsubmitted_filter_edits_do_not_replace_the_applied_cohort(environment):
    app = _app("Exploratory Analysis")
    app.multiselect(key="school_Mathematics").set_value(["MS"]).run()
    assert app.metric[0].value == "395"
    # AppTest sends form values with the submit action rather than retaining browser drafts.
    app.multiselect(key="school_Mathematics").set_value(["MS"])
    _button(app, "Apply filters").click().run()
    assert app.metric[0].value == str((environment.frames["Mathematics"].school == "MS").sum())
    assert not app.exception


def test_empty_and_tiny_cohorts_are_labeled_and_recoverable(environment):
    app = _app("Exploratory Analysis")
    app.multiselect(key="school_Mathematics").set_value([])
    _button(app, "Apply filters").click().run()
    assert app.metric[0].value == "0" and not _plots(app)
    assert any("Reset filters" in item.value for item in app.warning)
    _button(app, "Reset filters").click().run()
    app.multiselect(key="school_Mathematics").set_value(["MS"])
    app.multiselect(key="sex_Mathematics").set_value(["F"])
    app.slider(key="absences_Mathematics").set_value((0, 0))
    _button(app, "Apply filters").click().run()
    assert not app.exception
    assert app.metric[0].value == "4"
    assert any("fewer than 20" in item.value for item in app.warning)
    assert any("fewer than five" in item.value for item in app.caption)
    for chart in _plots(app)[1:]:
        assert _array(chart["data"][0]["customdata"])[:, 0].sum() == 4
        assert all("n=" in category for category in chart["data"][0]["x"])


def test_grade_selection_and_all_five_association_views(environment):
    app = _app("Exploratory Analysis")
    app.multiselect(key="grades_Mathematics").set_value(["G1", "G2", "G3"]).run()
    assert [trace["name"] for trace in _plots(app)[0]["data"]] == ["G1", "G2", "G3"]
    for trace in _plots(app)[0]["data"]:
        assert _array(trace["customdata"]).sum() == 395
    assert [tab.proto.label for tab in app.get("tab")] == [logic.FACTOR_LABELS[factor] for factor in logic.ASSOCIATION_FACTORS]
    for plot in _plots(app)[1:]:
        assert _array(plot["data"][0]["customdata"])[:, 0].sum() == 395
    app.multiselect(key="grades_Mathematics").set_value([]).run()
    assert any("at least one grade period" in item.value for item in app.warning)
    assert len(_plots(app)) == 5
    app.multiselect(key="grades_Mathematics").set_value(["G3"]).run()
    assert len(_plots(app)) == 6 and not app.exception


def test_metric_and_subject_switches_use_saved_values(environment):
    app = _app("Model Comparison")
    for subject in logic.SUBJECTS:
        app.selectbox(key="metrics_subject").set_value(subject).run()
        for metric in ["mae", "rmse", "r2"]:
            app.selectbox(key="metric_chart_select").set_value(metric).run()
            assert not app.exception
            plot = _plots(app)[0]
            saved = environment.metrics.loc[environment.metrics.subject == subject, metric]
            np.testing.assert_allclose(_array(plot["data"][0]["y"]), saved)
            assert subject in plot["layout"]["title"]["text"]
            assert ("R²" if metric == "r2" else metric.upper()) in plot["layout"]["title"]["text"]
            if metric == "r2":
                assert min(_array(plot["data"][0]["y"])) < 0


def test_model_comparison_selection_empty_state_and_navigation_restore(environment):
    app = _app("Model Comparison")
    app.multiselect(key="compare_models_Mathematics").set_value(["Random Forest"]).run()
    app.selectbox(key="metric_chart_select").set_value("rmse").run()
    assert list(_plots(app)[0]["data"][0]["x"]) == ["Random Forest"]
    np.testing.assert_array_equal(_array(_plots(app)[0]["data"][0]["y"]), [3.0])
    app.radio(key="page_navigation").set_value("Overview").run()
    app.radio(key="page_navigation").set_value("Model Comparison").run()
    assert app.multiselect(key="compare_models_Mathematics").value == ["Random Forest"]
    assert app.selectbox(key="metric_chart_select").value == "rmse"
    app.multiselect(key="compare_models_Mathematics").set_value([]).run()
    assert not _plots(app) and not app.exception
    assert any("at least one model" in item.value for item in app.info)
    app.multiselect(key="compare_models_Mathematics").set_value(list(logic.MODEL_ORDER)).run()
    assert len(_array(_plots(app)[0]["data"][0]["y"])) == 3


def test_submitted_hypothetical_profile_and_model_are_restored_after_navigation(environment):
    app = _app("Prediction Demo")
    app.selectbox(key="prediction_model_Mathematics").set_value("Linear Regression").run()
    prefix = "prediction_Mathematics_Linear Regression_"
    app.selectbox(key=prefix + "age").set_value(17)
    app.selectbox(key=prefix + "studytime").set_value(3)
    _button(app, "Estimate final grade").click().run()
    app.radio(key="page_navigation").set_value("Overview").run()
    app.radio(key="page_navigation").set_value("Prediction Demo").run()
    assert app.selectbox(key="prediction_model_Mathematics").value == "Linear Regression"
    assert app.selectbox(key=prefix + "age").value == 17
    assert app.selectbox(key=prefix + "studytime").value == 3
    assert not app.success  # A result requires a fresh submission after navigation.


def test_missing_single_model_warns_and_keeps_other_evaluated_choices(environment):
    environment.paths["Mathematics", "Random Forest"].unlink()
    app = _app("Prediction Demo")
    assert app.selectbox(key="prediction_model_Mathematics").options == ["Dummy baseline", "Linear Regression"]
    assert any("Unavailable for Mathematics: Random Forest" in item.value for item in app.warning)
    _button(app, "Estimate final grade").click().run()
    assert not app.exception and environment.predictions[-1][1] == "Linear Regression"


def test_all_six_prediction_choices_have_exact_29_inputs_and_matching_metrics(environment):
    app = _app("Prediction Demo")
    for subject in logic.SUBJECTS:
        app.selectbox(key="prediction_subject").set_value(subject).run()
        for number, name in enumerate(logic.MODEL_ORDER):
            app.selectbox(key=f"prediction_model_{subject}").set_value(name).run()
            prefix = f"prediction_{subject}_{name}_"
            widgets = [widget for widget in app.selectbox if widget.key.startswith(prefix)]
            expected = tuple(environment.manifest["subjects"][subject]["predictor_columns"])
            assert {widget.key.removeprefix(prefix) for widget in widgets} == set(expected)
            assert len(widgets) == 29 and not app.metric
            app.selectbox(key=prefix + "age").set_value(17)
            app.selectbox(key=prefix + "studytime").set_value(3)
            _button(app, "Estimate final grade").click().run()
            assert not app.exception
            assert any(f"{10.25 + number:.2f} / 20" in item.value for item in app.success)
            used_subject, used_name, frame = environment.predictions[-1]
            assert (used_subject, used_name) == (subject, name)
            assert tuple(frame.columns) == expected and len(frame) == 1
            assert frame.age.iloc[0] == 17 and frame.studytime.iloc[0] == 3
            saved = environment.metrics.loc[(environment.metrics.subject == subject) & (environment.metrics.model == name)].iloc[0]
            assert [metric.value for metric in app.metric] == [f"{saved[key]:.3f}" for key in ["mae", "rmse", "r2"]]
    assert len(environment.predictions) == 6


def test_missing_raw_data_uses_labeled_snapshot_and_blocks_prediction(environment, monkeypatch):
    def missing(*args):
        raise FileNotFoundError("Raw inputs intentionally unavailable in this software test")
    monkeypatch.setattr(logic, "load_validated_subject_data", missing)
    app = _app("Exploratory Analysis")
    app.selectbox(key="static_eda_subject").set_value("Portuguese").run()
    assert not app.exception
    assert "committed snapshot" in _plots(app)[0]["layout"]["title"]["text"]
    assert _array(_plots(app)[0]["data"][0]["customdata"]).sum() == 649
    assert not app.slider
    app.radio(key="page_navigation").set_value("Prediction Demo").run()
    assert not app.exception and not app.button
    assert any("validated raw subject files" in item.value for item in app.info)


@pytest.mark.parametrize("missing", ["metrics", "manifest", "artifacts", "corrupt_model"])
def test_unavailable_prediction_dependencies_never_invent_estimates(environment, monkeypatch, missing):
    def unavailable(*args):
        raise ValueError("Restore compatible local input files")
    if missing == "metrics":
        monkeypatch.setattr(logic, "load_model_metrics", unavailable)
    elif missing == "manifest":
        monkeypatch.setattr(logic, "load_artifact_manifest", unavailable)
    elif missing == "artifacts":
        for path in environment.paths.values():
            path.unlink()
    else:
        monkeypatch.setattr(logic, "load_model_artifact", unavailable)
    app = _app("Prediction Demo")
    if missing == "corrupt_model":
        _button(app, "Estimate final grade").click().run()
        assert any("saved model" in item.value for item in app.error)
    if missing == "metrics":
        app.radio(key="page_navigation").set_value("Model Comparison").run()
        assert not _plots(app)
        assert any("Model metrics are unavailable" in item.value for item in app.warning)
    assert not app.exception and not environment.predictions
    assert not any("estimated G3" in item.value for item in app.success)


def test_saved_course_findings_match_original_table_and_missing_table_has_recovery(environment, monkeypatch):
    app = _app("Overview")
    saved = pd.read_csv(APP.parents[1] / "reports" / "tables" / "course_welch_tests.csv")
    for subject in logic.SUBJECTS:
        app.selectbox(key="overview_subject").set_value(subject).run()
        visible = " ".join(item.value for item in app.markdown)
        tables = [item.value for item in app.dataframe]
        for index, row in enumerate(saved.loc[saved.subject == subject].itertuples()):
            assert f"p = {row.p_value:.6g}" in visible
            assert f"{row.mean_difference:.3f} grade points" in visible
            assert tables[index]["n"].tolist() == [row.n_1, row.n_2]
            assert tables[index]["Mean G3"].tolist() == [f"{row.mean_1:.3f}", f"{row.mean_2:.3f}"]
        assert "nominal, unadjusted" in visible
        assert "Associations do not establish causation" in visible
    original_read = pd.read_csv
    def missing_course(path, *args, **kwargs):
        if Path(path).name == "course_welch_tests.csv":
            raise FileNotFoundError("Course table intentionally unavailable")
        return original_read(path, *args, **kwargs)
    monkeypatch.setattr(pd, "read_csv", missing_course)
    app.run()
    assert not app.exception
    assert any("Restore reports/tables/course_welch_tests.csv" in item.value for item in app.warning)
