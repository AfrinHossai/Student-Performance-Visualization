"""Exercise visible guidance and the existing navigation without local research inputs."""

from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

from student_performance import dashboard_logic


def test_responsible_use_is_visible_offline_and_four_pages_remain_usable(monkeypatch) -> None:
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("Research inputs intentionally unavailable in this test")

    for name in ("load_validated_subject_data", "load_model_metrics", "load_artifact_manifest"):
        monkeypatch.setattr(dashboard_logic, name, unavailable)
    st.cache_data.clear()
    st.cache_resource.clear()
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py", default_timeout=15).run()

    assert not app.exception
    pages = ["Overview", "Exploratory Analysis", "Model Comparison", "Prediction Demo"]
    assert list(app.radio(key="page_navigation").options) == pages
    assert "Bias, ethics, and responsible use" in [item.value for item in app.subheader]
    assert any("sole basis for grading, admission, or intervention decisions" in item.value for item in app.info)
    assert any("Similar subgroup errors do not prove fairness" in item.value for item in app.markdown)
    assert any("fictional composite" in item.value for item in app.markdown)
    for page in pages[1:]:
        app.radio(key="page_navigation").set_value(page).run()
        assert not app.exception, page
    assert any("sole basis for grading, admission, or intervention decisions" in item.value for item in app.warning)
    st.cache_data.clear()
    st.cache_resource.clear()
