from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.pipeline import run_pipeline

APP = Path(__file__).resolve().parents[1] / "src" / "app.py"


def test_empty_app(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRBNB_DATA", str(tmp_path))
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert "Run the data pipeline" in app.info[0].value


def test_prediction_form_and_invalid_input(raw_snapshot, tmp_path, monkeypatch):
    run_pipeline(tmp_path)
    monkeypatch.setenv("AIRBNB_DATA", str(tmp_path))
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception and len(app.metric) == 3
    app.button[0].click().run()
    assert not app.exception
    assert any(item.label == "Estimated nightly asking price" for item in app.metric)
    assert any(item.label == "Neighborhood / room-type median" for item in app.metric)
    fields = {field.label: field for field in app.number_input}
    fields["Number of reviews"].set_value(0)
    fields["Days since last review at this snapshot"].set_value(1)
    app.button[0].click().run()
    assert not app.exception
    assert "no reviews" in app.error[0].value
