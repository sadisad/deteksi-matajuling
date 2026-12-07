from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_starts_in_english_without_loading_models() -> None:
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"))
    app.run(timeout=15)

    assert not app.exception
    assert app.title[0].value == "Strabismus Screening AI"
    assert any("not a medical diagnosis" in item.value for item in app.warning)
    assert app.radio[0].options == ["Upload image", "Camera"]
    assert app.button[0].label == "Run screening prototype"
    assert app.button[0].disabled


def test_camera_mode_keeps_warning_visible() -> None:
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"))
    app.run(timeout=15)
    app.radio[0].set_value("Camera").run()

    assert not app.exception
    assert any("not a medical diagnosis" in item.value for item in app.warning)
    assert app.button[0].disabled
