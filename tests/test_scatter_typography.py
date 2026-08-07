import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_scatter_uses_readable_axis_typography():
    app_path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(app_path).run(timeout=30)

    assert not app.exception
    assert any(
        header.value == "Predicted vs chronological age" for header in app.header
    )
    scatter = json.loads(app.get("plotly_chart")[0].proto.spec)

    for axis_name in ("xaxis", "yaxis"):
        axis = scatter["layout"][axis_name]
        assert axis["tickfont"]["size"] >= 16
        assert axis["title"]["font"]["size"] >= 20
        assert axis["automargin"] is True


def test_scatter_typography_is_adjustable():
    app_path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(app_path).run(timeout=30)

    assert not app.exception
    assert len(app.slider) == 1
    assert app.slider[0].label == "Chart text size"
    assert app.slider[0].value == 16
    assert app.slider[0].proto.min == 12
    assert app.slider[0].proto.max == 24

    app.slider[0].set_value(12).run(timeout=30)
    minimum_scatter = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert minimum_scatter["layout"]["legend"]["font"]["size"] == 12

    app.slider[0].set_value(22).run(timeout=30)
    scatter = json.loads(app.get("plotly_chart")[0].proto.spec)

    for axis_name in ("xaxis", "yaxis"):
        axis = scatter["layout"][axis_name]
        assert axis["tickfont"]["size"] == 22
        assert axis["title"]["font"]["size"] == 26

    assert scatter["layout"]["legend"]["font"]["size"] == 20
    assert scatter["layout"]["legend"]["title"]["font"]["size"] == 20
