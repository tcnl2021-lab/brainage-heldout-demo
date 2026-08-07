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
