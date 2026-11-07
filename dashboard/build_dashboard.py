"""Build the single-file, offline dashboard: template + data.json + plotly.js inlined."""
import json
from pathlib import Path

import plotly

HERE = Path(__file__).resolve().parent
js = (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text(encoding="utf-8")
data = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
page = (HERE / "template.html").read_text(encoding="utf-8")
page = page.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
page = page.replace("__PLOTLY__", js.replace("</script", "<\\/script"))
(HERE / "dashboard.html").write_text(page, encoding="utf-8")
print("dashboard.html", round(len(page) / 1e6, 2), "MB")
