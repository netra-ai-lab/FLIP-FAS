"""Build dinov2-model.html from dinov2-model.src.html by embedding sample faces as data URIs."""
import base64, json
from pathlib import Path
HERE = Path(__file__).parent
SAMPLES = HERE.parents[3] / "research" / "study_page" / "samples"
uri = lambda n: "data:image/jpeg;base64," + base64.b64encode((SAMPLES / f"{n}.jpg").read_bytes()).decode()
src = (HERE / "dinov2-model.src.html").read_text()
samples = {k: [uri(f"{k}_0"), uri(f"{k}_1")] for k in ["C", "M", "O", "L", "S", "CA", "I", "N", "W"]}
out = src.replace("__IMG_O_0__", uri("O_0")).replace("__SAMPLES__", json.dumps(samples))
(HERE / "dinov2-model.html").write_text(out)
print(f"{len(out)/1024:.0f} KB")
