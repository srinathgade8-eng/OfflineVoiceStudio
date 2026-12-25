"""Prepares a raw Piper voice for sherpa-onnx: adds metadata and writes tokens.txt."""
import json, sys
from pathlib import Path
import onnx

folder = Path(sys.argv[1])
path = next(folder.glob("*.onnx"))
config = json.loads(Path(str(path) + ".json").read_text(encoding="utf-8"))
with open(folder / "tokens.txt", "w", encoding="utf-8", newline="\n") as f:
    for symbol, ids in config["phoneme_id_map"].items():
        if len(symbol) == 1:  # the speech library cannot read two-letter entries such as "aɪ"
            f.write(f"{symbol} {ids[0]}\n")
model = onnx.load(str(path))
meta = {"model_type": "vits", "comment": "piper", "language": config["language"]["name_english"],
        "voice": config["espeak"]["voice"], "has_espeak": 1, "n_speakers": config["num_speakers"],
        "sample_rate": config["audio"]["sample_rate"]}
for key, value in meta.items():
    item = model.metadata_props.add()
    item.key, item.value = key, str(value)
onnx.save(model, str(path))
