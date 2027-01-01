import json
from pathlib import Path

from spinalml_cli.board import detect_model_parameters


def test_detect_model_parameters_prefers_config_json(tmp_path: Path) -> None:
    model = tmp_path / "Model.scala"
    model.write_text("val x = conv2d(outChannels = 1000, kernelSize = 1)\n", encoding="utf-8")
    (tmp_path / "config.json").write_text(
        json.dumps({"io": {"output": {"bytes": 1000}}}), encoding="utf-8"
    )
    assert detect_model_parameters(model)["out_count"] == 1000


def test_detect_model_parameters_falls_back_to_out_channels(tmp_path: Path) -> None:
    model = tmp_path / "Model.scala"
    model.write_text(
        "val c1 = x.conv2d(outChannels = 64, kernelSize = 3)\n"
        "val c2 = c1.conv2d(outChannels = 1000, kernelSize = 1)\n",
        encoding="utf-8",
    )
    assert detect_model_parameters(model)["out_count"] == 1000


def test_detect_model_parameters_falls_back_on_invalid_config_json(tmp_path: Path) -> None:
    model = tmp_path / "Model.scala"
    model.write_text("val fc = Linear(128, outFeatures = 10)\n", encoding="utf-8")
    (tmp_path / "config.json").write_text("{not valid json", encoding="utf-8")
    assert detect_model_parameters(model)["out_count"] == 10
