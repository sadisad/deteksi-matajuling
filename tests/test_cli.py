import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_cli_can_verify_models_without_importing_ml_backend() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--verify-models"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "verified"
    assert {item["id"] for item in payload["models"]} == {"eye_detector", "screening_detector"}


def test_cli_help_is_english() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0
    assert "Educational screening prototype" in result.stdout
    assert "--verify-models" in result.stdout
