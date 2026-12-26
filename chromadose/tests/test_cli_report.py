"""Gamma criteria of the ``chromadose report`` command."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chromadose.analysis.gamma import gamma_2d
from chromadose.calibration import Calibration
from chromadose.cli import main


@pytest.fixture
def doses(tmp_path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """A reference, a film 2.5 % of the maximum higher on one half, and the report arguments."""
    reference = np.tile(np.linspace(0.2, 5.0, 30), (30, 1))
    measured = reference.copy()
    measured[:15] += 0.125
    np.save(tmp_path / "ref.npy", reference)
    np.save(tmp_path / "meas.npy", measured)
    args = ["report", "--measured", str(tmp_path / "meas.npy"), "--reference", str(tmp_path / "ref.npy"),
            "--pixel-size", "5", "-o", str(tmp_path / "report.pdf")]
    return reference, measured, args


@pytest.fixture
def reported(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """What the command passes to generate_report, which still runs."""
    from chromadose.io import report

    seen: dict[str, Any] = {}
    generate = report.generate_report

    def spy(*args: Any, **kwargs: Any) -> None:
        seen.update(kwargs)
        generate(*args, **kwargs)

    monkeypatch.setattr(report, "generate_report", spy)
    return seen


def test_report_uses_the_criteria_and_threshold(doses, reported) -> None:  # type: ignore[no-untyped-def]
    reference, measured, args = doses
    assert main([*args, "--criteria", "2/2", "--threshold", "30"]) == 0
    expected = gamma_2d(reference, measured, 2.0, 2.0, pixel_size_mm=5.0, dose_threshold_pct=30.0)
    default = gamma_2d(reference, measured, pixel_size_mm=5.0)
    result = reported["gamma_result"]
    assert result.pass_rate == expected.pass_rate != default.pass_rate
    assert result.points_evaluated == expected.points_evaluated != default.points_evaluated
    assert result.criteria == "2%/2mm global"


def test_report_defaults_are_unchanged(doses, reported) -> None:  # type: ignore[no-untyped-def]
    reference, measured, args = doses
    assert main(args) == 0
    assert reported["gamma_result"].pass_rate == gamma_2d(reference, measured, pixel_size_mm=5.0).pass_rate
    assert reported["gamma_result"].criteria == "3%/3mm global"


def test_pdf_shows_the_criteria(doses, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from matplotlib.figure import Figure

    titles = []
    suptitle = Figure.suptitle
    monkeypatch.setattr(Figure, "suptitle", lambda self, t, **kw: (titles.append(t), suptitle(self, t, **kw))[1])
    assert main([*doses[2], "--criteria", "2/2"]) == 0
    assert any("2%/2mm global" in t for t in titles)


def test_bad_criteria_are_a_usage_error(doses, capsys) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SystemExit) as exc:
        main([*doses[2], "--criteria", "3"])
    assert exc.value.code == 2
    assert "invalid --criteria" in capsys.readouterr().err


@pytest.mark.parametrize(("highest", "above"), [(3.0, True), (7.0, False)])
def test_report_says_what_the_calibration_covers(  # type: ignore[no-untyped-def]
    doses, reported, tmp_path: Path, highest: float, above: bool
) -> None:
    """--cal gives the calibration's dose range, and how much of the film reads above it."""
    dose = np.linspace(0.0, highest, 5)
    red, blue = (1.9 + 0.037 * dose) / (2.96 + dose), (6 + 0.1 * dose) / (12 + dose)
    Calibration.from_arrays(dose, red, red * 0.9, blue).save(tmp_path / "cal.json")

    assert main([*doses[2], "--cal", str(tmp_path / "cal.json")]) == 0
    assert reported["notes"].startswith(f"calibration cal.json, 0 to {highest:g} Gy.")
    assert ("above the highest calibration dose" in reported["notes"]) == above


def test_report_refuses_a_calibration_it_cannot_read(doses, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    assert main([*doses[2], "--cal", str(tmp_path / "missing.json")]) == 1
    (tmp_path / "bad.json").write_text("{}")
    assert main([*doses[2], "--cal", str(tmp_path / "bad.json")]) == 1
    assert "Traceback" not in capsys.readouterr().err
    assert not (tmp_path / "report.pdf").exists()
