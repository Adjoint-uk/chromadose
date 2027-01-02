"""Tests for the PDF report generation module."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from chromadose.analysis.gamma import gamma_2d
from chromadose.analysis.profiles import (
    DoseProfile,
    compare_profiles,
    extract_row_profile,
)
from chromadose.core.types import DoseMap
from chromadose.io import report
from chromadose.io.report import generate_report


def _make_dose_map() -> DoseMap:
    """Create a simple synthetic dose map for testing."""
    x = np.linspace(0, 5, 30)
    dose = np.broadcast_to(x, (20, 30)).copy()
    return DoseMap(
        dose=dose,
        uncertainty=np.abs(dose) * 0.02,
        dose_r=dose * 0.98,
        dose_g=dose * 1.01,
        dose_b=dose * 1.00,
        method="micke",
    )


class TestReport:
    def test_basic_report_creates_file(self) -> None:
        """A basic report with just a dose map should create a PDF."""
        dm = _make_dose_map()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.pdf"
            result = generate_report(path, dm, title="Test Report")
            assert result.exists()
            assert result.stat().st_size > 0

    def test_report_with_gamma(self) -> None:
        """Report with gamma analysis should include gamma page."""
        dm = _make_dose_map()
        ref = dm.dose
        evl = dm.dose * 1.01  # 1% difference
        gamma = gamma_2d(ref, evl, dose_criteria=3.0, distance_criteria_mm=3.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report_gamma.pdf"
            result = generate_report(path, dm, gamma_result=gamma)
            assert result.exists()
            assert result.stat().st_size > 0

    def test_report_with_profiles(self) -> None:
        """Report with profiles should include profiles page."""
        dm = _make_dose_map()
        ref_profile = extract_row_profile(dm.dose, row=10, pixel_size_mm=1.0, label="TPS")
        evl_profile = extract_row_profile(dm.dose * 1.02, row=10, pixel_size_mm=1.0, label="Film")
        comp = compare_profiles(ref_profile, evl_profile)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report_profiles.pdf"
            result = generate_report(path, dm, profiles=[comp])
            assert result.exists()
            assert result.stat().st_size > 0

    def test_full_report(self) -> None:
        """Full report with all sections."""
        dm = _make_dose_map()
        ref = dm.dose
        evl = dm.dose * 1.01
        gamma = gamma_2d(ref, evl, dose_criteria=3.0, distance_criteria_mm=3.0)

        ref_profile = extract_row_profile(dm.dose, row=10, pixel_size_mm=1.0, label="TPS Inline")
        evl_profile = extract_row_profile(evl, row=10, pixel_size_mm=1.0, label="Film Inline")
        comp = compare_profiles(ref_profile, evl_profile)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "full_report.pdf"
            result = generate_report(
                path, dm,
                gamma_result=gamma,
                profiles=[comp],
                reference_dose=ref,
                title="IMRT QA Report",
                patient_id="TEST001",
                plan_name="Head & Neck IMRT",
                analyst="Auto Test",
                notes="Synthetic data for testing",
            )
            assert result.exists()
            assert result.stat().st_size > 1000  # Should be a reasonable size

    def test_report_returns_path(self) -> None:
        """generate_report should return the path to the PDF."""
        dm = _make_dose_map()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.pdf"
            result = generate_report(path, dm)
            assert result == path


def test_report_with_all_nan_dose_map_shows_na(tmp_path):
    import warnings

    import numpy as np

    from chromadose.core.types import DoseMap
    from chromadose.io.report import generate_report

    nan = np.full((8, 8), np.nan)
    dm = DoseMap(dose=nan, uncertainty=np.zeros((8, 8)), dose_r=nan, dose_g=nan, dose_b=nan, method="micke")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = generate_report(tmp_path / "nan.pdf", dm)
    assert out.exists() and out.stat().st_size > 0


class TestReportValidation:
    def test_reference_shape_mismatch(self) -> None:
        dm = _make_dose_map()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "r.pdf"
            with pytest.raises(ValueError, match=r"\(10, 10\).*\(20, 30\)"):
                generate_report(path, dm, reference_dose=np.zeros((10, 10)))
            assert not path.exists()

    def test_gamma_shape_mismatch(self) -> None:
        dm = _make_dose_map()
        small = np.ones((10, 10))
        gamma = gamma_2d(small, small, dose_criteria=3.0, distance_criteria_mm=3.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "r.pdf"
            with pytest.raises(ValueError, match="gamma map shape"):
                generate_report(path, dm, gamma_result=gamma)
            assert not path.exists()

    def test_missing_output_folder(self) -> None:
        dm = _make_dose_map()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nope" / "r.pdf"
            with pytest.raises(FileNotFoundError, match="nope"):
                generate_report(path, dm)
            assert not path.parent.exists()


@pytest.fixture
def pages(monkeypatch: pytest.MonkeyPatch) -> list:
    """The figures of the report, in page order."""
    figures: list = []
    save = report._save_page

    def keep(pdf, fig) -> None:
        figures.append(fig)
        save(pdf, fig)

    monkeypatch.setattr(report, "_save_page", keep)
    return figures


def test_plotting_of_the_caller_is_left_alone(tmp_path: Path) -> None:
    """Importing chromadose.io switched matplotlib to Agg, so notebook plots stopped showing."""
    code = (
        "import matplotlib; matplotlib.use('svg')\n"
        "import matplotlib.pyplot as plt; plt.figure()\n"
        "import numpy as np\n"
        "from chromadose.core.types import DoseMap\n"
        "from chromadose.io import generate_report\n"
        "d = np.ones((4, 4))\n"
        f"generate_report({str(tmp_path / 'r.pdf')!r}, DoseMap(d, d, d, d, d), reference_dose=d)\n"
        "print(matplotlib.get_backend(), plt.get_fignums())\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "svg [1]"


def _texts(figure) -> str:  # type: ignore[no-untyped-def]
    return "\n".join(t.get_text() for t in figure.texts)


def test_report_with_gamma_has_mm_axes_and_states_the_pixel_size(tmp_path: Path, pages: list) -> None:
    dm = _make_dose_map()
    reference = np.roll(dm.dose, 1, axis=1)
    gamma = gamma_2d(reference, dm.dose, pixel_size_mm=0.5)
    generate_report(tmp_path / "r.pdf", dm, gamma_result=gamma, reference_dose=reference)

    first, second = pages
    measured, _, difference, profile = first.axes[:4]
    assert measured.get_xlabel() == "Column (mm)"
    assert measured.images[0].get_extent() == pytest.approx((-0.25, 14.75, 9.75, -0.25))
    expected = (dm.dose - reference) / reference.max() * 100
    np.testing.assert_allclose(difference.images[0].get_array(), expected)
    reference_line, film_line = profile.lines
    assert film_line.get_xdata()[-1] == pytest.approx(14.5)
    np.testing.assert_allclose(film_line.get_ydata(), dm.dose[0])
    np.testing.assert_allclose(reference_line.get_ydata(), reference[0])
    assert "Pixel size: 0.5 mm" in _texts(second)
    for page in pages:
        assert "Research use only" in _texts(page)


def test_report_without_gamma_has_pixel_axes(tmp_path: Path, pages: list) -> None:
    dm = _make_dose_map()
    generate_report(tmp_path / "r.pdf", dm, reference_dose=dm.dose)
    assert pages[0].axes[0].get_xlabel() == "Column (pixels)"


@pytest.mark.parametrize("fill", [0.0, np.nan])
def test_report_with_empty_reference(tmp_path: Path, fill: float) -> None:
    dm = _make_dose_map()
    out = generate_report(tmp_path / "r.pdf", dm, reference_dose=np.full(dm.shape, fill))
    assert out.stat().st_size > 0


def test_long_notes_stay_on_the_page(tmp_path: Path, pages: list) -> None:
    generate_report(tmp_path / "r.pdf", _make_dose_map(), notes="a long note about this film " * 20)
    page = pages[0]
    box = next(text for text in page.texts if "Notes:" in text.get_text()).get_window_extent()
    assert box.x0 > 0 and box.x1 < page.bbox.width
