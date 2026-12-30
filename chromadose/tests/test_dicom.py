"""Tests for the DICOM RT Dose module.

The RTDose dataclass and resample_to_film are tested with synthetic data and
need no DICOM files. The import/export round-trip tests require pydicom and are
skipped when it is unavailable.
"""

import importlib.util
import warnings

import numpy as np
import pytest

from chromadose.io.dicom import (
    RTDose,
    extract_plane,
    load_dicom_dose,
    resample_to_film,
    save_dicom_dose,
)

_HAS_PYDICOM = importlib.util.find_spec("pydicom") is not None
requires_pydicom = pytest.mark.skipif(not _HAS_PYDICOM, reason="pydicom not installed")


def _decimal_string_lengths(dataset) -> list[int]:  # type: ignore[no-untyped-def]
    """Length as written of every DS value in the dataset, sequences included."""
    lengths = []
    for element in dataset.iterall():
        if element.VR == "DS":
            values = element.value if element.VM > 1 else [element.value]
            lengths += [len(getattr(v, "original_string", str(v))) for v in values]
    return lengths


class TestRTDose:
    def _make_rtdose(self) -> RTDose:
        """Create a synthetic RT Dose object."""
        dose = np.random.default_rng(42).random((3, 20, 30)) * 5.0
        return RTDose(
            dose=dose,
            pixel_spacing_mm=(2.5, 2.5),
            origin_mm=(0.0, 0.0, 0.0),
            patient_name="Test Patient",
            plan_label="IMRT QA",
        )

    def test_shape(self) -> None:
        rt = self._make_rtdose()
        assert rt.shape == (3, 20, 30)

    def test_n_slices(self) -> None:
        rt = self._make_rtdose()
        assert rt.n_slices == 3

    def test_slice_2d(self) -> None:
        rt = self._make_rtdose()
        s = rt.slice_2d(1)
        assert s.shape == (20, 30)
        np.testing.assert_array_equal(s, rt.dose[1])

    def test_max_dose_slice(self) -> None:
        rt = self._make_rtdose()
        idx, slc = rt.max_dose_slice()
        # Should be the slice with the highest max
        max_per_slice = [np.max(rt.dose[i]) for i in range(3)]
        assert idx == int(np.argmax(max_per_slice))
        assert slc.shape == (20, 30)


class TestResampleToFilm:
    @staticmethod
    def _rt(shape: tuple[int, int] = (10, 10), n: int = 1) -> RTDose:
        return RTDose(
            dose=np.ones((n, *shape)),
            pixel_spacing_mm=(1.0, 1.0),
            origin_mm=(0.0, 0.0, 0.0),
        )

    def test_film_larger_than_dose_warns_with_count(self) -> None:
        # dose 10x10 mm grid at 1 mm; film 14x10 at 1 mm -> 4 extra rows of 10 px = 40
        with pytest.warns(UserWarning, match=r"40 film pixels.*0 Gy"):
            resample_to_film(self._rt(), film_shape=(14, 10), film_pixel_size_mm=1.0)

    def test_film_larger_in_one_axis_only_warns_once(self) -> None:
        with pytest.warns(UserWarning) as rec:
            resample_to_film(self._rt(), film_shape=(10, 12), film_pixel_size_mm=1.0)
        assert len([w for w in rec if "dose grid" in str(w.message)]) == 1

    def test_film_within_dose_does_not_warn(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            resample_to_film(self._rt(), film_shape=(10, 10), film_pixel_size_mm=1.0)
            resample_to_film(self._rt(), film_shape=(5, 5), film_pixel_size_mm=1.0)

    @pytest.mark.parametrize("size", [0.0, -1.0, float("nan"), float("inf")])
    def test_invalid_pixel_size_raises(self, size: float) -> None:
        with pytest.raises(ValueError, match="film_pixel_size_mm"):
            resample_to_film(self._rt(), film_shape=(5, 5), film_pixel_size_mm=size)

    @pytest.mark.parametrize("shape", [(0, 5), (5, 0), (-1, 5)])
    def test_invalid_film_shape_raises(self, shape: tuple[int, int]) -> None:
        with pytest.raises(ValueError, match="film_shape"):
            resample_to_film(self._rt(), film_shape=shape, film_pixel_size_mm=1.0)

    @pytest.mark.parametrize("idx", [-1, 2, 5])
    def test_invalid_slice_index_raises(self, idx: int) -> None:
        with pytest.raises(ValueError, match="valid range is 0 to 1"):
            resample_to_film(
                self._rt(n=2), film_shape=(5, 5), film_pixel_size_mm=1.0, slice_index=idx
            )

    def test_same_resolution_centered(self) -> None:
        """Resampling at the same resolution should give similar values."""
        dose_2d = np.ones((20, 30)) * 2.0
        rt = RTDose(
            dose=dose_2d[np.newaxis],
            pixel_spacing_mm=(1.0, 1.0),
            origin_mm=(0.0, 0.0, 0.0),
        )
        resampled = resample_to_film(rt, film_shape=(20, 30), film_pixel_size_mm=1.0)
        np.testing.assert_allclose(resampled, 2.0, atol=0.01)

    def test_upsampled_preserves_dose(self) -> None:
        """Upsampling a uniform field should still be uniform."""
        dose_2d = np.ones((10, 10)) * 3.0
        rt = RTDose(
            dose=dose_2d[np.newaxis],
            pixel_spacing_mm=(2.0, 2.0),
            origin_mm=(0.0, 0.0, 0.0),
        )
        resampled = resample_to_film(rt, film_shape=(20, 20), film_pixel_size_mm=1.0)
        # Central region should be close to 3.0
        central = resampled[5:15, 5:15]
        np.testing.assert_allclose(central, 3.0, atol=0.01)

    def test_output_shape(self) -> None:
        dose_2d = np.ones((10, 10))
        rt = RTDose(
            dose=dose_2d[np.newaxis],
            pixel_spacing_mm=(1.0, 1.0),
            origin_mm=(0.0, 0.0, 0.0),
        )
        resampled = resample_to_film(rt, film_shape=(30, 40), film_pixel_size_mm=0.5)
        assert resampled.shape == (30, 40)

    def test_gradient_preserved(self) -> None:
        """A linear gradient should be preserved after resampling."""
        x = np.linspace(0, 5, 20)
        dose_2d = np.broadcast_to(x, (20, 20)).copy()
        rt = RTDose(
            dose=dose_2d[np.newaxis],
            pixel_spacing_mm=(1.0, 1.0),
            origin_mm=(0.0, 0.0, 0.0),
        )
        resampled = resample_to_film(rt, film_shape=(20, 20), film_pixel_size_mm=1.0)
        # Central column profile should be roughly linear
        col = resampled[10, 5:15]
        diffs = np.diff(col)
        # All differences should be positive (increasing)
        assert np.all(diffs > -0.1)


@requires_pydicom
class TestSaveDicomDose:
    def test_roundtrip_2d(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A 2D dose saved and reloaded should match within scaling precision."""
        rng = np.random.default_rng(0)
        dose = rng.random((25, 40)) * 6.0
        out = tmp_path / "dose.dcm"

        save_dicom_dose(
            dose, out,
            pixel_spacing_mm=(0.5, 0.5),
            patient_name="Film QA",
            patient_id="QA001",
            plan_label="VMAT",
        )

        rt = load_dicom_dose(out)
        assert rt.n_slices == 1
        assert rt.pixel_spacing_mm == (0.5, 0.5)
        # uint32 scaling -> effectively lossless at Gy scale.
        np.testing.assert_allclose(rt.slice_2d(0), dose, atol=1e-5)
        assert str(rt.patient_name) == "Film QA"
        assert rt.plan_label == "VMAT"

    def test_roundtrip_3d(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A 3D dose volume should round-trip with all slices preserved."""
        rng = np.random.default_rng(1)
        dose = rng.random((4, 10, 12)) * 3.0
        out = tmp_path / "vol.dcm"

        save_dicom_dose(dose, out, slice_spacing_mm=2.0)

        rt = load_dicom_dose(out)
        assert rt.shape == (4, 10, 12)
        np.testing.assert_allclose(rt.dose, dose, atol=1e-5)

    def test_zero_dose(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """An all-zero dose must not divide by zero and round-trips to zero."""
        out = tmp_path / "zero.dcm"
        save_dicom_dose(np.zeros((8, 8)), out)
        rt = load_dicom_dose(out)
        np.testing.assert_array_equal(rt.slice_2d(0), np.zeros((8, 8)))

    def test_negative_dose_clipped(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Negative dose (e.g. scanner noise) is clipped to 0, not wrapped around."""
        out = tmp_path / "negative.dcm"
        dose = np.array([[-0.5, 2.0], [1.0, -0.1]])
        save_dicom_dose(dose, out)
        rt = load_dicom_dose(out)
        expected = np.array([[0.0, 2.0], [1.0, 0.0]])
        np.testing.assert_allclose(rt.slice_2d(0), expected, atol=1e-5)

    def test_invalid_ndim(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A 1D array should raise ValueError."""
        with pytest.raises(ValueError, match="2D or 3D"):
            save_dicom_dose(np.zeros(5), tmp_path / "bad.dcm")

    def test_beam_is_referenced_not_copied(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """RT Dose has no beam attributes: a BEAM dose names the beam of its plan (PS3.3 C.8.8.3)."""
        import warnings

        import pydicom

        from chromadose.core.types import BeamGeometry

        out = tmp_path / "dose.dcm"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            save_dicom_dose(
                np.ones((8, 8)) * 2.0, out,
                plan_label="VMAT",
                dose_summation_type="BEAM",
                referenced_plan_sop_instance_uid="1.2.3",
                geometry=BeamGeometry(gantry_angle=90.0, collimator_angle=45.0, couch_angle=15.0,
                                      beam_name="LLAT", beam_number=2, fraction_group_number=3),
            )
        ds = pydicom.dcmread(str(out))
        for keyword in ("GantryAngle", "BeamLimitingDeviceAngle", "PatientSupportAngle", "BeamName", "RTPlanLabel"):
            assert keyword not in ds
        assert ds.DoseSummationType == "BEAM"
        group = ds.ReferencedRTPlanSequence[0].ReferencedFractionGroupSequence[0]
        assert group.ReferencedFractionGroupNumber == 3
        assert [b.ReferencedBeamNumber for b in group.ReferencedBeamSequence] == [2]

    def test_beam_with_a_plan_dose_warns(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        from chromadose.core.types import BeamGeometry

        out = tmp_path / "dose.dcm"
        with pytest.warns(UserWarning, match="beam is not recorded"):
            save_dicom_dose(
                np.ones((4, 4)), out, referenced_plan_sop_instance_uid="1.2.3",
                geometry=BeamGeometry(beam_number=1, fraction_group_number=1),
            )
        assert "ReferencedFractionGroupSequence" not in pydicom.dcmread(str(out)).ReferencedRTPlanSequence[0]

    def test_beam_dose_without_its_numbers_warns(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        with pytest.warns(UserWarning, match="fraction group"):
            save_dicom_dose(
                np.ones((4, 4)), tmp_path / "dose.dcm", dose_summation_type="BEAM",
                referenced_plan_sop_instance_uid="1.2.3",
            )

    def test_plan_label_in_dose_comment(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        out = tmp_path / "dose.dcm"
        save_dicom_dose(np.ones((4, 4)), out, plan_label="Head & Neck", referenced_plan_sop_instance_uid="1.2.3")
        ds = pydicom.dcmread(str(out))
        assert ds.DoseComment == "RT Plan: Head & Neck"
        assert load_dicom_dose(out).plan_label == "Head & Neck"

        # Another system's comment is not a label; a label from chromadose 0.11.0 is.
        ds.DoseComment = "checked"
        ds.save_as(str(out))
        assert load_dicom_dose(out).plan_label == ""
        ds.RTPlanLabel = "VMAT"
        ds.save_as(str(out))
        assert load_dicom_dose(out).plan_label == "VMAT"

        save_dicom_dose(np.ones((4, 4)), out, plan_label="x" * 80, referenced_plan_sop_instance_uid="1.2.3")
        assert len(pydicom.dcmread(str(out)).DoseComment) == 64


@requires_pydicom
class TestLoadDicomDoseChecks:
    def _saved(self, tmp_path):  # type: ignore[no-untyped-def]
        out = tmp_path / "dose.dcm"
        save_dicom_dose(np.ones((4, 4)) * 2.0, out, dose_summation_type="IMAGE")
        return out

    def test_roundtrip_no_warnings(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import warnings

        out = self._saved(tmp_path)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rt = load_dicom_dose(out)
        np.testing.assert_allclose(rt.slice_2d(0), 2.0, atol=1e-5)

    def test_relative_dose_units_rejected(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        out = self._saved(tmp_path)
        ds = pydicom.dcmread(str(out))
        ds.DoseUnits = "RELATIVE"
        ds.save_as(str(out))
        with pytest.raises(ValueError, match="RELATIVE"):
            load_dicom_dose(out)

    @pytest.mark.parametrize("units", ["GY", " gy "])
    def test_gy_dose_units_accepted(self, tmp_path, units) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        out = self._saved(tmp_path)
        ds = pydicom.dcmread(str(out))
        ds.DoseUnits = units
        ds.save_as(str(out))
        np.testing.assert_allclose(load_dicom_dose(out).slice_2d(0), 2.0, atol=1e-5)

    def test_missing_dose_units_accepted(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        out = self._saved(tmp_path)
        ds = pydicom.dcmread(str(out))
        del ds.DoseUnits
        ds.save_as(str(out))
        np.testing.assert_allclose(load_dicom_dose(out).slice_2d(0), 2.0, atol=1e-5)

    def test_missing_pixel_spacing_warns(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        out = self._saved(tmp_path)
        ds = pydicom.dcmread(str(out))
        del ds.PixelSpacing
        ds.save_as(str(out))
        with pytest.warns(UserWarning, match="1.0 mm"):
            rt = load_dicom_dose(out)
        assert rt.pixel_spacing_mm == (1.0, 1.0)


@requires_pydicom
class TestReferencedRTPlan:
    def test_sequence_written(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        out = tmp_path / "ref.dcm"
        save_dicom_dose(np.ones((4, 4)), out, referenced_plan_sop_instance_uid="1.2.3.4")
        ds = pydicom.dcmread(str(out))
        item = ds.ReferencedRTPlanSequence[0]
        assert item.ReferencedSOPInstanceUID == "1.2.3.4"
        assert item.ReferencedSOPClassUID == "1.2.840.10008.5.1.4.1.1.481.5"

    def test_no_warning_when_given(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            save_dicom_dose(
                np.ones((4, 4)), tmp_path / "a.dcm", referenced_plan_sop_instance_uid="1.2.3"
            )

    def test_warns_when_required_and_missing(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        out = tmp_path / "warn.dcm"
        with pytest.warns(UserWarning, match="ReferencedRTPlanSequence"):
            save_dicom_dose(np.ones((4, 4)), out)
        assert "ReferencedRTPlanSequence" not in pydicom.dcmread(str(out))

    def test_no_warning_for_non_requiring_type(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            save_dicom_dose(np.ones((4, 4)), tmp_path / "b.dcm", dose_summation_type="IMAGE")


@requires_pydicom
class TestLoadRTPlanReference:
    def test_returns_class_and_instance_uids(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        from chromadose.io.dicom import load_rt_plan_reference

        from .test_geometry import _write_rtplan

        plan = tmp_path / "plan.dcm"
        _write_rtplan(plan, [{"number": 1, "name": "AP", "gantry": 0.0, "collimator": 0.0, "couch": 0.0}])
        ds = pydicom.dcmread(str(plan))
        class_uid, instance_uid = load_rt_plan_reference(plan)
        assert class_uid == "1.2.840.10008.5.1.4.1.1.481.5"
        assert instance_uid == ds.SOPInstanceUID

    def test_non_plan_raises(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        from chromadose.io.dicom import load_rt_plan_reference

        dose_file = tmp_path / "dose.dcm"
        save_dicom_dose(np.ones((4, 4)), dose_file, referenced_plan_sop_instance_uid="1.2.3")
        with pytest.raises(ValueError, match="not an RT Plan"):
            load_rt_plan_reference(dose_file)


@requires_pydicom
class TestDicomDoseConformance:
    """Attribute-level check of RT Dose IOD required (type 1/2) attributes.

    dciodvfy (dicom3tools) is not installed in CI, so required attributes are
    asserted directly instead.
    """

    def test_required_attributes_present(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        out = tmp_path / "dose.dcm"
        dose = np.ones((3, 4, 5))
        save_dicom_dose(dose, out, patient_name="Test", patient_id="X1")
        ds = pydicom.dcmread(out)

        assert ds.SOPClassUID == "1.2.840.10008.5.1.4.1.1.481.2"
        assert ds.file_meta.MediaStorageSOPClassUID == ds.SOPClassUID
        assert ds.Modality == "RTDOSE"
        assert ds.SpecificCharacterSet == "ISO_IR 192"
        for kw in (
            "PatientName", "PatientID", "PatientBirthDate", "PatientSex",
            "StudyInstanceUID", "StudyDate", "StudyTime", "ReferringPhysicianName",
            "StudyID", "AccessionNumber", "SeriesInstanceUID", "SeriesNumber",
            "FrameOfReferenceUID", "PositionReferenceIndicator", "Manufacturer",
            "InstanceNumber", "ImagePositionPatient", "ImageOrientationPatient",
            "PixelSpacing", "SliceThickness", "DoseUnits", "DoseType",
            "DoseSummationType", "DoseGridScaling", "NumberOfFrames",
            "GridFrameOffsetVector", "FrameIncrementPointer",
        ):
            assert kw in ds, kw
        assert ds.DoseUnits == "GY"
        assert ds.DoseType == "PHYSICAL"
        assert len(ds.GridFrameOffsetVector) == int(ds.NumberOfFrames) == 3

    @pytest.mark.parametrize("max_dose", [2.0, 3.13, 1e-3, 71.7])
    def test_decimal_strings_fit_and_dose_survives(self, tmp_path, max_dose) -> None:  # type: ignore[no-untyped-def]
        """No decimal string (DS) may exceed 16 characters, and rounding them must not cost dose."""
        import pydicom

        dose = np.random.default_rng(0).random((3, 8, 9)) * max_dose
        dose[0, 0, 0] = max_dose
        out = tmp_path / "ds.dcm"
        save_dicom_dose(
            dose,
            out,
            pixel_spacing_mm=(25.4 / 72, 25.4 / 72),
            origin_mm=(-100 / 3, 1 / 3, -1e-7 / 3),
            slice_spacing_mm=1 / 3,
            referenced_plan_sop_instance_uid="1.2.3",
        )

        lengths = _decimal_string_lengths(pydicom.dcmread(str(out)))
        assert len(lengths) > 10
        assert max(lengths) <= 16
        np.testing.assert_allclose(load_dicom_dose(out).dose, dose, rtol=0, atol=max_dose * 1e-9)

    def test_operators_name_present(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """OperatorsName is Type 2 in the RT Series module: present, may be empty."""
        import pydicom

        out = tmp_path / "op.dcm"
        save_dicom_dose(np.ones((4, 4)), out, referenced_plan_sop_instance_uid="1.2.3")
        assert "OperatorsName" in pydicom.dcmread(str(out))

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite_dose_rejected(self, tmp_path, bad) -> None:  # type: ignore[no-untyped-def]
        dose = np.ones((4, 4))
        dose[1, 2] = bad
        with pytest.raises(ValueError, match="NaN or infinite"):
            save_dicom_dose(dose, tmp_path / "bad.dcm")
        assert not (tmp_path / "bad.dcm").exists()

    @pytest.mark.parametrize("spacing", [(-0.35, 0.35), (0.35, 0.0), (float("nan"), 0.35)])
    def test_bad_pixel_spacing_is_refused(self, spacing, tmp_path):
        path = tmp_path / "dose.dcm"
        with pytest.raises(ValueError, match="pixel_spacing_mm"):
            save_dicom_dose(np.ones((3, 4)), path, pixel_spacing_mm=spacing)
        assert not path.exists()

    def test_non_ascii_patient_name_roundtrip(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        out = tmp_path / "dose.dcm"
        save_dicom_dose(np.ones((4, 4)), out, patient_name="Müller^José")
        assert str(pydicom.dcmread(out).PatientName) == "Müller^José"


@pytest.mark.parametrize("origin", [(1., 0., 0.), (0., -2., 0.)])
def test_discarded_origin(origin):
    import warnings

    grid = np.arange(12.).reshape(1, 3, 4)

    def sample(xyz):
        rt = RTDose(dose=grid, pixel_spacing_mm=(1., 1.), origin_mm=xyz)
        return resample_to_film(rt, (3, 4), 1.)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = sample((0., 0., 0.))
        np.testing.assert_array_equal(sample((0., 0., 3.)), expected)
    with pytest.warns(UserWarning, match="origin_mm"):
        np.testing.assert_array_equal(sample(origin), expected)
    np.testing.assert_array_equal(expected, grid[0])


def _block_dose():
    """40x60 dose plane (1 mm), origin (100, -50) mm, 5x5 block of 10 Gy.

    Block covers rows 12..16, cols 30..34, so its centre is at patient
    x = 100 + 32 = 132 mm, y = -50 + 14 = -36 mm (DICOM PS3.3 C.7.6.2.1.1:
    ImagePositionPatient is the centre of the first voxel).
    """
    grid = np.zeros((1, 40, 60))
    grid[0, 12:17, 30:35] = 10.0
    return RTDose(dose=grid, pixel_spacing_mm=(1.0, 1.0), origin_mm=(100.0, -50.0, 0.0))


def _centroid(a):
    rr, cc = np.indices(a.shape)
    return (rr * a).sum() / a.sum(), (cc * a).sum() / a.sum()


def test_film_origin_places_feature():
    import warnings

    rt = _block_dose()
    # Film pixel (0, 0) centre at patient (120, -40) mm, 0.5 mm pixels.
    # Block centre (132, -36) -> col (132-120)/0.5 = 24, row (-36+40)/0.5 = 8.
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no origin-discarded warning
        out = resample_to_film(rt, (30, 40), 0.5, film_origin_mm=(120.0, -40.0))
    r, c = _centroid(out)
    assert abs(r - 8.0) < 0.5
    assert abs(c - 24.0) < 0.5

    # Shifting the film origin by +2 mm in x and -1 mm in y moves the block
    # by -4 columns and +2 rows.
    out2 = resample_to_film(rt, (30, 40), 0.5, film_origin_mm=(122.0, -41.0))
    r2, c2 = _centroid(out2)
    assert abs((c2 - c) - (-4.0)) < 0.5
    assert abs((r2 - r) - 2.0) < 0.5


def test_film_origin_none_unchanged_and_warns():
    rt = _block_dose()
    with pytest.warns(UserWarning, match="origin_mm"):
        a = resample_to_film(rt, (20, 20), 1.0)
    rt0 = RTDose(dose=rt.dose, pixel_spacing_mm=(1.0, 1.0), origin_mm=(0.0, 0.0, 0.0))
    np.testing.assert_array_equal(a, resample_to_film(rt0, (20, 20), 1.0))


def test_film_origin_outside_dose_warns_and_validates():
    rt = _block_dose()
    with pytest.warns(UserWarning, match="outside the dose grid"):
        resample_to_film(rt, (10, 10), 1.0, film_origin_mm=(0.0, 0.0))
    with pytest.raises(ValueError, match="film_origin_mm"):
        resample_to_film(rt, (10, 10), 1.0, film_origin_mm=(float("nan"), 0.0))


def test_film_origin_anisotropic_spacing_row_is_y_col_is_x():
    """PixelSpacing is [row (y), column (x)]; a swap would misplace the feature."""
    grid = np.zeros((1, 20, 30))
    grid[0, 10, 24] = 7.0  # row 10 -> y = 10*2 = 20 mm; col 24 -> x = 24*0.5 = 12 mm
    rt = RTDose(dose=grid, pixel_spacing_mm=(2.0, 0.5), origin_mm=(100.0, -50.0, 0.0))
    # feature at patient (x=112, y=-30); film origin (107, -35) at 1 mm -> row 5, col 5
    out = resample_to_film(rt, (11, 7), 1.0, film_origin_mm=(107.0, -35.0))
    r, c = np.unravel_index(np.argmax(out), out.shape)
    assert (r, c) == (5, 5)
    assert out[r, c] == pytest.approx(7.0)


def _dose_at(x, y, z):
    """A dose that is linear in each patient coordinate, so interpolation is exact."""
    return 100.0 + 0.5 * np.asarray(x) + 0.03 * np.asarray(y) - 0.2 * np.asarray(z)


def _linear_volume(sign_x: int = 1, sign_y: int = 1, sign_z: int = 1) -> RTDose:
    """8 slices x 10 rows x 12 columns, with axes running along +/- x, y and z."""
    x = -10.0 + sign_x * 2.5 * np.arange(12)
    y = 30.0 + sign_y * 2.0 * np.arange(10)
    z = -5.0 + sign_z * 3.0 * np.arange(8)
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    return RTDose(
        dose=_dose_at(xx, yy, zz), pixel_spacing_mm=(2.0, 2.5), origin_mm=(-10.0, 30.0, -5.0),
        orientation=(sign_x, 0, 0, 0, sign_y, 0), slice_positions_mm=tuple(z),
    )


class TestExtractPlane:
    @pytest.mark.parametrize("signs", [(1, 1, 1), (-1, -1, 1), (1, 1, -1)])
    @pytest.mark.parametrize(
        ("plane", "axis"), [("axial", 2), ("coronal", 1), ("sagittal", 0)],
    )
    def test_dose_and_position_of_every_pixel(self, signs, plane, axis) -> None:
        vol = _linear_volume(*signs)
        # A position between two grid planes, inside the grid for every sign.
        first = vol.origin_mm[axis]
        position = first + signs[axis] * 7.3
        got = extract_plane(vol, plane, position)

        assert got.n_slices == 1
        _, rows, cols = got.dose.shape
        along_row, along_col = np.array(got.orientation[:3]), np.array(got.orientation[3:])
        points = (
            np.array(got.origin_mm)
            + np.arange(rows)[:, None, None] * got.pixel_spacing_mm[0] * along_col
            + np.arange(cols)[None, :, None] * got.pixel_spacing_mm[1] * along_row
        )
        np.testing.assert_allclose(points[..., axis], position)
        np.testing.assert_allclose(got.dose[0], _dose_at(*np.moveaxis(points, -1, 0)))

    def test_layout_head_at_the_top(self) -> None:
        vol = _linear_volume()
        assert extract_plane(vol, "coronal", 35.0).orientation == (1, 0, 0, 0, 0, -1)
        assert extract_plane(vol, "sagittal", 0.0).orientation == (0, 1, 0, 0, 0, -1)
        assert extract_plane(vol, "coronal", 35.0).origin_mm == (-10.0, 35.0, 16.0)

    def test_last_plane_of_the_grid_is_allowed(self) -> None:
        got = extract_plane(_linear_volume(), "axial", 16.0)
        np.testing.assert_allclose(got.dose[0], _linear_volume().dose[-1])

    def test_errors(self) -> None:
        vol = _linear_volume()
        with pytest.raises(ValueError, match="plane must be"):
            extract_plane(vol, "oblique", 0.0)
        with pytest.raises(ValueError, match="outside the dose grid"):
            extract_plane(vol, "coronal", 0.0)
        with pytest.raises(ValueError, match="single slice"):
            extract_plane(extract_plane(vol, "axial", 0.0), "axial", 0.0)
        kwargs = {"dose": vol.dose, "pixel_spacing_mm": (2.0, 2.5), "origin_mm": vol.origin_mm}
        with pytest.raises(ValueError, match="not known"):
            extract_plane(RTDose(**kwargs), "axial", 0.0)
        with pytest.raises(ValueError, match="not axial"):
            extract_plane(RTDose(**kwargs, orientation=(1, 0, 0, 0, 0, -1)), "axial", 0.0)
        uneven = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0)
        with pytest.raises(ValueError, match="evenly spaced"):
            extract_plane(RTDose(**kwargs, slice_positions_mm=uneven), "axial", 0.5)


def test_film_origin_refuses_a_dose_that_is_not_axial() -> None:
    coronal = extract_plane(_linear_volume(), "coronal", 35.0)
    with pytest.raises(ValueError, match="needs an axial dose"):
        resample_to_film(coronal, (5, 5), 1.0, film_origin_mm=(0.0, 0.0))


@requires_pydicom
@pytest.mark.parametrize(
    ("offsets", "expected"),
    [
        ([0, 3, 6], (-5.0, -2.0, 1.0)),  # offsets from ImagePositionPatient
        ([-5, -2, 1], (-5.0, -2.0, 1.0)),  # the patient z itself
        ([0, -3, -6], (-5.0, -8.0, -11.0)),
        (None, None),
    ],
)
def test_slice_positions_and_orientation_are_read(tmp_path, offsets, expected) -> None:
    import pydicom

    path = tmp_path / "dose.dcm"
    save_dicom_dose(np.ones((3, 4, 5)), path, origin_mm=(1.0, 2.0, -5.0), slice_spacing_mm=3.0)
    ds = pydicom.dcmread(path)
    ds.ImageOrientationPatient = [-1, 0, 0, 0, -1, 0]
    if offsets is None:
        del ds.GridFrameOffsetVector
    else:
        ds.GridFrameOffsetVector = offsets
    ds.save_as(path)

    rt = load_dicom_dose(path)
    assert rt.slice_positions_mm == expected
    assert rt.orientation == (-1, 0, 0, 0, -1, 0)


@requires_pydicom
@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("sign_z", [1, -1])
@pytest.mark.parametrize(("sign_x", "sign_y"), [(1, 1), (-1, -1), (-1, 1), (1, -1)])
def test_planes_of_a_file_are_where_the_patient_coordinates_say(
    tmp_path, sign_x: int, sign_y: int, sign_z: int, absolute: bool
) -> None:
    """Head or feet first, supine or prone: feet first used to come out upside down."""
    import pydicom

    vol = _linear_volume(sign_x, sign_y, sign_z)
    z = np.array(vol.slice_positions_mm)
    path = tmp_path / "dose.dcm"
    save_dicom_dose(vol.dose, path, vol.pixel_spacing_mm, vol.origin_mm, slice_spacing_mm=3.0)
    ds = pydicom.dcmread(path)
    ds.ImageOrientationPatient = list(vol.orientation)
    normal_z = sign_x * sign_y  # z part of rows x columns
    ds.GridFrameOffsetVector = list(z if absolute else (z - z[0]) * normal_z)
    ds.save_as(path)

    rt = load_dicom_dose(path)
    assert rt.slice_positions_mm == vol.slice_positions_mm
    middle = float(z.mean())
    for plane, position in (("axial", middle), ("coronal", 30.0 + sign_y * 7.3), ("sagittal", -10.0 + sign_x * 7.3)):
        got, want = extract_plane(rt, plane, position), extract_plane(vol, plane, position)
        assert got.origin_mm == pytest.approx(want.origin_mm)
        np.testing.assert_allclose(got.dose, want.dose, atol=1e-5)


@requires_pydicom
class TestDoseType:
    """Film measures physical dose; RT Dose can also hold a biological dose or a difference."""

    @staticmethod
    def _file(tmp_path, dose_type):  # type: ignore[no-untyped-def]
        import pydicom

        path = tmp_path / "dose.dcm"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            save_dicom_dose(np.full((4, 4), 2.0), path)
        ds = pydicom.dcmread(str(path))
        if dose_type is None:
            del ds.DoseType
        else:
            ds.DoseType = dose_type
        ds.save_as(str(path))
        return path

    def test_difference_is_refused(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(ValueError, match="DoseType ERROR"):
            load_dicom_dose(self._file(tmp_path, "ERROR"))

    @pytest.mark.parametrize("dose_type", ["EFFECTIVE", "CODED"])
    def test_other_dose_gives_a_warning(self, tmp_path, dose_type) -> None:  # type: ignore[no-untyped-def]
        path = self._file(tmp_path, dose_type)
        with pytest.warns(UserWarning, match=f"DoseType {dose_type}"):
            assert load_dicom_dose(path).dose.max() == pytest.approx(2.0)

    @pytest.mark.parametrize("dose_type", ["PHYSICAL", "", None])
    def test_physical_or_missing_is_silent(self, tmp_path, dose_type) -> None:  # type: ignore[no-untyped-def]
        path = self._file(tmp_path, dose_type)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            load_dicom_dose(path)
