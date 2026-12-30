"""Tests for IEC 61217 beam geometry: the BeamGeometry type and RT Plan reader.

The BeamGeometry validation tests need no DICOM. The RT Plan reader tests build
a synthetic plan with pydicom and are skipped when pydicom is unavailable.
"""

import importlib.util

import pytest

from chromadose.core.types import BeamGeometry
from chromadose.io.dicom import load_beam_geometry

_HAS_PYDICOM = importlib.util.find_spec("pydicom") is not None
requires_pydicom = pytest.mark.skipif(not _HAS_PYDICOM, reason="pydicom not installed")


class TestBeamGeometry:
    def test_defaults(self) -> None:
        g = BeamGeometry()
        assert g.gantry_angle == 0.0
        assert g.beam_number is None

    def test_valid_angles(self) -> None:
        g = BeamGeometry(gantry_angle=180.0, collimator_angle=90.0, couch_angle=350.0)
        assert g.couch_angle == 350.0

    @pytest.mark.parametrize("angle", [-1.0, 360.0, 400.0, float("nan")])
    def test_out_of_range_angle_raises(self, angle: float) -> None:
        with pytest.raises(ValueError, match="degrees"):
            BeamGeometry(gantry_angle=angle)


def _write_rtplan(path, beams) -> None:  # type: ignore[no-untyped-def]
    """Write a minimal DICOM RT Plan with the given beams (list of dicts)."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    rt_plan_storage = "1.2.840.10008.5.1.4.1.1.481.5"
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = rt_plan_storage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    ds.SOPClassUID = rt_plan_storage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "RTPLAN"
    ds.PatientName = "Test"
    ds.PatientID = "T1"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()

    beam_seq = []
    for b in beams:
        beam = Dataset()
        beam.BeamNumber = b["number"]
        beam.BeamName = b["name"]
        beam.TreatmentDeliveryType = b.get("delivery", "TREATMENT")
        if "radiation" in b:
            beam.RadiationType = b["radiation"]
        cp = Dataset()
        cp.ControlPointIndex = 0
        cp.GantryAngle = b["gantry"]
        cp.BeamLimitingDeviceAngle = b["collimator"]
        cp.PatientSupportAngle = b["couch"]
        cp.NominalBeamEnergy = b.get("energy", 6.0)
        cp.SourceToSurfaceDistance = b.get("ssd", 900.0)
        beam.ControlPointSequence = [cp]
        beam_seq.append(beam)
    ds.BeamSequence = beam_seq

    # Every beam is in fraction group 1 unless it says otherwise; None leaves it out.
    groups: dict[int, list[Dataset]] = {}
    for b in beams:
        group = b.get("group", 1)
        if group is not None:
            ref = Dataset()
            ref.ReferencedBeamNumber = b["number"]
            groups.setdefault(group, []).append(ref)
    group_seq = []
    for number, refs in groups.items():
        item = Dataset()
        item.FractionGroupNumber = number
        item.ReferencedBeamSequence = refs
        group_seq.append(item)
    ds.FractionGroupSequence = group_seq

    try:
        ds.save_as(str(path), enforce_file_format=True)
    except TypeError:
        ds.save_as(str(path), write_like_original=False)


@requires_pydicom
class TestLoadBeamGeometry:
    def test_fraction_group(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A beam gets its fraction group, or None if the plan names none or several."""
        import pydicom

        angles = {"gantry": 0.0, "collimator": 0.0, "couch": 0.0}
        plan = tmp_path / "plan.dcm"
        _write_rtplan(plan, [
            {"number": 1, "name": "A", "group": 1, **angles},
            {"number": 2, "name": "B", "group": 2, **angles},
            {"number": 3, "name": "C", "group": None, **angles},
        ])
        assert [b.fraction_group_number for b in load_beam_geometry(plan)] == [1, 2, None]

        ds = pydicom.dcmread(str(plan))
        ds.FractionGroupSequence[1].ReferencedBeamSequence[0].ReferencedBeamNumber = 1
        ds.save_as(str(plan))
        assert [b.fraction_group_number for b in load_beam_geometry(plan)] == [None, None, None]

    def test_reads_treatment_beams(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        plan = tmp_path / "plan.dcm"
        _write_rtplan(plan, [
            {"number": 1, "name": "AP", "gantry": 0.0, "collimator": 0.0, "couch": 0.0, "energy": 6.0},
            {"number": 2, "name": "LLAT", "gantry": 90.0, "collimator": 45.0, "couch": 10.0, "energy": 10.0},
        ])

        beams = load_beam_geometry(plan)
        assert len(beams) == 2
        assert beams[0].beam_name == "AP"
        assert beams[1].gantry_angle == 90.0
        assert beams[1].collimator_angle == 45.0
        assert beams[1].couch_angle == 10.0
        assert beams[1].beam_energy_mv == 10.0
        assert beams[1].ssd_mm == 900.0

    def test_electron_energy_is_in_mev(self, tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
        """NominalBeamEnergy is in MV or MeV, depending on the particle; it was always shown as MV."""
        import pydicom

        from chromadose.cli import main
        from chromadose.io.dicom_sr import save_dicom_sr

        angles = {"gantry": 0.0, "collimator": 0.0, "couch": 0.0}
        plan = tmp_path / "plan.dcm"
        _write_rtplan(plan, [
            {"number": 1, "name": "E9", "energy": 9.0, "radiation": "ELECTRON", **angles},
            {"number": 2, "name": "X6", "energy": 6.0, "radiation": "PHOTON", **angles},
            {"number": 3, "name": "U", "energy": 6.0, **angles},
        ])
        beams = load_beam_geometry(plan)
        assert [b.radiation_type for b in beams] == ["ELECTRON", "PHOTON", ""]
        assert [b.energy_unit for b in beams] == ["MeV", "MV", "MV"]

        assert main(["plan-geometry", "--plan", str(plan)]) == 0
        out = capsys.readouterr().out
        assert "9 MeV" in out and "6 MV" in out and "9 MV" not in out

        save_dicom_sr(tmp_path / "sr.dcm", geometry=beams[0])
        section = pydicom.dcmread(str(tmp_path / "sr.dcm")).ContentSequence[0].ContentSequence
        energy = next(i for i in section if i.ConceptNameCodeSequence[0].CodeMeaning == "Beam energy")
        assert energy.MeasuredValueSequence[0].MeasurementUnitsCodeSequence[0].CodeValue == "MeV"

    def test_setup_beams_excluded_by_default(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        plan = tmp_path / "plan.dcm"
        _write_rtplan(plan, [
            {"number": 1, "name": "TX", "gantry": 0.0, "collimator": 0.0, "couch": 0.0},
            {"number": 2, "name": "SETUP", "gantry": 0.0, "collimator": 0.0, "couch": 0.0,
             "delivery": "SETUP"},
        ])

        assert len(load_beam_geometry(plan)) == 1
        assert len(load_beam_geometry(plan, include_setup=True)) == 2

    def test_angles_wrapped_into_range(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A 360 deg angle from the plan wraps to 0, keeping BeamGeometry valid."""
        plan = tmp_path / "plan.dcm"
        _write_rtplan(plan, [
            {"number": 1, "name": "B", "gantry": 360.0, "collimator": 0.0, "couch": 0.0},
        ])
        assert load_beam_geometry(plan)[0].gantry_angle == 0.0

    def test_empty_elements_do_not_crash(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Present-but-empty DICOM elements fall back to defaults, not exceptions."""
        from pydicom.dataset import Dataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, generate_uid

        rt_plan_storage = "1.2.840.10008.5.1.4.1.1.481.5"
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = rt_plan_storage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = Dataset()
        ds.file_meta = file_meta
        ds.SOPClassUID = rt_plan_storage
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.Modality = "RTPLAN"

        beam = Dataset()
        beam.BeamNumber = None  # present but empty (Type 2)
        beam.BeamName = None
        cp = Dataset()
        cp.ControlPointIndex = 0
        cp.GantryAngle = None  # empty angle must not raise
        cp.BeamLimitingDeviceAngle = None
        cp.PatientSupportAngle = None
        beam.ControlPointSequence = [cp]
        ds.BeamSequence = [beam]

        plan = tmp_path / "empty.dcm"
        try:
            ds.save_as(str(plan), enforce_file_format=True)
        except TypeError:
            ds.save_as(str(plan), write_like_original=False)

        beams = load_beam_geometry(plan)
        assert len(beams) == 1
        g = beams[0]
        assert g.gantry_angle == 0.0
        assert g.beam_name == ""  # not the string "None"
        assert g.beam_number is None
        assert g.beam_energy_mv is None

    def test_non_rtplan_raises(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        import pydicom
        from pydicom.dataset import Dataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, generate_uid

        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = file_meta
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        not_a_plan = tmp_path / "img.dcm"
        try:
            ds.save_as(str(not_a_plan), enforce_file_format=True)
        except TypeError:
            ds.save_as(str(not_a_plan), write_like_original=False)

        with pytest.raises(ValueError, match="BeamSequence"):
            load_beam_geometry(not_a_plan)
        assert pydicom  # keep import referenced
