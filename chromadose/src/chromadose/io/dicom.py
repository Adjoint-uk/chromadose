"""DICOM RT Dose file import and export.

Reads DICOM RT Dose files exported from treatment planning systems (TPS)
and converts them to numpy arrays for comparison with film measurements, and
writes measured film dose back out as an RT Dose file so it can be archived or
round-tripped into the TPS.

Requires the optional `pydicom` dependency:
    pip install chromadose[dicom]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from chromadose.core.types import BeamGeometry

# DICOM SOP Class UID for RT Dose Storage.
_RT_DOSE_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.481.2"
_RT_PLAN_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.481.5"
# DoseSummationType values that make ReferencedRTPlanSequence required (Type 1C)
# in the RT Dose module (PS3.3 C.8.8.3).
_PLAN_REF_SUMMATION_TYPES = frozenset(
    {
        "PLAN", "MULTI_PLAN", "FRACTION", "BEAM", "BRACHY",
        "FRACTION_SESSION", "BEAM_SESSION", "BRACHY_SESSION", "CONTROL_POINT",
    }
)
# Types for which that reference must also name the beam, and nothing below it.
_BEAM_SUMMATION_TYPES = frozenset({"BEAM", "BEAM_SESSION"})
# RT Dose has no attribute for the plan's label, so it goes into DoseComment after this.
_PLAN_LABEL_PREFIX = "RT Plan: "
_LO_MAX_LENGTH = 64


# ImageOrientationPatient of an axial plane with columns along +x and rows along +y.
_AXIAL = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


@dataclass(frozen=True)
class RTDose:
    """A dose distribution loaded from a DICOM RT Dose file.

    Attributes:
        dose: 3D dose array in Gy, shape (n_slices, H, W).
            For planar exports, n_slices = 1.
        pixel_spacing_mm: (row_spacing, col_spacing) in mm.
        origin_mm: (x, y, z) origin of the dose grid in mm (DICOM patient coords).
        patient_name: Patient name from DICOM header.
        plan_label: RT Plan label, if available.
        orientation: Direction cosines of the rows and columns (DICOM
            ImageOrientationPatient). The default is axial, columns along +x
            and rows along +y.
        slice_positions_mm: Position of each slice in mm, or None if unknown: the
            patient z for axial slices, otherwise the position along the slice normal.
    """

    dose: NDArray[np.floating]
    pixel_spacing_mm: tuple[float, float]
    origin_mm: tuple[float, float, float]
    patient_name: str = ""
    plan_label: str = ""
    orientation: tuple[float, ...] = _AXIAL
    slice_positions_mm: tuple[float, ...] | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.dose.shape

    @property
    def n_slices(self) -> int:
        return self.dose.shape[0]

    def slice_2d(self, index: int = 0) -> NDArray[np.floating]:
        """Extract a single 2D slice from the dose volume."""
        return self.dose[index]

    def max_dose_slice(self) -> tuple[int, NDArray[np.floating]]:
        """Return the slice containing the maximum dose."""
        max_per_slice = np.array([np.max(self.dose[i]) for i in range(self.n_slices)])
        idx = int(np.argmax(max_per_slice))
        return idx, self.dose[idx]


def load_dicom_dose(path: str | Path) -> RTDose:
    """Load a DICOM RT Dose file and return an RTDose object.

    Parameters:
        path: Path to the DICOM RT Dose file.

    Returns:
        RTDose with dose in Gy.

    Raises:
        ImportError: If pydicom is not installed.
        ValueError: If the file is not a valid RT Dose file, or its
            ``DoseUnits`` is present and is not ``GY`` (for example
            ``RELATIVE``); only absolute dose in Gy is supported. Also if its
            ``DoseType`` is ``ERROR``, a difference between two doses.

    Warns:
        UserWarning: If ``PixelSpacing`` is missing; 1.0 mm is assumed. Also if
            ``DoseType`` is not ``PHYSICAL``, such as ``EFFECTIVE``, a dose
            corrected for biological effect.
    """
    try:
        import pydicom
    except ImportError:
        raise ImportError(
            "pydicom is required for DICOM import. "
            "Install with: pip install chromadose[dicom]"
        )

    path = Path(path)
    ds = pydicom.dcmread(str(path))

    # Verify this is an RT Dose file
    if not hasattr(ds, "DoseGridScaling"):
        raise ValueError(f"File does not appear to be an RT Dose file: {path}")

    # DoseUnits is GY or RELATIVE (PS3.3 C.8.8.3). Relative dose cannot be
    # treated as absolute Gy, so refuse it rather than return a wrong dose.
    dose_units = _dicom_value(ds, "DoseUnits")
    if dose_units is not None and str(dose_units).strip().upper() != "GY":
        raise ValueError(
            f"Unsupported DoseUnits {str(dose_units).strip()!r} in {path}: "
            "only absolute dose in Gy (DoseUnits GY) is supported."
        )

    _check_dose_type(ds, path)

    # Extract dose array and scale to Gy
    dose_grid_scaling = float(ds.DoseGridScaling)
    pixel_data = ds.pixel_array.astype(np.float64)
    dose_gy = pixel_data * dose_grid_scaling

    # Ensure 3D: (slices, rows, cols)
    if dose_gy.ndim == 2:
        dose_gy = dose_gy[np.newaxis, :, :]

    # Pixel spacing
    if hasattr(ds, "PixelSpacing"):
        row_spacing = float(ds.PixelSpacing[0])
        col_spacing = float(ds.PixelSpacing[1])
    else:
        warnings.warn(
            f"PixelSpacing is missing from {path}; assuming 1.0 mm. "
            "Dose geometry may be wrong.",
            UserWarning,
            stacklevel=2,
        )
        row_spacing = 1.0
        col_spacing = 1.0

    # Origin
    if hasattr(ds, "ImagePositionPatient"):
        origin = tuple(float(x) for x in ds.ImagePositionPatient)
    else:
        origin = (0.0, 0.0, 0.0)

    orientation: tuple[float, ...] = _AXIAL
    if _dicom_value(ds, "ImageOrientationPatient") is not None:
        orientation = tuple(float(x) for x in ds.ImageOrientationPatient)

    # Patient info
    patient_name = str(getattr(ds, "PatientName", ""))
    # Files from chromadose 0.11.0 and earlier hold RTPlanLabel, which RT Dose does not define.
    plan_label = str(getattr(ds, "RTPlanLabel", ""))
    comment = str(getattr(ds, "DoseComment", ""))
    if not plan_label and comment.startswith(_PLAN_LABEL_PREFIX):
        plan_label = comment[len(_PLAN_LABEL_PREFIX):]

    return RTDose(
        dose=dose_gy,
        pixel_spacing_mm=(row_spacing, col_spacing),
        origin_mm=origin,  # type: ignore[arg-type]
        patient_name=patient_name,
        plan_label=plan_label,
        orientation=orientation,
        slice_positions_mm=_slice_positions(ds, dose_gy.shape[0], origin, orientation),
    )


def _check_dose_type(ds: Any, path: Path) -> None:
    """Refuse a dose difference, and warn about a dose that is not physical (DoseType, PS3.3 C.8.8.3)."""
    dose_type = str(_dicom_value(ds, "DoseType") or "PHYSICAL").strip().upper()
    if dose_type == "ERROR":
        raise ValueError(
            f"{path} holds a difference between two doses (DoseType ERROR), not a dose. "
            "Export the planned dose instead."
        )
    if dose_type != "PHYSICAL":
        what = "a dose corrected for biological effect" if dose_type == "EFFECTIVE" else "not physical dose"
        warnings.warn(
            f"The RT Dose is {what} (DoseType {dose_type}). Film measures physical dose, so the two should "
            "not agree. Export the physical dose.",
            UserWarning,
            stacklevel=3,
        )


def _slice_positions(
    ds: Any, n_slices: int, origin: tuple[float, ...], orientation: tuple[float, ...]
) -> tuple[float, ...] | None:
    """Position of each dose slice, or None if the file doesn't say.

    For axial slices this is the patient z, otherwise the position along the slice normal.
    GridFrameOffsetVector (PS3.3 C.8.8.3.2) starts with 0 and holds offsets from
    ImagePositionPatient along the normal (rows x columns), or, for axial slices only,
    holds the patient z itself. The normal of axial slices points to the feet (-z) when only
    one of the image axes is reversed, as in a dose for a patient lying feet first.
    """
    normal = np.cross(orientation[:3], orientation[3:])
    first = float(np.dot(origin, normal))
    direction = 1.0
    if np.allclose(np.abs(orientation), _AXIAL, atol=1e-3):
        first, direction = float(origin[2]), float(np.sign(normal[2]))
    if n_slices == 1:
        return (first,)
    offsets = _dicom_value(ds, "GridFrameOffsetVector")
    if offsets is None or len(offsets) != n_slices:
        return None
    values = np.array([float(v) for v in offsets])
    if values[0] == 0:
        values = first + direction * values
    return tuple(values.tolist())


def extract_plane(rt_dose: RTDose, plane: str, position_mm: float) -> RTDose:
    """Take one plane out of an axial dose volume, for a film that lay in that plane.

    A film across a beam from above (gantry 0) lies in a coronal plane, not in one
    of the axial slices of the dose file. The dose is interpolated linearly between
    the two nearest planes of the dose grid.

    The returned image is laid out as DICOM viewers show it:

    - ``"axial"`` (``position_mm`` is patient z): columns along +x, rows along +y;
    - ``"coronal"`` (patient y): columns along +x, rows along -z, head at the top;
    - ``"sagittal"`` (patient x): columns along +y, rows along -z, head at the top.

    A film may have been scanned turned or mirrored relative to this. Check it before
    comparing doses.

    Parameters:
        rt_dose: A dose volume with axial slices.
        plane: ``"axial"``, ``"coronal"`` or ``"sagittal"``.
        position_mm: Patient coordinate of the plane, in mm.

    Returns:
        RTDose with that one plane as its only slice.

    Raises:
        ValueError: If the plane is unknown or outside the dose grid, or the dose is
            not a volume of evenly spaced axial slices with known positions.
    """
    axes = {"axial": 0, "coronal": 1, "sagittal": 2}
    if plane not in axes:
        raise ValueError(f"plane must be 'axial', 'coronal' or 'sagittal', got {plane!r}")
    if rt_dose.n_slices < 2:
        raise ValueError("the dose has a single slice; a plane can only be taken from a volume")
    direction = np.asarray(rt_dose.orientation, dtype=float)
    if not np.allclose(np.abs(direction), _AXIAL, atol=1e-3):
        raise ValueError(
            f"the dose slices are not axial (ImageOrientationPatient {list(rt_dose.orientation)})"
        )
    if rt_dose.slice_positions_mm is None:
        raise ValueError("the positions of the dose slices are not known (GridFrameOffsetVector)")

    row_sp, col_sp = rt_dose.pixel_spacing_mm
    _, n_rows, n_cols = rt_dose.dose.shape
    z = np.asarray(rt_dose.slice_positions_mm, dtype=float)
    y = rt_dose.origin_mm[1] + np.arange(n_rows) * row_sp * np.sign(direction[4])
    x = rt_dose.origin_mm[0] + np.arange(n_cols) * col_sp * np.sign(direction[0])
    volume = rt_dose.dose[np.ix_(np.argsort(z), np.argsort(y), np.argsort(x))]
    x, y, z = np.sort(x), np.sort(y), np.sort(z)
    z_steps = np.diff(z)
    if not np.allclose(z_steps, z_steps[0], atol=0.01) or z_steps[0] <= 0:
        raise ValueError("the dose slices are not evenly spaced")

    axis = axes[plane]
    along = (z, y, x)[axis]
    if not along[0] - 1e-6 <= position_mm <= along[-1] + 1e-6:
        raise ValueError(
            f"{plane} plane at {position_mm:g} mm is outside the dose grid "
            f"({along[0]:g} to {along[-1]:g} mm)"
        )
    at = float(np.interp(position_mm, along, np.arange(along.size)))
    low = min(int(at), along.size - 2)
    before, after = np.take(volume, low, axis=axis), np.take(volume, low + 1, axis=axis)
    image = before + (at - low) * (after - before)

    z_step = float(z_steps[0])
    if plane == "axial":
        spacing, origin, orientation = (row_sp, col_sp), (x[0], y[0], position_mm), _AXIAL
    elif plane == "coronal":
        image = image[::-1]
        spacing, origin = (z_step, col_sp), (x[0], position_mm, z[-1])
        orientation = (1.0, 0.0, 0.0, 0.0, 0.0, -1.0)
    else:
        image = image[::-1]
        spacing, origin = (z_step, row_sp), (position_mm, y[0], z[-1])
        orientation = (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
    return RTDose(
        dose=image[np.newaxis],
        pixel_spacing_mm=spacing,
        origin_mm=(float(origin[0]), float(origin[1]), float(origin[2])),
        patient_name=rt_dose.patient_name,
        plan_label=rt_dose.plan_label,
        orientation=orientation,
    )


def _ds(value: float) -> str:
    """Format a number as a DICOM decimal string (DS), which may be at most 16 characters."""
    from pydicom.valuerep import format_number_as_ds

    return format_number_as_ds(float(value))


def save_dicom_dose(
    dose: NDArray[np.floating],
    path: str | Path,
    pixel_spacing_mm: tuple[float, float] = (1.0, 1.0),
    origin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    slice_spacing_mm: float = 1.0,
    patient_name: str = "",
    patient_id: str = "",
    plan_label: str = "",
    dose_summation_type: str = "PLAN",
    geometry: BeamGeometry | None = None,
    referenced_plan_sop_instance_uid: str | None = None,
    referenced_plan_sop_class_uid: str = _RT_PLAN_SOP_CLASS_UID,
) -> None:
    """Write a dose distribution to a DICOM RT Dose file.

    Produces a minimal RT Dose object (physical dose, units Gy) that
    round-trips through :func:`load_dicom_dose`. Dose is stored as unsigned
    32-bit integers with a ``DoseGridScaling`` factor, matching how treatment
    planning systems export RT Dose.

    Parameters:
        dose: Dose array in Gy. Either 2D (H, W) for a planar export or 3D
            (n_slices, H, W) for a volume.
        path: Output path for the DICOM file.
        pixel_spacing_mm: (row_spacing, col_spacing) in mm.
        origin_mm: (x, y, z) origin of the dose grid in mm (DICOM patient coords).
        slice_spacing_mm: Spacing between slices in mm (3D only).
        patient_name: Patient name for the DICOM header.
        patient_id: Patient ID for the DICOM header.
        plan_label: RT Plan label to record. RT Dose has no attribute for it,
            so it is written as "RT Plan: <label>" in DoseComment, which holds
            at most 64 characters; a longer label is cut.
        dose_summation_type: DICOM DoseSummationType, e.g. "PLAN" or "BEAM".
        geometry: The beam that gave the dose, from :func:`load_beam_geometry`,
            for DoseSummationType BEAM or BEAM_SESSION. Its fraction group and
            beam numbers go into ReferencedRTPlanSequence. RT Dose has no
            attributes for beam angles: they are read from the plan, or from the
            report written by :func:`save_dicom_sr`. With another type the beam
            cannot be recorded, and a UserWarning says so.
        referenced_plan_sop_instance_uid: SOP Instance UID of the RT Plan this
            dose was computed for. When given, a ReferencedRTPlanSequence is
            written. DICOM requires it for every DoseSummationType except
            PLAN_OVERVIEW and RECORD; if it is missing (PLAN is the default
            type), a UserWarning is emitted and the file is written without the
            sequence (not conformant). The same goes for BEAM without the
            numbers of the beam and its fraction group.
        referenced_plan_sop_class_uid: SOP Class UID of the referenced plan;
            defaults to RT Plan Storage.

    Raises:
        ImportError: If pydicom is not installed.
        ValueError: If the dose array is not 2D or 3D, or contains NaN or infinite values,
            or if a pixel spacing is not positive.
    """
    try:
        import pydicom
        from pydicom.dataset import Dataset, FileMetaDataset
        from pydicom.uid import UID, ExplicitVRLittleEndian, generate_uid
    except ImportError:
        raise ImportError(
            "pydicom is required for DICOM export. "
            "Install with: pip install chromadose[dicom]"
        )

    dose_arr = np.asarray(dose, dtype=np.float64)
    if dose_arr.ndim == 2:
        dose_arr = dose_arr[np.newaxis, :, :]
    elif dose_arr.ndim != 3:
        raise ValueError(f"dose must be 2D or 3D, got shape {dose.shape}")

    if not np.all(np.isfinite(dose_arr)):
        raise ValueError("dose contains NaN or infinite values, which RT Dose cannot store")

    if not all(np.isfinite(mm) and mm > 0 for mm in pixel_spacing_mm):
        raise ValueError(f"pixel_spacing_mm must be two positive finite numbers, got {pixel_spacing_mm}")

    n_slices, rows, cols = dose_arr.shape

    # Clip non-physical negative dose to zero: film measurements can dip
    # slightly below zero from noise, and such values would wrap around to huge
    # numbers when cast to an unsigned integer.
    dose_arr = np.clip(dose_arr, 0.0, None)

    # Scale to uint32 with a DoseGridScaling factor (as TPS systems do). Store
    # as little-endian regardless of host byte order, to match the Explicit VR
    # Little Endian transfer syntax the file is written with.
    max_dose = float(dose_arr.max())
    uint32_max = np.iinfo(np.uint32).max
    # Divide by the scaling as it is written (rounded to fit a DS), so that reading back is exact
    # to one step. The rounding can push the maximum just past uint32, hence the upper clip.
    dose_grid_scaling = _ds(max_dose / uint32_max if max_dose > 0 else 1.0)
    pixel_data = np.clip(np.round(dose_arr / float(dose_grid_scaling)), 0, uint32_max).astype("<u4")

    sop_class_uid = UID(_RT_DOSE_SOP_CLASS_UID)
    sop_instance_uid = generate_uid()

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = sop_class_uid
    file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    # UTF-8 so non-ASCII patient names / plan labels survive the round-trip.
    ds.SpecificCharacterSet = "ISO_IR 192"
    ds.SOPClassUID = sop_class_uid
    ds.SOPInstanceUID = sop_instance_uid

    when = datetime.now()

    # Patient module (Type 2 attributes must be present, may be empty)
    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.PatientBirthDate = ""
    ds.PatientSex = ""

    # General Study module
    ds.StudyInstanceUID = generate_uid()
    ds.StudyDate = when.strftime("%Y%m%d")
    ds.StudyTime = when.strftime("%H%M%S")
    ds.ReferringPhysicianName = ""
    ds.StudyID = ""
    ds.AccessionNumber = ""

    # General Series module
    ds.SeriesInstanceUID = generate_uid()
    ds.Modality = "RTDOSE"
    ds.SeriesNumber = 1
    ds.OperatorsName = ""  # Type 2 in the RT Series module

    # Frame of Reference module
    ds.FrameOfReferenceUID = generate_uid()
    ds.PositionReferenceIndicator = ""

    # General Equipment module
    ds.Manufacturer = "chromadose"

    # General Image / SOP common
    ds.InstanceNumber = 1
    ds.ContentDate = when.strftime("%Y%m%d")
    ds.ContentTime = when.strftime("%H%M%S")

    # Image geometry
    ds.ImagePositionPatient = [_ds(x) for x in origin_mm]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [_ds(pixel_spacing_mm[0]), _ds(pixel_spacing_mm[1])]
    ds.SliceThickness = _ds(slice_spacing_mm)

    # Image Pixel module
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows = rows
    ds.Columns = cols
    ds.BitsAllocated = 32
    ds.BitsStored = 32
    ds.HighBit = 31
    ds.PixelRepresentation = 0

    # RT Dose module
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = dose_summation_type
    if plan_label:
        ds.DoseComment = (_PLAN_LABEL_PREFIX + plan_label)[:_LO_MAX_LENGTH]
    if geometry is not None and dose_summation_type not in _BEAM_SUMMATION_TYPES:
        warnings.warn(
            f"the beam is not recorded: an RT Dose with DoseSummationType {dose_summation_type!r} "
            "cannot name one. Use 'BEAM' if the dose is of that beam alone.",
            UserWarning,
            stacklevel=2,
        )
    if referenced_plan_sop_instance_uid:
        ref = Dataset()
        ref.ReferencedSOPClassUID = UID(referenced_plan_sop_class_uid)
        ref.ReferencedSOPInstanceUID = UID(referenced_plan_sop_instance_uid)
        ds.ReferencedRTPlanSequence = [ref]
        if dose_summation_type in _BEAM_SUMMATION_TYPES:
            if geometry is None or geometry.beam_number is None or geometry.fraction_group_number is None:
                warnings.warn(
                    f"DoseSummationType {dose_summation_type!r} requires the numbers of the beam and "
                    "its fraction group, but geometry does not give both; the RT Dose file will not "
                    "be DICOM-conformant.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                beam_ref = Dataset()
                beam_ref.ReferencedBeamNumber = geometry.beam_number
                group_ref = Dataset()
                group_ref.ReferencedFractionGroupNumber = geometry.fraction_group_number
                group_ref.ReferencedBeamSequence = [beam_ref]
                ref.ReferencedFractionGroupSequence = [group_ref]
    elif dose_summation_type in _PLAN_REF_SUMMATION_TYPES:
        warnings.warn(
            f"DoseSummationType {dose_summation_type!r} requires "
            "ReferencedRTPlanSequence but no referenced_plan_sop_instance_uid "
            "was given; the RT Dose file will not be DICOM-conformant.",
            UserWarning,
            stacklevel=2,
        )
    ds.DoseGridScaling = dose_grid_scaling
    if n_slices > 1:
        ds.NumberOfFrames = n_slices
        ds.FrameIncrementPointer = pydicom.tag.Tag(0x3004, 0x000C)  # GridFrameOffsetVector
        ds.GridFrameOffsetVector = [_ds(i * slice_spacing_mm) for i in range(n_slices)]

    ds.PixelData = pixel_data.tobytes()

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Encoding is taken from file_meta.TransferSyntaxUID. The keyword argument
    # that enforces a compliant file was renamed in pydicom 3.0
    # (write_like_original -> enforce_file_format), so support both.
    try:
        ds.save_as(str(out), enforce_file_format=True)
    except TypeError:
        ds.save_as(str(out), write_like_original=False)


def _dicom_value(dataset: Any, name: str) -> Any:
    """Return a DICOM element value, treating present-but-empty as absent.

    DICOM Type 2 elements can exist with an empty value (``None`` or ``""``);
    ``getattr(..., default)`` would return that empty value rather than the
    default, so normalize both to ``None``.
    """
    value = getattr(dataset, name, None)
    return None if value == "" else value


def _opt_float(dataset: Any, name: str) -> float | None:
    value = _dicom_value(dataset, name)
    return float(value) if value is not None else None


def _angle(dataset: Any, name: str) -> float:
    """Read an angle in degrees, defaulting to 0 and wrapping into [0, 360)."""
    value = _opt_float(dataset, name)
    return value % 360.0 if value is not None else 0.0


def load_rt_plan_reference(path: str | Path) -> tuple[str, str]:
    """Read the SOP Class and SOP Instance UIDs of a DICOM RT Plan file.

    These identify the plan in the ReferencedRTPlanSequence of an RT Dose object
    (DICOM PS3.3 C.8.8.3, RT Dose module), which :func:`save_dicom_dose`
    requires for DoseSummationType PLAN.

    Parameters:
        path: Path to a DICOM RT Plan file.

    Returns:
        (SOPClassUID, SOPInstanceUID) of the plan.

    Raises:
        ImportError: If pydicom is not installed.
        ValueError: If the file has no BeamSequence (not an RT Plan) or no
            SOPInstanceUID.
    """
    try:
        import pydicom
    except ImportError:
        raise ImportError(
            "pydicom is required for DICOM import. "
            "Install with: pip install chromadose[dicom]"
        )

    ds = pydicom.dcmread(str(Path(path)), stop_before_pixels=True)
    if not hasattr(ds, "BeamSequence"):
        raise ValueError(f"File has no BeamSequence (not an RT Plan?): {path}")

    instance_uid = _dicom_value(ds, "SOPInstanceUID")
    if not instance_uid:
        raise ValueError(f"RT Plan has no SOPInstanceUID: {path}")
    class_uid = _dicom_value(ds, "SOPClassUID") or _RT_PLAN_SOP_CLASS_UID
    return str(class_uid), str(instance_uid)


def _fraction_groups_by_beam(plan: Any) -> dict[int, int]:
    """Map each beam number of an RT Plan to its fraction group, leaving out beams in several."""
    groups: dict[int, set[int]] = {}
    for group in getattr(plan, "FractionGroupSequence", None) or []:
        group_number = _dicom_value(group, "FractionGroupNumber")
        for ref in getattr(group, "ReferencedBeamSequence", None) or []:
            beam_number = _dicom_value(ref, "ReferencedBeamNumber")
            if group_number is not None and beam_number is not None:
                groups.setdefault(int(beam_number), set()).add(int(group_number))
    return {beam: numbers.pop() for beam, numbers in groups.items() if len(numbers) == 1}


def select_beam(beams: list[BeamGeometry], beam: str) -> BeamGeometry:
    """Find a beam by number or name.

    Numbers go first: they are unique in a plan, and a beam may be named after
    another's number.

    Raises:
        ValueError: If no beam matches. The message lists the beams.
    """
    beam = beam.strip()
    for b in beams:
        if b.beam_number is not None and str(b.beam_number) == beam:
            return b
    for b in beams:
        if b.beam_name == beam:
            return b
    names = ", ".join(b.beam_name or f"#{b.beam_number}" for b in beams)
    raise ValueError(f"Unknown beam '{beam}'; available beams: {names}")


def load_beam_geometry(
    path: str | Path, include_setup: bool = False
) -> list[BeamGeometry]:
    """Read treatment beam geometry (IEC 61217) from a DICOM RT Plan file.

    Gantry, collimator (beam-limiting device) and couch (patient support) angles
    are taken from each beam's first control point. RT Plan angles are already
    in the IEC 61217 convention, so no conversion is applied (only wrapping into
    [0, 360)).

    Parameters:
        path: Path to a DICOM RT Plan file.
        include_setup: If True, include setup beams (TreatmentDeliveryType
            "SETUP"); by default only treatment beams are returned.

    Returns:
        One BeamGeometry per beam, in plan order.

    Raises:
        ImportError: If pydicom is not installed.
        ValueError: If the file has no BeamSequence (not an RT Plan).
    """
    try:
        import pydicom
    except ImportError:
        raise ImportError(
            "pydicom is required for DICOM import. "
            "Install with: pip install chromadose[dicom]"
        )

    ds = pydicom.dcmread(str(Path(path)))
    if not hasattr(ds, "BeamSequence"):
        raise ValueError(f"File has no BeamSequence (not an RT Plan?): {path}")

    fraction_groups = _fraction_groups_by_beam(ds)
    beams: list[BeamGeometry] = []
    for beam in ds.BeamSequence:
        delivery = _dicom_value(beam, "TreatmentDeliveryType")
        if not include_setup and delivery == "SETUP":
            continue

        control_points = getattr(beam, "ControlPointSequence", None) or []
        cp0 = control_points[0] if control_points else None

        number = _dicom_value(beam, "BeamNumber")
        name = _dicom_value(beam, "BeamName")

        beams.append(
            BeamGeometry(
                gantry_angle=_angle(cp0, "GantryAngle") if cp0 is not None else 0.0,
                collimator_angle=_angle(cp0, "BeamLimitingDeviceAngle") if cp0 is not None else 0.0,
                couch_angle=_angle(cp0, "PatientSupportAngle") if cp0 is not None else 0.0,
                beam_name=str(name) if name is not None else "",
                beam_number=int(number) if number is not None else None,
                beam_energy_mv=_opt_float(cp0, "NominalBeamEnergy") if cp0 is not None else None,
                ssd_mm=_opt_float(cp0, "SourceToSurfaceDistance") if cp0 is not None else None,
                fraction_group_number=fraction_groups.get(int(number)) if number is not None else None,
                radiation_type=str(_dicom_value(beam, "RadiationType") or "").strip().upper(),
            )
        )
    return beams


def resample_to_film(
    rt_dose: RTDose,
    film_shape: tuple[int, int],
    film_pixel_size_mm: float,
    slice_index: int = 0,
    film_origin_mm: tuple[float, float] | None = None,
) -> NDArray[np.floating]:
    """Resample an RT Dose slice to match a film's pixel grid.

    By default this discards origin_mm and assumes the grids are centered on
    each other. Pass ``film_origin_mm`` to place the film in patient
    coordinates instead. Uses bilinear interpolation to resample the TPS dose
    grid onto the film measurement grid.

    Coordinate convention (DICOM PS3.3 C.7.6.2.1.1 and C.7.6.2.1.2): the
    ImagePositionPatient (``rt_dose.origin_mm``) is the (x, y, z) position in
    mm of the centre of the first voxel transmitted (row 0, column 0).
    PixelSpacing is (row spacing, column spacing), i.e. the distance between
    adjacent rows (along y) and between adjacent columns (along x).
    ``film_origin_mm`` needs an axial dose with columns along +x and rows along
    +y (ImageOrientationPatient = [1, 0, 0, 0, 1, 0]). Without it, the dose
    image is used as it is stored, whatever its orientation.

    Parameters:
        rt_dose: The RT Dose object.
        film_shape: (H, W) of the film in pixels.
        film_pixel_size_mm: Film pixel size in mm.
        slice_index: Which slice of the dose volume to use.
        film_origin_mm: Optional patient-coordinate (x, y) in mm of the
            centre of the film's first pixel (row 0, col 0). When given, the
            dose axes are ``rt_dose.origin_mm[:2]`` plus index times spacing,
            the film axes are ``film_origin_mm`` plus index times
            ``film_pixel_size_mm``, and the origin-discarded warning is not
            emitted. When None (default), both grids are centred on each other.

    Returns:
        2D dose array resampled to the film grid, shape (H, W).
    """
    from scipy.interpolate import RegularGridInterpolator

    if not np.isfinite(film_pixel_size_mm) or film_pixel_size_mm <= 0:
        raise ValueError(
            f"film_pixel_size_mm must be a positive finite number, got {film_pixel_size_mm}"
        )
    if len(film_shape) != 2 or any(n <= 0 for n in film_shape):
        raise ValueError(
            f"film_shape must be (H, W) with positive entries, got {film_shape}"
        )
    if not 0 <= slice_index < rt_dose.n_slices:
        raise ValueError(
            f"slice_index {slice_index} out of range; valid range is "
            f"0 to {rt_dose.n_slices - 1}"
        )

    if film_origin_mm is not None:
        if len(film_origin_mm) != 2 or not all(np.isfinite(film_origin_mm)):
            raise ValueError(
                f"film_origin_mm must be two finite numbers (x, y), got {film_origin_mm}"
            )
        if not np.allclose(rt_dose.orientation, _AXIAL, atol=1e-3):
            raise ValueError(
                "film_origin_mm needs an axial dose with columns along +x and rows along +y; "
                f"this one has ImageOrientationPatient {list(rt_dose.orientation)}"
            )

    if film_origin_mm is None and any(rt_dose.origin_mm[:2]):
        warnings.warn(
            "Discarding in-plane origin_mm. Dose and film grids are assumed "
            "centered on each other. Verify alignment before comparing doses.",
            UserWarning,
            stacklevel=2,
        )

    dose_2d = rt_dose.slice_2d(slice_index)
    dH, dW = dose_2d.shape
    row_sp, col_sp = rt_dose.pixel_spacing_mm

    fH, fW = film_shape
    dose_rows = np.arange(dH) * row_sp
    dose_cols = np.arange(dW) * col_sp
    film_rows = np.arange(fH) * film_pixel_size_mm
    film_cols = np.arange(fW) * film_pixel_size_mm
    if film_origin_mm is None:
        # Centre both grids on their own means (origin discarded)
        dose_rows -= dose_rows.mean()
        dose_cols -= dose_cols.mean()
        film_rows -= film_rows.mean()
        film_cols -= film_cols.mean()
    else:
        # Patient coordinates: rows along y, columns along x (see docstring)
        dose_cols += rt_dose.origin_mm[0]
        dose_rows += rt_dose.origin_mm[1]
        film_cols += film_origin_mm[0]
        film_rows += film_origin_mm[1]

    # Film pixels outside the dose grid are filled with 0 Gy; tell the user.
    tol = 1e-9
    outside = (
        (film_rows[:, None] < dose_rows.min() - tol)
        | (film_rows[:, None] > dose_rows.max() + tol)
        | (film_cols[None, :] < dose_cols.min() - tol)
        | (film_cols[None, :] > dose_cols.max() + tol)
    )
    n_outside = int(outside.sum())
    if n_outside:
        warnings.warn(
            f"Film grid extends beyond the dose plane (film "
            f"{(fH - 1) * film_pixel_size_mm:.1f} x {(fW - 1) * film_pixel_size_mm:.1f} mm, "
            f"dose {(dH - 1) * row_sp:.1f} x {(dW - 1) * col_sp:.1f} mm): "
            f"{n_outside} film pixels fall outside the dose grid and are filled "
            f"with 0 Gy. Gamma results there are not meaningful.",
            UserWarning,
            stacklevel=2,
        )

    # Interpolate
    interp = RegularGridInterpolator(
        (dose_rows, dose_cols), dose_2d,
        method="linear", bounds_error=False, fill_value=0.0,
    )

    film_row_grid, film_col_grid = np.meshgrid(film_rows, film_cols, indexing="ij")
    points = np.column_stack([film_row_grid.ravel(), film_col_grid.ravel()])

    resampled = interp(points).reshape(fH, fW)
    return resampled
