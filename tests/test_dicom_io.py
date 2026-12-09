"""Slices are ordered by position, not by InstanceNumber (LumbarNet-25 lesson)."""
import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")

from pahs_lumbarai.dicom_io import load_series, patient_to_pixel, pixel_to_patient  # noqa: E402


def _write_series(root, study, series, order):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    d = root / str(study) / str(series)
    d.mkdir(parents=True)
    # Sagittal: rows along -z (feet), cols along +y; slices step along +x
    for k, inst in enumerate(order):
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(d / f"{inst}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.InstanceNumber = inst
        ds.ImagePositionPatient = [float(k * 4.0), -100.0, 50.0]
        ds.ImageOrientationPatient = [0, 1, 0, 0, 0, -1]
        ds.PixelSpacing = [0.5, 0.5]
        ds.Rows, ds.Columns = 8, 8
        ds.SamplesPerPixel, ds.BitsAllocated, ds.BitsStored, ds.HighBit = 1, 16, 16, 15
        ds.PixelRepresentation = 0
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelData = np.full((8, 8), k, np.uint16).tobytes()
        try:
            ds.save_as(d / f"{inst}.dcm", enforce_file_format=True)     # pydicom 3
        except TypeError:
            ds.save_as(d / f"{inst}.dcm", write_like_original=False)    # pydicom 2


def test_sorted_by_position_not_instance(tmp_path):
    # Instance numbers run backwards relative to anatomy, as on some vendors
    _write_series(tmp_path, 1, 2, order=[5, 4, 3, 2, 1])
    s = load_series(tmp_path, 1, 2)
    assert np.all(np.diff(s.positions) > 0)
    # file k sits at x = 4k mm and holds pixel value k: pixels travel with geometry
    k = (s.ipp[:, 0] / 4.0).astype(int)
    assert s.volume[:, 0, 0].astype(int).tolist() == k.tolist()
    assert np.all(np.abs(np.diff(k)) == 1)            # anatomically contiguous
    order = [5, 4, 3, 2, 1]
    assert s.instance_numbers.tolist() == [order[i] for i in k]
    assert s.volume[s.index_of_instance(5), 0, 0] == 0


def test_pixel_patient_round_trip(tmp_path):
    _write_series(tmp_path, 1, 2, order=[1, 2, 3, 4, 5])
    s = load_series(tmp_path, 1, 2)
    pt = pixel_to_patient(s, 2, x=3.0, y=6.0)
    idx, x, y = patient_to_pixel(s, pt)
    assert (idx, round(x, 6), round(y, 6)) == (2, 3.0, 6.0)
