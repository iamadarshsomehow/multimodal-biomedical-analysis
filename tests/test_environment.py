"""Check that the installed packages work. All inputs are synthetic."""

import importlib

import numpy as np
import pytest


@pytest.mark.parametrize(
    "name",
    [
        "cv2", "matplotlib", "PIL", "skimage", "pydicom", "SimpleITK", "scipy",
        "pandas", "wfdb", "medmnist", "torch", "torchvision", "monai", "sklearn",
        "jupyterlab",
    ],
)
def test_package_imports(name):
    importlib.import_module(name)


def test_opencv_median_filter_removes_speck():
    import cv2

    image = np.full((32, 32), 100, dtype=np.uint8)
    image[16, 16] = 255
    assert (cv2.medianBlur(image, 3) == 100).all()


def test_dicom_round_trip(tmp_path):
    from pydicom import dcmread
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    pixels = np.arange(64, dtype=np.uint16).reshape(8, 8)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    path = tmp_path / "tiny.dcm"
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.tobytes()
    ds.save_as(path, enforce_file_format=True)

    np.testing.assert_array_equal(dcmread(path).pixel_array, pixels)


def test_peaks_found_in_ecg_like_signal():
    from scipy.signal import find_peaks

    rate = 360  # samples per second
    t = np.arange(0, 5, 1 / rate)
    beats = np.arange(0.5, 5, 1.0)
    signal = sum(np.exp(-((t - b) ** 2) / (2 * 0.01**2)) for b in beats)
    signal = signal + 0.1 * np.sin(2 * np.pi * 0.3 * t)  # slow baseline drift

    peaks, _ = find_peaks(signal, height=0.5, distance=rate // 4)
    np.testing.assert_allclose(t[peaks], beats, atol=0.01)


def test_pytorch_training_step_lowers_loss():
    import torch

    torch.manual_seed(0)
    x = torch.randn(32, 4)
    y = x.sum(dim=1, keepdim=True)
    model = torch.nn.Linear(4, 1)
    optimiser = torch.optim.SGD(model.parameters(), lr=0.05)

    before = torch.nn.functional.mse_loss(model(x), y)
    before.backward()
    optimiser.step()
    after = torch.nn.functional.mse_loss(model(x), y)
    assert after < before
