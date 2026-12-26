"""nvidia-smi header parsing for the torch index choice: old ('CUDA Version') and new ('CUDA UMD Version') drivers."""

from openrealityview.release.env_check import parse_cuda_header

OLD = "| NVIDIA-SMI 580.95.05              Driver Version: 580.95.05      CUDA Version: 13.0     |"
NEW = "| NVIDIA-SMI 615.71.09              KMD Version: 615.71.09     CUDA UMD Version: 13.4     |"


def test_old_header():
    assert parse_cuda_header(OLD) == (13, 0)


def test_driver_615_header_with_umd_version():
    assert parse_cuda_header(NEW) == (13, 4)


def test_missing_version_is_none():
    assert parse_cuda_header("| NVIDIA-SMI 615.71.09 | no version here |") is None
    assert parse_cuda_header("") is None
