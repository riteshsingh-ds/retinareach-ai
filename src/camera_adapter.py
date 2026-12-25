"""Modular Hardware Abstraction Layer (HAL) for Live Retinal Screening Center.

Supports:
1. Browser Camera Input (Streamlit st.camera_input) — with explicit safety notice that
   standard laptop webcams are NOT retinal cameras.
2. USB Fundus Camera Adapter (OpenCV VideoCapture device enumeration).
3. Vendor SDK Adapter Interface (documented contract for clinical fundus camera SDKs).
4. Sample Retinal Demonstration Mode (clearly labelled genuine sample fundus images).
"""
from abc import ABC, abstractmethod
from pathlib import Path
import cv2
import numpy as np
from src.config import SAMPLE_IMAGES_DIR


class RetinalCameraAdapter(ABC):
    """Abstract interface for retinal camera hardware adapters."""

    @property
    @abstractmethod
    def adapter_name(self) -> str:
        pass

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        pass

    @abstractmethod
    def capture_frame(self, **kwargs) -> tuple[np.ndarray | None, str]:
        pass


class USBFundusCameraAdapter(RetinalCameraAdapter):
    """Adapter for compatible UVC/USB retinal cameras exposed via OS video devices."""

    @property
    def adapter_name(self) -> str:
        return "USB Retinal Camera (UVC/OpenCV)"

    def list_devices(self, max_indices: int = 3) -> list[int]:
        available = []
        for idx in range(max_indices):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(idx)
            if cap is not None and cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available.append(idx)
                cap.release()
        return available

    def is_available(self) -> tuple[bool, str]:
        devices = self.list_devices(max_indices=2)
        if not devices:
            return (
                False,
                "No compatible USB retinal camera detected on local video ports. "
                "Connect a UVC-compatible fundus camera or use Uploaded Fundus Image / Demo Mode.",
            )
        return True, f"Detected video device index(es): {devices}. Verify device is a clinical retinal camera before screening."

    def capture_frame(self, device_index: int = 0, **kwargs) -> tuple[np.ndarray | None, str]:
        cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(device_index)
        if cap is None or not cap.isOpened():
            return None, f"Could not open video device {device_index}."
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            return None, f"Failed to read frame from device {device_index}."
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return rgb, "Frame captured from USB video device."


class VendorSDKAdapter(RetinalCameraAdapter):
    """Interface stub & documentation for proprietary clinical fundus camera SDKs
    (e.g., Remidio, Forus 3nethra, Topcon, Carl Zeiss).
    """

    @property
    def adapter_name(self) -> str:
        return "Vendor Clinical Fundus SDK Adapter"

    def is_available(self) -> tuple[bool, str]:
        return (
            False,
            "Vendor SDK driver not installed. Implement `VendorSDKAdapter.capture_frame()` "
            "using the camera manufacturer's C++/Python DLL/SDK and DICOM/TWAIN bridge.",
        )

    def capture_frame(self, **kwargs) -> tuple[np.ndarray | None, str]:
        return None, "Vendor SDK hardware driver is not connected in this environment."


def get_sample_retinal_images() -> list[Path]:
    """Return sorted list of genuine sample retinal images (JPG, JPEG, PNG) bundled for demonstration."""
    if not SAMPLE_IMAGES_DIR.exists():
        return []
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        files.extend(SAMPLE_IMAGES_DIR.glob(ext))
    return sorted(set(files))
