"""
inline_qa — Zero-GPU Industrial Inline Inspection & 60-Bin Rotary Telemetry Package.
"""
from .laser_line_sim import (
    DEFECT_TYPES,
    SKU_NAMES,
    SKU_SPECS,
    LaserScanSample,
    simulate_laser_scan,
)
from .temporal_gate import (
    ENTROPY_SPIKE_ENTER,
    ENTROPY_SPIKE_EXIT,
    TemporalGateTracker,
    TrackState,
    compute_label_shannon_entropy,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFECT_TYPES",
    "ENTROPY_SPIKE_ENTER",
    "ENTROPY_SPIKE_EXIT",
    "LaserScanSample",
    "SKU_NAMES",
    "SKU_SPECS",
    "TemporalGateTracker",
    "TrackState",
    "compute_label_shannon_entropy",
    "simulate_laser_scan",
]
