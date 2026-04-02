"""brain_sim: a lightweight computational neuroscience sandbox for GAD-style circuit simulations.

Core modules are importable without GUI/visualization extras.
Optional components are available via `brain_sim.network_viz` and `brain_sim.gui3`.
"""

from __future__ import annotations

__version__ = "0.3.0"

# Core data and models
from .connectome_data import connectome
from .diagnostics import PatientProfile, calculate_gad_severity, set_simulation_parameters

# Drives
from .drives import (
    AdaptiveDrive,
    BurstDrive,
    EnvironmentalDrive,
    ExternalDrive,
    MultiFrequencyDrive,
    SleepArchitectureDrive,
    StochasticDrive,
)

# Logging
from .logger import logger
from .neuromodulator import Neuromodulator
from .region import BrainRegion, NeuronSubclass

# Simulation core
from .simulation import SimulationWithAnalytics
from .synapse_matrix import SynapseMatrix, SynapseParams

# Treatments and diagnostics
from .treatments import (
    CBT,
    SNRI,
    SSRI,
    Benzodiazepine,
    Exposure,
    Mindfulness,
    SleepTherapy,
    Treatment,
    TreatmentManager,
    rTMS,
)

# Optional visualization is intentionally NOT imported at package import-time.
# Some visualization stacks (e.g., PyVista/VTK) can be slow or hang when imported
# in headless environments. Import explicitly when needed:
#   from brain_sim.network_viz import load_brain_mesh, plot_complete_brain_network
load_brain_mesh = None
plot_complete_brain_network = None

__all__ = [
    "connectome",
    "BrainRegion",
    "NeuronSubclass",
    "SynapseMatrix",
    "SynapseParams",
    "Neuromodulator",
    "ExternalDrive",
    "StochasticDrive",
    "BurstDrive",
    "SleepArchitectureDrive",
    "AdaptiveDrive",
    "EnvironmentalDrive",
    "MultiFrequencyDrive",
    "Treatment",
    "SSRI",
    "SNRI",
    "Benzodiazepine",
    "CBT",
    "Exposure",
    "rTMS",
    "Mindfulness",
    "SleepTherapy",
    "TreatmentManager",
    "PatientProfile",
    "calculate_gad_severity",
    "set_simulation_parameters",
    "SimulationWithAnalytics",
    "logger",
    "load_brain_mesh",
    "plot_complete_brain_network",
]
