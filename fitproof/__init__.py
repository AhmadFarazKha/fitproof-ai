"""FitProof AI: an agent that knows which measurement it is still missing."""
from .clip import ClipDesign, check_fit, default_knowledge, design_from_knowledge
from .engine import (
    AgentRun,
    estimate_fit,
    next_best_measurement,
    run_agent,
    sample_true_object,
    value_of_information,
)
from .uncertainty import Dimension, PrinterModel

__version__ = "1.0.0"
__all__ = [
    "AgentRun", "ClipDesign", "Dimension", "PrinterModel", "check_fit",
    "default_knowledge", "design_from_knowledge", "estimate_fit",
    "next_best_measurement", "run_agent", "sample_true_object",
    "value_of_information", "__version__",
]
