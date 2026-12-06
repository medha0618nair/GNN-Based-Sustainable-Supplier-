"""Public package API for the supplier-selection project."""
from __future__ import annotations

from .config import CRITERIA, CriteriaConfig, ModelConfig, TrainConfig
from .data import SupplierGraph, SupplierGraphBuilder, load_suppliers
from .models import DGIDiscriminator, DenseGATLayer, DenseSAGELayer, SupplierGNN
from .ranking import MCDMRanker, entropy_weights, topsis
from .train import GNNTrainer
from .utils import minmax_normalise, set_seed

__version__ = "1.0.0"
__author__ = "Salman Nawaz Malik"

__all__ = [
    "CRITERIA", "CriteriaConfig", "ModelConfig", "TrainConfig",
    "SupplierGraph", "SupplierGraphBuilder", "load_suppliers",
    "DenseSAGELayer", "DenseGATLayer", "SupplierGNN", "DGIDiscriminator",
    "GNNTrainer", "MCDMRanker", "entropy_weights", "topsis",
    "minmax_normalise", "set_seed",
]
