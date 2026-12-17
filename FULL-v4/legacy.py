"""Minimal encoder interface for the frozen v4 engine."""
from pathlib import Path
from functools import lru_cache
import sys
V = Path(__file__).resolve().parent
sys.path.insert(0, str(V.parent))
from src.features import visual
from src.features.visual import torch, np, cv, DEVICE
visual.backbone = lru_cache(2)(visual.backbone.__wrapped__)
