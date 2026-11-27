# Section 9 — Buy&Sell Integration (Read Only)
# IS_PAPER=True  READ_ONLY=True
# QTM results are simulation references only — never decision inputs.
from .reader import QTMReader, QTMResult

__all__ = ["QTMReader", "QTMResult"]
