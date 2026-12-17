"""coverage-audit: who gets the conformal guarantee when an automated scoring
engine routes uncertain responses to human raters?"""
from .audit import AuditReport, audit
from .core import (conformal_quantile, conformal_sets, min_calibration_n,
                   nonconformity, prediction_sets, stratified_half_split)

__version__ = "0.1.0.dev0"
__all__ = ["audit", "AuditReport", "conformal_quantile", "conformal_sets",
           "min_calibration_n", "nonconformity", "prediction_sets",
           "stratified_half_split"]
