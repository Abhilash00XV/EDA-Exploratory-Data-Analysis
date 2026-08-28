"""
EDA Promo — Module Package
==========================

Contains all backend logic modules:

- config:          Central configuration & constants
- data_loader:     File upload, parsing & validation
- preprocessing:   Data cleaning & transformation pipeline
- visualization:   Plotly chart generators
- insights:        AI insight engine
- report_generator: Self-contained HTML report builder
- utils:           Shared helper functions
"""

from modules import (
    config,
    data_loader,
    insights,
    preprocessing,
    report_generator,
    utils,
    visualization,
)

__all__ = [
    "config",
    "data_loader",
    "insights",
    "preprocessing",
    "report_generator",
    "utils",
    "visualization",
]

__version__ = config.APP_VERSION