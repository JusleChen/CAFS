"""CAFS clinical EEG source localization and multifrequency HGA."""

from .version import __version__

__all__ = ["__version__", "solve_clinical", "solve_clinical_mne"]


def __getattr__(name):
    if name in {"solve_clinical", "solve_clinical_mne"}:
        from . import clinical

        return getattr(clinical, name)
    raise AttributeError(name)
