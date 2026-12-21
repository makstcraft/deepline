"""Feature registry: how an optional module plugs into Deepline.

A feature is a folder under deepline/features/<name>/ whose __init__.py calls
register(Feature(...)). The app discovers every such folder at start-up and calls each
feature's start(app); stop(app) on exit. A feature that fails to load or start is logged
and skipped: it can never stop the macro from running.

    # deepline/features/example/__init__.py
    from deepline.features import Feature, register
    register(Feature("example", "One line on what it does", start=lambda app: None))

The macro's own parts (engine, detectors, controller, Fathom, stats, pings, totems, bait,
watchdog) are wired directly in app.py and are listed in docs/ARCHITECTURE.md; the registry
is for new, separable modules. Today no feature is registered, so start-up is unchanged.
"""
from __future__ import annotations

import importlib
import logging
import pkgutil
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger(__name__)


@dataclass
class Feature:
    name: str
    about: str
    start: Callable | None = None
    stop: Callable | None = None
    settings: dict = field(default_factory=dict)   # default settings under features.<name>


REGISTRY: dict[str, Feature] = {}


def register(f: Feature) -> Feature:
    if f.name in REGISTRY:
        raise ValueError(f"feature {f.name!r} registered twice")
    REGISTRY[f.name] = f
    return f


def discover() -> list[str]:
    """Import every package under deepline/features/ (each registers itself)."""
    for m in pkgutil.iter_modules(__path__):
        if not m.ispkg:
            continue
        try:
            importlib.import_module(f"{__name__}.{m.name}")
        except Exception:
            log.exception("feature %s failed to load; skipped", m.name)
    return sorted(REGISTRY)


def start_all(app) -> None:
    for f in REGISTRY.values():
        if f.start is None:
            continue
        try:
            f.start(app)
            log.info("feature started: %s", f.name)
        except Exception:
            log.exception("feature %s failed to start; skipped", f.name)


def stop_all(app) -> None:
    for f in REGISTRY.values():
        if f.stop is not None:
            try:
                f.stop(app)
            except Exception:
                log.exception("feature %s failed to stop", f.name)
