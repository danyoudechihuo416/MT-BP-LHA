"""
paper_figures/offline.py
------------------------
A hard network guard for figure generation.

Every spatial figure is built from the frozen offline caches. This module makes
that checkable rather than assumed: once `forbid_network()` has run, any attempt
to open a socket or issue an HTTP request raises `NetworkAccessForbidden`, so a
figure that silently re-fetched a tile cannot be produced at all.

The guard is installed by the render scripts and is never imported by
scientific code.
"""

from __future__ import annotations

import socket


class NetworkAccessForbidden(RuntimeError):
    """Raised when figure generation attempts to reach the network."""


_INSTALLED = False


def forbid_network() -> None:
    """Block sockets and the `requests` entry points used by the importer."""
    global _INSTALLED
    if _INSTALLED:
        return

    def _blocked(*args, **kwargs):
        raise NetworkAccessForbidden(
            "figure generation attempted a network call; spatial figures are "
            "built from the frozen offline caches only")

    # Import the HTTP stack BEFORE patching. `ssl` subclasses `socket.socket`
    # at import time, so replacing the class first makes `import ssl` die with
    # an unrelated TypeError instead of a clear refusal.
    try:
        import requests
        import requests.sessions
    except ImportError:                            # pragma: no cover
        requests = None                            # type: ignore[assignment]

    # Patch the outbound METHODS rather than the socket class, so every module
    # that already subclassed `socket.socket` keeps working.
    socket.socket.connect = _blocked               # type: ignore[assignment]
    socket.socket.connect_ex = _blocked            # type: ignore[assignment]
    socket.create_connection = _blocked            # type: ignore[assignment]

    if requests is not None:
        requests.Session.request = _blocked        # type: ignore[assignment]
        requests.sessions.Session.request = _blocked  # type: ignore[assignment]
        for name in ("get", "post", "head", "put", "delete", "request"):
            if hasattr(requests, name):
                setattr(requests, name, _blocked)

    _INSTALLED = True


def network_guard_active() -> bool:
    return _INSTALLED
