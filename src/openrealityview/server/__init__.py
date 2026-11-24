"""Local HTTP/WebSocket demo server (CAMERA_GEOMETRY, NEURAL_UNTRAINED, ORACLE_DEBUG separated).

Import ``create_app`` lazily from :mod:`openrealityview.server.app`; importing this package does not
import the perception pipeline or the oracle loader.
"""

__all__ = ["create_app"]


def create_app(*args, **kwargs):  # noqa: ANN001, ANN201
    from .app import create_app as _create_app

    return _create_app(*args, **kwargs)
