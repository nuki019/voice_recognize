"""Offline R2G4 submission runtime.

The heavy numerical/model dependencies are intentionally imported only when an
export is accessed.  This lets the no-model harness and unit-test discovery run
in a lightweight environment; the official runtime still resolves the same
exports when it is actually selected.
"""

__all__ = ["SubmissionRuntime", "factory", "load_model", "infer_model"]


def __getattr__(name: str):
    if name in __all__:
        from . import r2g4_runtime

        return getattr(r2g4_runtime, name)
    raise AttributeError(name)
