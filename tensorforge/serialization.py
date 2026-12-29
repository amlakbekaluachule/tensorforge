"""Model checkpointing: save and resume training, exactly.

``checkpoint.py`` in this library is *gradient* checkpointing (activation
recomputation).  This module is the other kind: serialising a training
run — model parameters, optimizer state, scheduler state and the step
counter — to a single ``.npz`` file so a run can be stopped and resumed
with a bit-exact continuation.

File format (version 1): a zip of NumPy arrays plus one ``__header__``
entry holding UTF-8 JSON::

    {"format": "tensorforge-checkpoint", "version": 1,
     "library_version": ..., "step": <int>, "meta": {...},
     "param_shapes": [[...], ...],
     "state": <skeleton>}

State dicts (optimizer, scheduler, meta) are flattened generically:
every ``numpy`` array becomes a numbered ``state_NNNN`` entry and the
JSON skeleton records where it belongs, so nested dicts/lists of arrays
round-trip without per-class glue.  Loading validates the format tag,
the version, and every parameter shape before touching the model —
a mismatched checkpoint raises instead of silently corrupting a run.

Resume exactness: parameters are restored as float64 copies, optimizer
buffers (Adam's m/v and step count, SGD's velocity) and the scheduler's
step count come back with them, and a deterministic training loop then
reproduces the uninterrupted trajectory to float64 round-off.  The
test suite pins this at atol=1e-12 over a save/continue vs
load/continue pair of runs.
"""

from __future__ import annotations

import json

import numpy as np

FORMAT = "tensorforge-checkpoint"
VERSION = 1


def _flatten(state, arrays: list, prefix="state"):
    """Replace ndarrays in a nested state by {'__array__': index} markers."""
    if isinstance(state, np.ndarray):
        arrays.append(np.asarray(state))
        return {"__array__": len(arrays) - 1}
    if isinstance(state, dict):
        return {str(k): _flatten(v, arrays) for k, v in state.items()}
    if isinstance(state, (list, tuple)):
        return [_flatten(v, arrays) for v in state]
    if isinstance(state, (bool, int, float, str)) or state is None:
        return state
    raise TypeError(f"cannot checkpoint value of type {type(state).__name__}")


def _unflatten(node, arrays):
    if isinstance(node, dict):
        if set(node) == {"__array__"}:
            return arrays[node["__array__"]]
        return {k: _unflatten(v, arrays) for k, v in node.items()}
    if isinstance(node, list):
        return [_unflatten(v, arrays) for v in node]
    return node


def save_checkpoint(path, model, optimizer=None, scheduler=None, step: int = 0,
                    meta: dict | None = None) -> str:
    """Write a versioned checkpoint of model (+ optimizer/scheduler) state."""
    from . import __version__

    params = model.parameters()
    arrays: list[np.ndarray] = []
    payload = {f"param_{i:04d}": np.array(p.data, dtype=np.float64)
               for i, p in enumerate(params)}
    state = {
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    skeleton = _flatten(state, arrays)
    for j, arr in enumerate(arrays):
        payload[f"state_{j:04d}"] = arr
    header = {
        "format": FORMAT,
        "version": VERSION,
        "library_version": __version__,
        "step": int(step),
        "meta": meta or {},
        "param_shapes": [list(p.data.shape) for p in params],
        "state": skeleton,
    }
    payload["__header__"] = np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)
    np.savez(path, **payload)
    return str(path)


def load_checkpoint(path, model, optimizer=None, scheduler=None) -> dict:
    """Load a checkpoint into model (and optimizer/scheduler if given).

    Returns the header info dict (step, meta, versions).  Raises
    ``ValueError`` on a foreign file, an unsupported version, or any
    parameter shape/count mismatch — before mutating anything.
    """
    with np.load(path, allow_pickle=False) as z:
        if "__header__" not in z:
            raise ValueError(f"{path}: not a {FORMAT} file (no header)")
        header = json.loads(z["__header__"].tobytes().decode("utf-8"))
        if header.get("format") != FORMAT:
            raise ValueError(f"{path}: format {header.get('format')!r} is not {FORMAT!r}")
        if header.get("version") != VERSION:
            raise ValueError(
                f"{path}: checkpoint version {header.get('version')} is not supported "
                f"by this build (version {VERSION})")
        params = model.parameters()
        shapes = [list(p.data.shape) for p in params]
        if shapes != header["param_shapes"]:
            raise ValueError(
                f"{path}: parameter shapes {header['param_shapes']} do not match "
                f"the model's {shapes}")
        param_arrays = [np.array(z[f"param_{i:04d}"], dtype=np.float64)
                        for i in range(len(params))]
        state_arrays = []
        j = 0
        while f"state_{j:04d}" in z:
            state_arrays.append(z[f"state_{j:04d}"])
            j += 1
    state = _unflatten(header["state"], state_arrays)
    for p, arr in zip(params, param_arrays):
        p.data = arr.copy()
    if optimizer is not None:
        if state["optimizer"] is None:
            raise ValueError(f"{path}: checkpoint holds no optimizer state")
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        if state["scheduler"] is None:
            raise ValueError(f"{path}: checkpoint holds no scheduler state")
        scheduler.load_state_dict(state["scheduler"])
    return {"step": header["step"], "meta": header["meta"],
            "version": header["version"], "library_version": header["library_version"]}
