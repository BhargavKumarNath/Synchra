"""Hash Until Heard: a language model recovers an exact text from a sender that has no model.

    from huh import SafeListener, SafeSpeaker, mind

    speaker = SafeSpeaker(" The meeting is on Tuesday at noon.")
    listener = SafeListener(mind("smol"), "The meeting is on Tuesday.\\n\\nSummary:")
    listener.hear(speaker)["text"]

`huh.protocol` needs only NumPy. The names below load PyTorch when they are first used, so a
speaker never does.
"""

import importlib

from huh.protocol import SafeSpeaker, Speaker

LATER = {
    "Mind": "huh.model",
    "mind": "huh.model",
    "Listener": "huh.listener",
    "Manner": "huh.listener",
    "Care": "huh.safe",
    "SafeListener": "huh.safe",
}
__all__ = [
    "Care",
    "Listener",
    "Manner",
    "Mind",
    "SafeListener",
    "SafeSpeaker",
    "Speaker",
    "mind",
]


def __getattr__(name: str):
    if name in LATER:
        return getattr(importlib.import_module(LATER[name]), name)
    raise AttributeError(f"module 'huh' has no attribute {name!r}")
