"""Insert the intervention message into the observation prompt, and read it back.

The message lines are placed in a "# Frame events" block after the frame and before
the "# TURN:" section of the same user message.
"""
from __future__ import annotations

import re


class FrameEventsError(ValueError):
    pass


FRAME_EVENTS_OPEN = "# Frame events:\n<frame_events>\n"


FRAME_EVENTS_CLOSE = "</frame_events>\n"


def inject_frame_events(base_prompt: str, text: str) -> str:
    """Insert the message lines after Frame and before TURN in the same message."""
    if not isinstance(base_prompt, str) or not isinstance(text, str) or not text.strip():
        raise FrameEventsError("frame-event insertion requires non-empty strings")
    marker = "\n# TURN:\n"
    if base_prompt.count(marker) != 1:
        raise FrameEventsError("the observation prompt must contain exactly one # TURN marker")
    lines = text.splitlines()
    if any(not line.strip() or "\n" in line for line in lines):
        raise FrameEventsError("frame-event descriptions must be complete non-empty lines")
    block = FRAME_EVENTS_OPEN + "".join(f"- {line}\n" for line in lines) + FRAME_EVENTS_CLOSE + "\n"
    return base_prompt.replace(marker, "\n" + block + marker, 1)


def extract_frame_events(prompt: str) -> tuple[str, ...]:
    found = re.search(r"# Frame events:\n<frame_events>\n((?:- .*\n)+)</frame_events>\n", prompt)
    if found is None:
        return ()
    return tuple(line[2:] for line in found.group(1).splitlines())
