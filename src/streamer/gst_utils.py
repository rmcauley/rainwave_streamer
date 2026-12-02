from typing import Any, Callable

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst

# How many buffers pass between checks of a pipeline's bus for errors.
message_poll_interval_buffers = 16


def disable_tag_metadata(element: Any) -> None:
    """Stop an element from forwarding upstream tag metadata.

    Elements are checked for the TagSetter methods instead of using
    isinstance(), because Gst.TagSetter is a Protocol in the PyGObject stubs
    and can't be used in runtime checks.
    """
    if not (hasattr(element, "reset_tags") and hasattr(element, "set_tag_merge_mode")):
        return
    # Keep only local (empty) tags so upstream metadata is never forwarded.
    element.reset_tags()
    element.set_tag_merge_mode(Gst.TagMergeMode.KEEP_ALL)


def drain_bus_messages(
    bus: Any,
    on_error: Callable[[str], None],
    on_eos: Callable[[], None],
) -> None:
    """Pop every pending ERROR/EOS message from `bus` without blocking.

    `on_error` receives a formatted description and is expected to raise.
    """
    message_types = Gst.MessageType.ERROR | Gst.MessageType.EOS
    while True:
        msg = bus.timed_pop_filtered(0, message_types)
        if msg is None:
            return
        if msg.type == Gst.MessageType.ERROR:
            err, debug = msg.parse_error()
            on_error(f"{err} (debug: {debug})")
        elif msg.type == Gst.MessageType.EOS:
            on_eos()
