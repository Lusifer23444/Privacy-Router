"""Turning an OpenAI-style request into scannable segments.

All conversation content is scanned together: system prompts, every turn of
history (not only the last message), tool results, attachments and retrieved
context. Anything the scanner cannot read as text (images, audio, unknown
structures) becomes an *uninspectable* segment, which the router treats as
sensitive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from .errors import InvalidRequestError
from .types import Segment, SegmentKind

VALID_ROLES = frozenset({"system", "developer", "user", "assistant", "tool", "function"})
_TEXT_PART_TYPES = frozenset({"text", "input_text"})
_KNOWN_MESSAGE_KEYS = frozenset(
    {"role", "content", "name", "tool_calls", "tool_call_id", "function_call"}
)


@dataclass(frozen=True)
class Attachment:
    """Text extracted from a file the user attached."""

    text: str
    name: Optional[str] = None

    def __repr__(self) -> str:  # never print content
        return "Attachment(<redacted>)"


AttachmentLike = Union[str, Attachment]


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token). Used only when a backend does
    not report usage and for the complexity length signal."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _validate_messages(messages: Any) -> List[Mapping[str, Any]]:
    if not isinstance(messages, (list, tuple)) or not messages:
        raise InvalidRequestError("messages must be a non-empty list")
    out: List[Mapping[str, Any]] = []
    for m in messages:
        if not isinstance(m, Mapping):
            raise InvalidRequestError("each message must be an object")
        role = m.get("role")
        if role not in VALID_ROLES:
            raise InvalidRequestError("message has an invalid role")
        out.append(m)
    return out


def _content_segments(kind: SegmentKind, content: Any) -> List[Segment]:
    if content is None:
        return []
    if isinstance(content, str):
        return [Segment(kind, content)]
    if isinstance(content, (list, tuple)):
        segs: List[Segment] = []
        for part in content:
            if isinstance(part, str):
                segs.append(Segment(kind, part))
            elif (
                isinstance(part, Mapping)
                and part.get("type") in _TEXT_PART_TYPES
                and isinstance(part.get("text"), str)
            ):
                segs.append(Segment(kind, part["text"]))
            else:
                # image_url, input_audio, file, unknown: cannot be inspected.
                segs.append(Segment(kind, "", inspectable=False))
        return segs
    return [Segment(kind, "", inspectable=False)]


def _message_segments(message: Mapping[str, Any]) -> List[Segment]:
    kind = SegmentKind.SYSTEM if message.get("role") in ("system", "developer") else SegmentKind.MESSAGE
    segs = _content_segments(kind, message.get("content"))

    name = message.get("name")
    if isinstance(name, str):
        segs.append(Segment(kind, name))

    calls: List[Any] = list(message.get("tool_calls") or [])
    if message.get("function_call"):
        calls.append({"function": message["function_call"]})
    for call in calls:
        fn = call.get("function") if isinstance(call, Mapping) else None
        if isinstance(fn, Mapping):
            for key in ("name", "arguments"):
                value = fn.get(key)
                if isinstance(value, str):
                    segs.append(Segment(kind, value))
                elif value is not None:
                    segs.append(Segment(kind, "", inspectable=False))
        else:
            segs.append(Segment(kind, "", inspectable=False))

    # Unknown keys might carry data (audio, images, metadata). Read strings,
    # fail closed on everything else.
    for key, value in message.items():
        if key in _KNOWN_MESSAGE_KEYS or value is None:
            continue
        if isinstance(value, str):
            segs.append(Segment(kind, value))
        else:
            segs.append(Segment(kind, "", inspectable=False))
    return segs


def _coerce_attachment(item: AttachmentLike) -> Attachment:
    if isinstance(item, Attachment):
        return item
    if isinstance(item, str):
        return Attachment(item)
    raise InvalidRequestError("attachments must be strings or Attachment objects")


def build_segments(
    messages: Sequence[Mapping[str, Any]],
    attachments: Iterable[AttachmentLike] = (),
    context: Iterable[str] = (),
) -> List[Segment]:
    """Flatten messages + attachments + retrieved context into segments."""
    segments: List[Segment] = []
    for message in _validate_messages(messages):
        segments.extend(_message_segments(message))
    for item in attachments:
        att = _coerce_attachment(item)
        if att.name:
            segments.append(Segment(SegmentKind.ATTACHMENT, att.name))
        segments.append(Segment(SegmentKind.ATTACHMENT, att.text))
    for doc in context:
        if not isinstance(doc, str):
            raise InvalidRequestError("context documents must be strings")
        segments.append(Segment(SegmentKind.RETRIEVED, doc))
    return segments


def build_outgoing(
    messages: Sequence[Mapping[str, Any]],
    attachments: Iterable[AttachmentLike] = (),
    context: Iterable[str] = (),
) -> List[Dict[str, Any]]:
    """Messages as they will be sent to the chosen backend.

    Attachments and retrieved context are rendered into one extra system
    message placed after any leading system messages. ``developer`` is mapped
    to ``system`` so every backend understands it.
    """
    validated = _validate_messages(messages)
    outgoing: List[Dict[str, Any]] = []
    for m in validated:
        copy = dict(m)
        if copy.get("role") == "developer":
            copy["role"] = "system"
        outgoing.append(copy)

    blocks: List[str] = []
    docs = [d for d in context]
    atts = [_coerce_attachment(a) for a in attachments]
    if docs:
        blocks.append("Retrieved context:")
        blocks.extend(f"[{i}] {d}" for i, d in enumerate(docs, start=1))
    if atts:
        blocks.append("Attachments:")
        for i, a in enumerate(atts, start=1):
            title = a.name or f"attachment {i}"
            blocks.append(f"--- {title} ---\n{a.text}")
    if blocks:
        extra = {"role": "system", "content": "\n".join(blocks)}
        idx = 0
        while idx < len(outgoing) and outgoing[idx].get("role") == "system":
            idx += 1
        outgoing.insert(idx, extra)
    return outgoing


def message_text(message: Mapping[str, Any]) -> str:
    """Best-effort plain text of one message (text parts only)."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping) and part.get("type") in _TEXT_PART_TYPES:
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def total_text_chars(segments: Iterable[Segment]) -> int:
    return sum(len(s.text) for s in segments)
