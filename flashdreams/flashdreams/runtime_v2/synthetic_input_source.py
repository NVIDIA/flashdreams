# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic user input via descriptor file."""

from __future__ import annotations

import json
import math
import pydoc
import time
import types
from base64 import b64decode
from binascii import Error as Base64Error
from collections.abc import Callable
from dataclasses import MISSING, dataclass, fields, replace
from enum import Enum
from pathlib import Path
from typing import Literal, Union, cast, get_args, get_origin, get_type_hints

from numpy import uint64

from flashdreams.api_v2.input_source import InputSource
from flashdreams.api_v2.user_input_event import UserInputEvent
from flashdreams.runtime_v2.selected_file import (
    FileSelectionRequest,
    SelectedFile,
    SelectedFilesStatus,
)
from flashdreams.runtime_v2.user_input_event import SelectedFilesUserInputEvent
from flashdreams.runtime_v2.user_input_events import UserInputEvents


@dataclass(frozen=True, slots=True)
class _DescriptorFieldSchema:
    """Reflection-derived descriptor field contract."""

    name: str
    annotation: object
    required: bool


@dataclass(frozen=True, slots=True)
class _DescriptorEventSchema:
    """Reflection-derived descriptor contract for one event type."""

    event_type: type[UserInputEvent]
    fields: tuple[_DescriptorFieldSchema, ...]


@dataclass(frozen=True, slots=True)
class _ScheduledEvent:
    """One event released at or after a zero-based UI step."""

    step: int
    event: UserInputEvent


@dataclass(frozen=True, slots=True)
class _ClaimedFileSelection:
    """A scripted result claimed by one active file-selector request."""

    selector_id: int
    scheduled: _ScheduledEvent


class SyntheticInputSource(InputSource):
    """Release descriptor events exactly once for their requested UI steps."""

    def __init__(
        self,
        path: str | Path,
        *,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        """Load a version 1 synthetic-input descriptor.

        Args:
            path: JSON descriptor with ``version`` and ``events`` fields.
            clock_ns: Monotonic clock used for emitted event timestamps.

        Raises:
            TypeError: The descriptor has an invalid JSON value type.
            ValueError: The descriptor has an invalid or unsupported value.
        """
        scheduled = _load_descriptor(Path(path))
        self._events = [
            item
            for item in scheduled
            if not isinstance(item.event, SelectedFilesUserInputEvent)
        ]
        self._file_selections = [
            item
            for item in scheduled
            if isinstance(item.event, SelectedFilesUserInputEvent)
        ]
        self._has_file_selections = bool(self._file_selections)
        self._clock_ns = clock_ns
        self._session_started_ns: int | None = None
        self._input_events: list[UserInputEvent] = []
        self._next_event_index = 0
        self._next_file_selection_index = 0
        self._claimed_file_selection: _ClaimedFileSelection | None = None
        self._file_selection_error: RuntimeError | None = None
        self._ui_step = 0

    def start_session(self) -> None:
        """Start a new session-relative clock without resetting replay state."""
        self._session_started_ns = self._clock_ns()
        self._input_events.clear()

    def end_session(self) -> None:
        """Clear the active session clock."""
        self._session_started_ns = None

    def get_user_input_events(self) -> UserInputEvents:
        """Return events due for the next UI step, stamped at emission time."""
        if self._session_started_ns is None:
            raise RuntimeError(
                "SyntheticInputSource.start_session() must run before polling."
            )
        elapsed_us = self._session_timestamp_us()
        released, self._input_events = self._input_events, []
        while (
            self._next_event_index < len(self._events)
            and self._events[self._next_event_index].step <= self._ui_step
        ):
            scheduled = self._events[self._next_event_index]
            released.append(replace(scheduled.event, timestamp=elapsed_us))
            self._next_event_index += 1
        return UserInputEvents(released)

    def put_user_input_event(self, event: UserInputEvent) -> None:
        """Queue an event with the active session's timestamp."""
        self._input_events.append(
            replace(event, timestamp=self._session_timestamp_us())
        )

    def _session_timestamp_us(self) -> uint64:
        """Return microseconds elapsed on the active session clock."""
        started_ns = self._session_started_ns
        elapsed_ns = 0 if started_ns is None else max(0, self._clock_ns() - started_ns)
        return uint64(elapsed_ns // 1_000)

    def claim_file_selector(
        self, selector_id: int, request: FileSelectionRequest
    ) -> bool:
        """Claim ``request`` when this descriptor scripts file selections.

        Mismatches are recorded for the next input poll because
        ``IClientWindow.request_file_selector`` intentionally converts backend
        exceptions into an ``UNAVAILABLE`` result.
        """
        if not self._has_file_selections:
            return False
        if self._claimed_file_selection is not None:
            self._file_selection_error = RuntimeError(
                "Synthetic file selector already has a claimed request."
            )
            return True
        if self._next_file_selection_index >= len(self._file_selections):
            self._file_selection_error = RuntimeError(
                "No scripted selected_files response remains for active request "
                f"{request.request_id!r}."
            )
            return True
        scheduled = self._file_selections[self._next_file_selection_index]
        event = cast(SelectedFilesUserInputEvent, scheduled.event)
        if event.request_id != request.request_id:
            self._file_selection_error = RuntimeError(
                "Scripted selected_files response expects request_id="
                f"{event.request_id!r}, but the active request_id is "
                f"{request.request_id!r}."
            )
            return True
        self._next_file_selection_index += 1
        self._claimed_file_selection = _ClaimedFileSelection(
            selector_id=selector_id, scheduled=scheduled
        )
        return True

    def take_due_file_selection(
        self,
    ) -> tuple[int, SelectedFilesUserInputEvent] | None:
        """Return the claimed result due now, or fail on replay divergence."""
        if self._file_selection_error is not None:
            raise self._file_selection_error
        claimed = self._claimed_file_selection
        if claimed is not None and claimed.scheduled.step <= self._ui_step:
            self._claimed_file_selection = None
            return claimed.selector_id, replace(
                cast(SelectedFilesUserInputEvent, claimed.scheduled.event),
                timestamp=self._session_timestamp_us(),
            )
        if claimed is None and self._next_file_selection_index < len(
            self._file_selections
        ):
            scheduled = self._file_selections[self._next_file_selection_index]
            if scheduled.step <= self._ui_step:
                event = cast(SelectedFilesUserInputEvent, scheduled.event)
                raise RuntimeError(
                    f"Scripted selected_files response for request_id="
                    f"{event.request_id!r} is due at UI step {scheduled.step}, "
                    "but no matching file-selector request is active."
                )
        return None

    def cancel_claimed_file_selector(self) -> bool:
        """Discard a scripted result claimed by a session that is ending."""
        claimed = self._claimed_file_selection is not None
        error = self._file_selection_error
        self._claimed_file_selection = None
        self._file_selection_error = None
        if error is not None:
            raise error
        return claimed

    def ui_step_completed(self) -> None:
        """Advance the replay schedule after one UI-loop step completes."""
        self._ui_step += 1


def _load_descriptor(path: Path) -> list[_ScheduledEvent]:
    """Read and strictly decode a version 1 descriptor."""
    try:
        contents = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Unable to read synthetic input descriptor {path}: {error}"
        ) from error
    if not isinstance(contents, dict) or set(contents) != {"version", "events"}:
        raise ValueError("Descriptor must contain exactly 'version' and 'events'.")
    if (
        isinstance(contents["version"], bool)
        or not isinstance(contents["version"], int)
        or contents["version"] != 1
    ):
        raise ValueError("Descriptor version must be the integer 1.")
    raw_events = contents["events"]
    if not isinstance(raw_events, list):
        raise TypeError("Descriptor events must be a JSON array.")
    events = [_decode_scheduled_event(raw_event) for raw_event in raw_events]
    return sorted(events, key=lambda scheduled: scheduled.step)


def _decode_scheduled_event(raw_event: object) -> _ScheduledEvent:
    """Decode one flat schedule record."""
    if not isinstance(raw_event, dict) or set(raw_event) != {"on", "at", "event"}:
        raise ValueError(
            "Each descriptor event must contain exactly 'on', 'at', and 'event'."
        )
    raw_event = cast(dict[str, object], raw_event)
    if raw_event["on"] != "ui_loop":
        raise ValueError("Descriptor event 'on' must be 'ui_loop'.")
    step = raw_event["at"]
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("Descriptor event 'at' must be a non-negative integer.")
    return _ScheduledEvent(step=step, event=_decode_event(raw_event["event"]))


def _decode_event(raw_event: object) -> UserInputEvent:
    """Decode an event using its concrete ``UserInputEvent`` field names."""
    if not isinstance(raw_event, dict):
        raise TypeError("Descriptor event payload must be a JSON object.")
    raw_event = cast(dict[str, object], raw_event)
    event_type_name = raw_event.get("type")
    if not isinstance(event_type_name, str):
        raise TypeError("Descriptor event type must be a string.")
    schema = _descriptor_event_schema(event_type_name)
    allowed_fields = {field.name for field in schema.fields}
    if set(raw_event) - {"type"} - allowed_fields:
        raise ValueError(f"Unexpected fields for {event_type_name!r} event.")
    values: dict[str, object] = {"timestamp": uint64(0)}
    for field in schema.fields:
        if field.name not in raw_event:
            if field.required:
                raise ValueError(f"{event_type_name!r} event requires {field.name!r}.")
            continue
        values[field.name] = _decode_value(
            raw_event[field.name], field.annotation, label=field.name
        )
    event = schema.event_type(**values)
    if (
        isinstance(event, SelectedFilesUserInputEvent)
        and event.status is SelectedFilesStatus.BUSY
    ):
        raise ValueError(
            "Synthetic selected_files responses cannot script the derived "
            "'busy' status."
        )
    return event


def _descriptor_event_schema(event_type_name: str) -> _DescriptorEventSchema:
    """Derive one event's descriptor schema from its registered dataclass."""
    owner = UserInputEvent._type_name_owners.get(event_type_name)
    event_type = None if owner is None else pydoc.locate(owner)
    if not isinstance(event_type, type) or not issubclass(event_type, UserInputEvent):
        raise ValueError(
            f"Unsupported synthetic input event type: {event_type_name!r}."
        )
    hints = get_type_hints(event_type)
    descriptor_fields: list[_DescriptorFieldSchema] = []
    for field in fields(event_type):
        if field.name == "timestamp":
            continue
        required = field.default is MISSING and field.default_factory is MISSING
        descriptor_fields.append(
            _DescriptorFieldSchema(
                name=field.name,
                annotation=hints[field.name],
                required=required,
            )
        )
    return _DescriptorEventSchema(
        event_type=event_type,
        fields=tuple(descriptor_fields),
    )


def _decode_value(value: object, annotation: object, *, label: str) -> object:
    """Validate a JSON value against the concrete event field annotation."""
    if annotation is SelectedFile:
        return _decode_selected_file(value, label=label)
    origin = get_origin(annotation)
    if origin is Literal:
        if value not in get_args(annotation):
            raise ValueError(f"{label} has an unsupported value.")
        return value
    if origin is tuple:
        if not isinstance(value, list):
            raise ValueError(f"{label} must be a JSON array.")
        item_types = get_args(annotation)
        if len(item_types) == 2 and item_types[1] is Ellipsis:
            return tuple(
                _decode_value(item, item_types[0], label=label) for item in value
            )
        if len(value) != len(item_types):
            raise ValueError(f"{label} must contain {len(item_types)} values.")
        return tuple(
            _decode_value(item, item_type, label=label)
            for item, item_type in zip(value, item_types, strict=True)
        )
    if origin in {Union, types.UnionType}:
        for option in get_args(annotation):
            if option is type(None) and value is None:
                return None
            try:
                return _decode_value(value, option, label=label)
            except ValueError:
                pass
        raise ValueError(f"{label} has an invalid value.")
    if annotation is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{label} must be a boolean.")
        return value
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{label} must be an integer.")
        return value
    if annotation is float:
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{label} must be a number.")
        return float(value)
    if annotation is str:
        if not isinstance(value, str):
            raise ValueError(f"{label} must be a string.")
        return value
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        try:
            return annotation(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} has an unsupported value.") from error
    raise TypeError(f"Unsupported descriptor field type for {label}: {annotation!r}.")


def _decode_selected_file(value: object, *, label: str) -> SelectedFile:
    """Decode one self-contained base64 file fixture."""
    if not isinstance(value, dict) or set(value) != {"name", "data_base64"}:
        raise ValueError(
            f"{label} entries must contain exactly 'name' and 'data_base64'."
        )
    name = value["name"]
    data_base64 = value["data_base64"]
    if not isinstance(name, str) or not name:
        raise ValueError(f"{label} file names must be non-empty strings.")
    if not isinstance(data_base64, str):
        raise TypeError(f"{label} data_base64 values must be strings.")
    try:
        data = b64decode(data_base64, validate=True)
    except (Base64Error, ValueError) as error:
        raise ValueError(f"{label} data_base64 is not valid base64.") from error
    return SelectedFile(name=name, data=data)


__all__ = ["SyntheticInputSource"]
