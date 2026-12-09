# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for composing a primary window with auxiliary input."""

import json
from base64 import b64encode
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from numpy import uint64

from flashdreams.api_v2.client_window import ClientWindowLink, IClientWindow
from flashdreams.api_v2.input_source import InputSource
from flashdreams.api_v2.user_input_event import UserInputEvent
from flashdreams.runtime_v2.composite_client_window import (
    CompositeClientWindow,
    CompositeClientWindowError,
)
from flashdreams.runtime_v2.mp4_client_window import Mp4ClientWindow
from flashdreams.runtime_v2.null_client_window import NullClientWindow
from flashdreams.runtime_v2.selected_file import (
    FileSelectionRequest,
    SelectedFilesStatus,
)
from flashdreams.runtime_v2.session_desc import SessionDesc
from flashdreams.runtime_v2.step_result import StepResult
from flashdreams.runtime_v2.synthetic_input_source import SyntheticInputSource
from flashdreams.runtime_v2.user_input_event import (
    CloseUserInputEvent,
    FocusUserInputEvent,
    ResetUserInputEvent,
    SelectedFilesUserInputEvent,
)
from flashdreams.runtime_v2.user_input_events import UserInputEvents
from flashdreams.runtime_v2.webm_client_window import WebmClientWindow

pytestmark = pytest.mark.ci_cpu


class _Window(IClientWindow):
    def __init__(
        self,
        calls: list[object] | None = None,
        *,
        open_error: BaseException | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self.calls = [] if calls is None else calls
        self._open_error = open_error
        self._close_error = close_error

    def get_user_input_events(self) -> UserInputEvents:
        return UserInputEvents([FocusUserInputEvent(timestamp=uint64(0))])

    def put_user_input_event(self, event: UserInputEvent) -> None:
        self.calls.append(("put", event))

    def _request_file_selector(
        self, selector_id: int, request: FileSelectionRequest
    ) -> None:
        self.calls.append(("selector", selector_id, request))

    def _cancel_active_file_selectors(self) -> None:
        self.calls.append(("selector", "cancel"))

    def open(self, session_desc: SessionDesc) -> None:
        self.calls.append(("primary", "open", session_desc))
        if self._open_error is not None:
            raise self._open_error

    def write(self, result: StepResult) -> None:
        self.calls.append(("primary", "write", result))

    def request_links(self, links: tuple[ClientWindowLink, ...]) -> None:
        self.calls.append(("links", links))

    def request_new_window_size(self, new_window_size: tuple[int, int]) -> None:
        self.calls.append(new_window_size)

    def request_hide_cursor(self, hide_cursor: bool) -> None:
        self.calls.append(("hide", hide_cursor))

    def request_lock_cursor_to_window(self, lock_cursor_to_window: bool) -> None:
        self.calls.append(("lock", lock_cursor_to_window))

    def close(self) -> None:
        self.calls.append(("primary", "close"))
        if self._close_error is not None:
            raise self._close_error


class _InputSource(InputSource):
    def __init__(self, event: ResetUserInputEvent | CloseUserInputEvent) -> None:
        self._event = event

    def get_user_input_events(self) -> UserInputEvents:
        return UserInputEvents([self._event])

    def put_user_input_event(self, event: UserInputEvent) -> None:
        self._event = cast(ResetUserInputEvent | CloseUserInputEvent, event)


def _synthetic_file_source(
    tmp_path: Path,
    events: list[dict[str, object]],
    *,
    clock_ns: Callable[[], int] | None = None,
) -> SyntheticInputSource:
    descriptor = tmp_path / "input.json"
    descriptor.write_text(
        json.dumps({"version": 1, "events": events}), encoding="utf-8"
    )
    if clock_ns is None:
        return SyntheticInputSource(descriptor)
    return SyntheticInputSource(descriptor, clock_ns=clock_ns)


def _composite_with_synthetic_files(
    source: SyntheticInputSource,
) -> CompositeClientWindow:
    return CompositeClientWindow(
        NullClientWindow(),
        secondary_input_sources=(source,),
        on_open=source.start_session,
        on_close=source.end_session,
        on_ui_step_completed=source.ui_step_completed,
        file_selector_source=source,
    )


def test_the_composite_preserves_primary_and_secondary_input_order() -> None:
    reset = ResetUserInputEvent(timestamp=uint64(0))
    close = CloseUserInputEvent(timestamp=uint64(0))
    sources = [_InputSource(reset), _InputSource(close)]
    window = CompositeClientWindow(
        cast(IClientWindow, _Window()), secondary_input_sources=sources
    )
    sources.clear()

    events = window.get_user_input_events().get_events()

    assert [type(event) for event in events] == [
        FocusUserInputEvent,
        ResetUserInputEvent,
        CloseUserInputEvent,
    ]
    assert len(window.secondary_input_sources) == 2


def test_requests_route_only_to_the_primary_window() -> None:
    primary = _Window()
    window = CompositeClientWindow(cast(IClientWindow, primary))
    links = (ClientWindowLink("Docs", "https://example.test", (0, 0, 1, 1)),)

    window.request_links(links)
    window.request_hide_cursor(True)
    window.request_lock_cursor_to_window(True)
    window.request_new_window_size((320, 180))

    assert primary.calls == [
        ("links", links),
        ("hide", True),
        ("lock", True),
        (320, 180),
    ]


def test_injected_events_and_file_selectors_route_to_the_primary_window() -> None:
    primary = _Window()
    window = CompositeClientWindow(cast(IClientWindow, primary))
    event = ResetUserInputEvent(timestamp=uint64(0))
    request = FileSelectionRequest(request_id="open", initial_path="")

    window.put_user_input_event(event)
    window.request_file_selector(request)
    primary._complete_file_selector(1, SelectedFilesStatus.CANCELLED)
    window.request_file_selector(request)
    window.flush_file_selectors()

    assert primary.calls[0:2] == [("put", event), ("selector", 1, request)]
    completion = primary.calls[2]
    assert isinstance(completion, tuple)
    assert completion[0] == "put"
    assert isinstance(completion[1], SelectedFilesUserInputEvent)
    assert completion[1].status is SelectedFilesStatus.CANCELLED
    assert primary.calls[3:] == [
        ("selector", 2, request),
        ("selector", "cancel"),
    ]


def test_synthetic_file_selector_replays_cancellation_and_sequential_pick(
    tmp_path: Path,
) -> None:
    data = b"second"
    source = _synthetic_file_source(
        tmp_path,
        [
            {
                "on": "ui_loop",
                "at": 1,
                "event": {
                    "type": "selected_files",
                    "request_id": "first",
                    "status": "cancelled",
                },
            },
            {
                "on": "ui_loop",
                "at": 2,
                "event": {
                    "type": "selected_files",
                    "request_id": "second",
                    "status": "ok",
                    "files": [
                        {
                            "name": "second.bin",
                            "data_base64": b64encode(data).decode("ascii"),
                        }
                    ],
                },
            },
        ],
    )
    window = _composite_with_synthetic_files(source)
    window.open(SessionDesc())
    assert window.get_user_input_events().get_events() == []

    window.ui_step_completed()
    window.request_file_selector(FileSelectionRequest("first", "/tmp"))
    first = window.get_user_input_events().get_events()
    window.ui_step_completed()
    window.request_file_selector(
        FileSelectionRequest("second", "/tmp", accept=(".bin",))
    )
    second = window.get_user_input_events().get_events()

    assert len(first) == 1
    assert isinstance(first[0], SelectedFilesUserInputEvent)
    assert (first[0].request_id, first[0].status, first[0].files) == (
        "first",
        SelectedFilesStatus.CANCELLED,
        (),
    )
    assert len(second) == 1
    assert isinstance(second[0], SelectedFilesUserInputEvent)
    assert second[0].status is SelectedFilesStatus.OK
    assert [(file.name, file.data) for file in second[0].files] == [
        ("second.bin", data)
    ]


def test_synthetic_file_selector_uses_existing_request_policy(tmp_path: Path) -> None:
    now_ns = 1_000_000
    source = _synthetic_file_source(
        tmp_path,
        [
            {
                "on": "ui_loop",
                "at": 1,
                "event": {
                    "type": "selected_files",
                    "request_id": "open",
                    "status": "ok",
                    "files": [
                        {
                            "name": "too-large.bin",
                            "data_base64": b64encode(b"12").decode("ascii"),
                        }
                    ],
                },
            }
        ],
        clock_ns=lambda: now_ns,
    )
    window = _composite_with_synthetic_files(source)
    window.open(SessionDesc())
    window.get_user_input_events()
    window.ui_step_completed()
    window.request_file_selector(FileSelectionRequest("open", "/tmp", max_file_bytes=1))
    now_ns = 1_009_000

    [event] = window.get_user_input_events().get_events()

    assert isinstance(event, SelectedFilesUserInputEvent)
    assert event.get_timestamp() == 9
    assert event.status is SelectedFilesStatus.TOO_LARGE
    assert event.files == ()


def test_flush_discards_a_claimed_synthetic_file_result(tmp_path: Path) -> None:
    source = _synthetic_file_source(
        tmp_path,
        [
            {
                "on": "ui_loop",
                "at": 2,
                "event": {
                    "type": "selected_files",
                    "request_id": "old",
                    "status": "cancelled",
                },
            }
        ],
    )
    window = _composite_with_synthetic_files(source)
    window.open(SessionDesc())
    window.get_user_input_events()
    window.request_file_selector(FileSelectionRequest("old", "/tmp"))

    window.flush_file_selectors()
    window.ui_step_completed()
    window.ui_step_completed()
    window.open(SessionDesc())

    assert window.get_user_input_events().get_events() == []


def test_flush_surfaces_a_recorded_file_selection_mismatch(tmp_path: Path) -> None:
    source = _synthetic_file_source(
        tmp_path,
        [
            {
                "on": "ui_loop",
                "at": 1,
                "event": {
                    "type": "selected_files",
                    "request_id": "expected",
                    "status": "cancelled",
                },
            }
        ],
    )
    window = _composite_with_synthetic_files(source)
    window.open(SessionDesc())
    window.request_file_selector(FileSelectionRequest("actual", "/tmp"))

    with pytest.raises(RuntimeError, match="expects request_id='expected'"):
        window.flush_file_selectors()


@pytest.mark.parametrize("kind", ["null", "mp4", "webm"])
def test_recording_windows_preserve_synthetic_file_timestamps(
    tmp_path: Path, kind: str
) -> None:
    now_ns = 1_000_000
    source = _synthetic_file_source(
        tmp_path,
        [
            {
                "on": "ui_loop",
                "at": 1,
                "event": {
                    "type": "selected_files",
                    "request_id": "open",
                    "status": "cancelled",
                },
            }
        ],
        clock_ns=lambda: now_ns,
    )
    if kind == "null":
        primary: IClientWindow = NullClientWindow()
    elif kind == "mp4":
        primary = Mp4ClientWindow(tmp_path / "unused.mp4")
    else:
        webm = WebmClientWindow.__new__(WebmClientWindow)
        webm._input_events = []
        primary = webm
    window = CompositeClientWindow(
        primary,
        secondary_input_sources=(source,),
        on_ui_step_completed=source.ui_step_completed,
        file_selector_source=source,
    )
    source.start_session()
    primary.put_user_input_event(ResetUserInputEvent(timestamp=uint64(5)))
    window.ui_step_completed()
    window.request_file_selector(FileSelectionRequest("open", "/tmp"))
    now_ns = 1_007_000

    events = window.get_user_input_events().get_events()

    assert [type(event) for event in events] == [
        ResetUserInputEvent,
        SelectedFilesUserInputEvent,
    ]
    assert [event.get_timestamp() for event in events] == [5, 7]


def test_lifecycle_and_results_reach_the_primary_window() -> None:
    calls: list[object] = []
    primary = _Window(calls)
    window = CompositeClientWindow(
        cast(IClientWindow, primary),
        on_open=lambda: calls.append(("inputs", "open")),
        on_close=lambda: calls.append(("inputs", "close")),
        on_ui_step_completed=lambda: calls.append(("inputs", "ui_step")),
    )
    session_desc = cast(SessionDesc, object())
    result = cast(StepResult, object())

    window.open(session_desc)
    window.write(result)
    window.ui_step_completed()
    window.close()

    assert window.primary_window is primary
    assert calls == [
        ("primary", "open", session_desc),
        ("inputs", "open"),
        ("primary", "write", result),
        ("inputs", "ui_step"),
        ("inputs", "close"),
        ("primary", "close"),
    ]


def test_input_open_failure_rolls_back_the_primary_window() -> None:
    calls: list[object] = []
    failure = RuntimeError("open failed")
    window = CompositeClientWindow(
        cast(IClientWindow, _Window(calls)),
        on_open=lambda: (_ for _ in ()).throw(failure),
        on_close=lambda: calls.append(("inputs", "close")),
    )
    session_desc = cast(SessionDesc, object())

    with pytest.raises(RuntimeError, match="open failed") as raised:
        window.open(session_desc)

    assert raised.value is failure
    assert calls == [
        ("primary", "open", session_desc),
        ("inputs", "close"),
        ("primary", "close"),
    ]


def test_primary_open_failure_does_not_close_an_unopened_window() -> None:
    calls: list[object] = []
    failure = RuntimeError("primary open failed")
    window = CompositeClientWindow(
        cast(IClientWindow, _Window(calls, open_error=failure))
    )

    with pytest.raises(RuntimeError, match="primary open failed") as raised:
        window.open(cast(SessionDesc, object()))

    assert raised.value is failure
    assert len(calls) == 1
    call = calls[0]
    assert isinstance(call, tuple)
    assert call[0:2] == ("primary", "open")


def test_replacement_session_reopens_the_primary_and_input_lifecycle() -> None:
    calls: list[object] = []
    primary = _Window(calls)
    window = CompositeClientWindow(
        cast(IClientWindow, primary),
        on_open=lambda: calls.append(("inputs", "open")),
    )
    first = cast(SessionDesc, object())
    second = cast(SessionDesc, object())

    window.open(first)
    window.open(second)

    assert calls == [
        ("primary", "open", first),
        ("inputs", "open"),
        ("primary", "open", second),
        ("inputs", "open"),
    ]


def test_close_reports_input_and_primary_failures() -> None:
    calls: list[object] = []
    input_error = RuntimeError("input close failed")
    primary_error = RuntimeError("primary close failed")
    window = CompositeClientWindow(
        cast(IClientWindow, _Window(calls, close_error=primary_error)),
        on_close=lambda: (_ for _ in ()).throw(input_error),
    )

    with pytest.raises(CompositeClientWindowError) as raised:
        window.close()

    assert raised.value.errors == (input_error, primary_error)
    assert calls == [("primary", "close")]
