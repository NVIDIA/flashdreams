# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for descriptor-backed synthetic input."""

import json
from base64 import b64encode
from pathlib import Path

import pytest
from numpy import uint64

from flashdreams.runtime_v2.selected_file import (
    FileSelectionRequest,
    SelectedFilesStatus,
)
from flashdreams.runtime_v2.synthetic_input_source import SyntheticInputSource
from flashdreams.runtime_v2.user_input_event import (
    CloseUserInputEvent,
    KeyboardInputState,
    KeyboardUserInputEvent,
    ResetUserInputEvent,
    SelectedFilesUserInputEvent,
)

pytestmark = pytest.mark.ci_cpu


class _Clock:
    def __init__(self, now_ns: int) -> None:
        self.now_ns = now_ns

    def __call__(self) -> int:
        return self.now_ns


def _write_descriptor(tmp_path: Path, contents: object) -> Path:
    path = tmp_path / "input.json"
    path.write_text(json.dumps(contents), encoding="utf-8")
    return path


def _descriptor(events: list[object]) -> dict[str, object]:
    return {"version": 1, "events": events}


def test_events_release_on_their_ui_step_once_with_emission_timestamps(
    tmp_path: Path,
) -> None:
    path = _write_descriptor(
        tmp_path,
        _descriptor(
            [
                {
                    "on": "ui_loop",
                    "at": 0,
                    "event": {"type": "keyboard", "key": "w", "state": "Pressed"},
                },
                {"on": "ui_loop", "at": 2, "event": {"type": "reset"}},
                {
                    "on": "ui_loop",
                    "at": 2,
                    "event": {"type": "keyboard", "key": "s", "state": "Released"},
                },
            ]
        ),
    )
    clock = _Clock(1_000_000)
    source = SyntheticInputSource(path, clock_ns=clock)

    source.start_session()
    clock.now_ns = 1_007_000
    first = source.get_user_input_events().get_events()
    clock.now_ns = 1_011_000
    second = source.get_user_input_events().get_events()
    assert source.get_user_input_events().get_events() == []
    source.ui_step_completed()
    assert source.get_user_input_events().get_events() == []
    source.ui_step_completed()
    clock.now_ns = 1_019_000
    third = source.get_user_input_events().get_events()
    fourth = source.get_user_input_events().get_events()

    assert len(first) == 1
    assert isinstance(first[0], KeyboardUserInputEvent)
    assert first[0].get_timestamp() == 7
    assert first[0].key == "w"
    assert first[0].state is KeyboardInputState.PRESSED
    assert second == []
    assert len(third) == 2
    assert isinstance(third[0], ResetUserInputEvent)
    assert third[0].get_timestamp() == 19
    assert isinstance(third[1], KeyboardUserInputEvent)
    assert third[1].get_timestamp() == 19
    assert third[1].key == "s"
    assert third[1].state is KeyboardInputState.RELEASED
    assert fourth == []


def test_replacement_session_rebases_timestamps_without_replaying_events(
    tmp_path: Path,
) -> None:
    clock = _Clock(1_000_000)
    source = SyntheticInputSource(
        _write_descriptor(
            tmp_path,
            _descriptor(
                [
                    {"on": "ui_loop", "at": 0, "event": {"type": "reset"}},
                    {"on": "ui_loop", "at": 1, "event": {"type": "close"}},
                ]
            ),
        ),
        clock_ns=clock,
    )

    source.start_session()
    clock.now_ns = 1_007_000
    first = source.get_user_input_events().get_events()
    source.ui_step_completed()
    source.end_session()
    clock.now_ns = 2_000_000
    source.start_session()
    clock.now_ns = 2_011_000
    second = source.get_user_input_events().get_events()

    assert len(first) == 1
    assert first[0].get_timestamp() == 7
    assert len(second) == 1
    assert isinstance(second[0], CloseUserInputEvent)
    assert second[0].get_timestamp() == 11


def test_queued_events_use_the_session_clock_and_are_returned_once(
    tmp_path: Path,
) -> None:
    clock = _Clock(1_000_000)
    source = SyntheticInputSource(
        _write_descriptor(tmp_path, _descriptor([])), clock_ns=clock
    )
    source.start_session()
    clock.now_ns = 1_009_000

    source.put_user_input_event(ResetUserInputEvent(timestamp=uint64(0)))

    events = source.get_user_input_events().get_events()
    assert len(events) == 1
    assert events[0].get_timestamp() == 9
    assert source.get_user_input_events().get_events() == []


@pytest.mark.parametrize(
    "contents",
    [
        [],
        {"version": 2, "events": []},
        {"version": 1.0, "events": []},
        {"version": 1, "events": [], "extra": True},
        _descriptor(
            [
                {
                    "on": "time",
                    "at": 0,
                    "event": {"type": "reset"},
                }
            ]
        ),
        _descriptor(
            [
                {
                    "on": "ui_loop",
                    "at": 0,
                    "event": {"type": "reset", "timestamp": 0},
                }
            ]
        ),
        _descriptor(
            [
                {
                    "on": "ui_loop",
                    "at": -1,
                    "event": {"type": "reset"},
                }
            ]
        ),
    ],
)
def test_the_parser_rejects_unsupported_v1_forms(
    tmp_path: Path, contents: object
) -> None:
    with pytest.raises((ValueError, TypeError)):
        SyntheticInputSource(_write_descriptor(tmp_path, contents))


def test_v1_decodes_and_correlates_nested_selected_files(tmp_path: Path) -> None:
    data = b"\x00synthetic\xff"
    path = _write_descriptor(
        tmp_path,
        _descriptor(
            [
                {
                    "on": "ui_loop",
                    "at": 1,
                    "event": {
                        "type": "selected_files",
                        "request_id": "open-1",
                        "status": "ok",
                        "files": [
                            {
                                "name": "fixture.bin",
                                "data_base64": b64encode(data).decode("ascii"),
                            }
                        ],
                    },
                }
            ]
        ),
    )

    clock = _Clock(1_000_000)
    source = SyntheticInputSource(path, clock_ns=clock)
    source.start_session()
    assert source.get_user_input_events().get_events() == []
    source.ui_step_completed()
    assert source.claim_file_selector(
        7, FileSelectionRequest(request_id="open-1", initial_path="/tmp")
    )

    clock.now_ns = 1_007_000
    selector_id, event = source.take_due_file_selection() or (None, None)

    assert selector_id == 7
    assert isinstance(event, SelectedFilesUserInputEvent)
    assert event.get_timestamp() == 7
    assert event.status is SelectedFilesStatus.OK
    assert [(file.name, file.data) for file in event.files] == [("fixture.bin", data)]


def test_selected_files_fails_without_an_active_request(tmp_path: Path) -> None:
    source = SyntheticInputSource(
        _write_descriptor(
            tmp_path,
            _descriptor(
                [
                    {
                        "on": "ui_loop",
                        "at": 0,
                        "event": {
                            "type": "selected_files",
                            "request_id": "open-1",
                            "status": "cancelled",
                        },
                    }
                ]
            ),
        )
    )
    source.start_session()

    with pytest.raises(RuntimeError, match="no matching file-selector request"):
        source.take_due_file_selection()


def test_selected_files_rejects_a_mismatched_request_on_poll(tmp_path: Path) -> None:
    source = SyntheticInputSource(
        _write_descriptor(
            tmp_path,
            _descriptor(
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
                ]
            ),
        )
    )
    source.start_session()
    source.claim_file_selector(
        1, FileSelectionRequest(request_id="actual", initial_path="/tmp")
    )

    with pytest.raises(RuntimeError, match="expects request_id='expected'"):
        source.take_due_file_selection()


@pytest.mark.parametrize(
    "event",
    [
        {
            "type": "selected_files",
            "request_id": "open-1",
            "status": "busy",
        },
        {
            "type": "selected_files",
            "request_id": "open-1",
            "status": "ok",
            "files": [{"name": "fixture.bin", "data_base64": "not base64"}],
        },
    ],
)
def test_selected_files_rejects_invalid_scripted_results(
    tmp_path: Path, event: object
) -> None:
    contents = _descriptor([{"on": "ui_loop", "at": 1, "event": event}])

    with pytest.raises(ValueError):
        SyntheticInputSource(_write_descriptor(tmp_path, contents))
