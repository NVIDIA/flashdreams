# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Client window composed with auxiliary input sources."""

from collections.abc import Callable, Sequence

from flashdreams.api_v2.client_window import ClientWindowLink, IClientWindow
from flashdreams.api_v2.input_source import InputSource
from flashdreams.api_v2.user_input_event import UserInputEvent
from flashdreams.runtime_v2.selected_file import FileSelectionRequest
from flashdreams.runtime_v2.session_desc import SessionDesc
from flashdreams.runtime_v2.step_result import StepResult
from flashdreams.runtime_v2.synthetic_input_source import SyntheticInputSource
from flashdreams.runtime_v2.user_input_events import UserInputEvents


class CompositeClientWindowError(RuntimeError):
    """Failure from one or more components during a lifecycle operation."""

    def __init__(self, operation: str, errors: Sequence[BaseException]) -> None:
        self.operation = operation
        self.errors = tuple(errors)
        details = "; ".join(f"{type(error).__name__}: {error}" for error in errors)
        super().__init__(
            f"CompositeClientWindow.{operation} failed for {len(errors)} "
            f"component(s): {details}"
        )


class CompositeClientWindow(IClientWindow):
    """Compose one primary window with auxiliary input sources."""

    def __init__(
        self,
        primary_window: IClientWindow,
        secondary_input_sources: Sequence[InputSource] = (),
        *,
        on_open: Callable[[], None] | None = None,
        on_close: Callable[[], None] | None = None,
        on_ui_step_completed: Callable[[], None] | None = None,
        file_selector_source: SyntheticInputSource | None = None,
    ) -> None:
        self._primary_window = primary_window
        self._secondary_input_sources = tuple(secondary_input_sources)
        self._on_open = on_open
        self._on_close = on_close
        self._on_ui_step_completed = on_ui_step_completed
        self._file_selector_source = file_selector_source

    @property
    def primary_window(self) -> IClientWindow:
        """Return the primary client window."""
        return self._primary_window

    @property
    def secondary_input_sources(self) -> tuple[InputSource, ...]:
        """Return secondary input sources in polling order."""
        return self._secondary_input_sources

    def get_user_input_events(self) -> UserInputEvents:
        """Return primary input followed by each secondary source's input."""
        source = self._file_selector_source
        if source is not None:
            completion = source.take_due_file_selection()
            if completion is not None:
                selector_id, event = completion
                active = self._active_file_selector
                if active is None:
                    raise RuntimeError(
                        "A scripted selected_files response is due, but no "
                        "file-selector request is active."
                    )
                if active[0] != selector_id or active[1].request_id != event.request_id:
                    raise RuntimeError(
                        "A scripted selected_files response no longer matches the "
                        "active file-selector request."
                    )
                self._complete_file_selector(
                    selector_id,
                    event.status,
                    event.files,
                    timestamp=event.timestamp,
                )
        events = self._primary_window.get_user_input_events().get_events()
        for source in self._secondary_input_sources:
            events.extend(source.get_user_input_events().get_events())
        return UserInputEvents(events)

    def put_user_input_event(self, event: UserInputEvent) -> None:
        """Queue an event on the primary window."""
        self._primary_window.put_user_input_event(event)

    @property
    def _active_file_selector(self) -> tuple[int, FileSelectionRequest] | None:
        """Return the primary window's active file selector."""
        return self._primary_window._active_file_selector

    @_active_file_selector.setter
    def _active_file_selector(
        self, value: tuple[int, FileSelectionRequest] | None
    ) -> None:
        self._primary_window._active_file_selector = value

    @property
    def _last_file_selector_id(self) -> int:
        """Return the primary window's last file-selector identifier."""
        return self._primary_window._last_file_selector_id

    @_last_file_selector_id.setter
    def _last_file_selector_id(self, value: int) -> None:
        self._primary_window._last_file_selector_id = value

    def _request_file_selector(
        self, selector_id: int, request: FileSelectionRequest
    ) -> None:
        """Use a scripted file result or ask the primary window."""
        source = self._file_selector_source
        if source is not None and source.claim_file_selector(selector_id, request):
            return
        self._primary_window._request_file_selector(selector_id, request)

    def _cancel_active_file_selectors(self) -> None:
        """Discard a scripted result or withdraw the primary selector."""
        source = self._file_selector_source
        if source is not None and source.cancel_claimed_file_selector():
            return
        self._primary_window._cancel_active_file_selectors()

    def ui_step_completed(self) -> None:
        """Notify interested secondary components after a UI-loop step."""
        if self._on_ui_step_completed is not None:
            self._on_ui_step_completed()

    def request_links(self, links: tuple[ClientWindowLink, ...]) -> None:
        """Delegate clickable regions only to the primary window."""
        self._primary_window.request_links(links)

    def request_hide_cursor(self, hide_cursor: bool) -> None:
        """Delegate cursor visibility only to the primary window."""
        self._primary_window.request_hide_cursor(hide_cursor)

    def request_lock_cursor_to_window(self, lock_cursor_to_window: bool) -> None:
        """Delegate cursor locking only to the primary window."""
        self._primary_window.request_lock_cursor_to_window(lock_cursor_to_window)

    def request_new_window_size(self, new_window_size: tuple[int, int]) -> None:
        """Delegate window resizing only to the primary window."""
        self._primary_window.request_new_window_size(new_window_size)

    def open(self, session_desc: SessionDesc) -> None:
        """Open the primary window and start the auxiliary input lifecycle."""
        primary_opened = False
        input_lifecycle_started = False
        try:
            self._primary_window.open(session_desc)
            primary_opened = True
            if self._on_open is not None:
                input_lifecycle_started = True
                self._on_open()
        except Exception as error:
            errors = [error]
            if input_lifecycle_started and self._on_close is not None:
                try:
                    self._on_close()
                except Exception as cleanup_error:
                    errors.append(cleanup_error)
            if primary_opened:
                try:
                    self._primary_window.close()
                except Exception as cleanup_error:
                    errors.append(cleanup_error)
            if len(errors) == 1:
                raise
            raise CompositeClientWindowError("open", errors) from error

    def write(self, result: StepResult) -> None:
        """Write a result to the primary window."""
        self._primary_window.write(result)

    def close(self) -> None:
        """End the auxiliary input lifecycle and close the primary window."""
        errors: list[BaseException] = []
        if self._on_close is not None:
            try:
                self._on_close()
            except Exception as error:
                errors.append(error)
        try:
            self._primary_window.close()
        except Exception as error:
            errors.append(error)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise CompositeClientWindowError("close", errors)


__all__ = ["CompositeClientWindow", "CompositeClientWindowError"]
