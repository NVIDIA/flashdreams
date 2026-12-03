# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone WebRTC server used by the v2 client window."""

from __future__ import annotations

import asyncio
import json
import math
import secrets
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from importlib.resources import files
from typing import Any, Literal, cast

import numpy as np
import torch
from aiohttp import web
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import VideoFrame
from loguru import logger
from torch.nn import functional as F

from flashdreams.api_v2.client_window import ClientWindowLink
from flashdreams.runtime_v2.cuda_utils import resolve_cuda_device
from flashdreams.runtime_v2.selected_file import (
    FileSelectionRequest,
    SelectedFile,
    SelectedFilesStatus,
    selected_file_suffix_allowed,
    selected_files_policy_status,
)
from flashdreams.runtime_v2.serving.security import BrowserSessionAuth
from flashdreams.runtime_v2.session_desc import SessionDesc
from flashdreams.runtime_v2.step_result import StepResult
from flashdreams.runtime_v2.user_input_event import (
    CloseUserInputEvent,
    FocusUserInputEvent,
    GamepadUserInputEvent,
    GameWheelUserInputEvent,
    KeyboardInputState,
    KeyboardUserInputEvent,
    MouseUserInputEvent,
    QueryStringUserInputEvent,
    ResetUserInputEvent,
    TouchUserInputEvent,
    UserInputEvent,
    XRControllerUserInputEvent,
)
from flashdreams.runtime_v2.video_tensor import VideoTensorLayout

_WEB_RESOURCES = files("flashdreams.runtime_v2.serving").joinpath("web")
_BROWSER_PAGE = _WEB_RESOURCES.joinpath("index.html").read_text(encoding="utf-8")
_BROWSER_SCRIPT = _WEB_RESOURCES.joinpath("app.js").read_text(encoding="utf-8")

_INTERACTIVE_FRAME_QUEUE_SIZE = 2
"""Send-ready frames retained while the media sender is temporarily busy."""

_TRANSFER_STREAM_PRIORITY = -1
"""Portable high-priority CUDA stream request for interactive output copies."""

_SHUTDOWN_DRAIN_TIMEOUT_SECONDS = 2.0
"""Bound shutdown time spent waiting for aiortc's next sender request."""

_AIOICE_COMPLETED_RETRY_MESSAGE = "Exception in callback Transaction.__retry()"
"""Asyncio callback message produced by the completed STUN retry race."""


def _handle_webrtc_loop_exception(
    loop: asyncio.AbstractEventLoop,
    context: dict[str, Any],
) -> None:
    """Suppress the completed-transaction race in ``aioice`` STUN retries."""
    # TODO: Remove after https://github.com/aiortc/aioice/pull/100 is released.
    if (
        type(context.get("exception")) is asyncio.InvalidStateError
        and isinstance(context.get("handle"), asyncio.TimerHandle)
        and context.get("message") == _AIOICE_COMPLETED_RETRY_MESSAGE
    ):
        return
    loop.default_exception_handler(context)


class _PinnedRGBFrameBuffer:
    """One reusable host frame for the synchronous CUDA materializer."""

    def __init__(self) -> None:
        self._shape: tuple[int, ...] | None = None
        self._frame: torch.Tensor | None = None
        self._retired_frames: list[torch.Tensor] = []

    def get(self, shape: tuple[int, ...]) -> torch.Tensor:
        """Return pinned storage matching the current output shape."""
        if self._shape != shape:
            self._shape = shape
            self._frame = None
        if self._frame is None:
            self._frame = torch.empty(
                shape,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
            )
        return self._frame

    def retire(self) -> None:
        """Keep storage alive when CUDA cannot prove a failed copy completed."""
        if self._frame is not None:
            self._retired_frames.append(self._frame)
            self._frame = None

    def close(self) -> None:
        """Release storage after the owning transfer streams are synchronized."""
        self._frame = None
        self._retired_frames.clear()


_QUARANTINED_CUDA_TRANSFERS: list[
    tuple[tuple[torch.cuda.Stream, ...], _PinnedRGBFrameBuffer]
] = []
"""Failed CUDA transfers retained so their pinned storage cannot be reused."""

_QUARANTINED_CUDA_TRANSFERS_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class _QueuedRGBFrame:
    """One owned video frame waiting for aiortc handoff."""

    frame: VideoFrame
    """Owned, send-ready video frame."""

    enqueued_at: float
    """Monotonic timestamp at which ``write`` admitted this frame."""


class _VideoTrack(MediaStreamTrack):
    """Video track whose frames are supplied by the server."""

    kind = "video"

    def __init__(self, frames_per_second: int) -> None:
        """Configure immediate delivery with a bounded unsent-frame mailbox.

        Args:
            frames_per_second: RTP timestamp resolution.
        """
        super().__init__()
        self._frames_per_second = frames_per_second
        self._time_base = Fraction(1, frames_per_second)
        self._sender_loop = asyncio.get_running_loop()
        self._frames: deque[_QueuedRGBFrame] = deque()
        self._frame_available = asyncio.Event()
        self._sender_drained = threading.Event()
        self._sender_drained.set()
        self._recv_lock = asyncio.Lock()
        self._state_lock = threading.Lock()
        self._wake_scheduled = False
        self._enqueued_count = 0
        self._handed_off_count = 0
        self._dropped_for_lag = 0
        self._discarded_on_disconnect_count = 0
        self._discarded_on_session_change_count = 0
        self._discarded_on_close_count = 0
        self._first_enqueued_at: float | None = None
        self._next_pts = 0
        self._frame_in_flight = False
        self._media_connected = False
        self._closed = False

    def metrics_snapshot(self) -> dict[str, float | int]:
        """Return counters and queue age without blocking frame delivery."""
        with self._state_lock:
            oldest_queue_age_s = (
                0.0
                if not self._frames
                else max(0.0, time.monotonic() - self._frames[0].enqueued_at)
            )
            sender_metrics = {
                "webrtc_sender_queue_depth_count": len(self._frames),
                "webrtc_sender_queue_capacity_count": (_INTERACTIVE_FRAME_QUEUE_SIZE),
                "webrtc_sender_enqueued_count": self._enqueued_count,
                "webrtc_sender_handed_off_count": self._handed_off_count,
                "webrtc_sender_dropped_for_lag_count": self._dropped_for_lag,
                "webrtc_sender_discarded_on_disconnect_count": (
                    self._discarded_on_disconnect_count
                ),
                "webrtc_sender_discarded_on_session_change_count": (
                    self._discarded_on_session_change_count
                ),
                "webrtc_sender_discarded_on_close_count": (
                    self._discarded_on_close_count
                ),
                "webrtc_sender_oldest_queue_age_s": oldest_queue_age_s,
            }
        return sender_metrics

    def enqueue(self, frame: VideoFrame) -> bool:
        """Synchronously admit one real frame and wake the sender.

        Returns:
            Whether the frame was admitted. Rejected when the track is closed
            or media is disconnected.
        """
        with self._state_lock:
            if self._closed or not self._media_connected:
                return False
            enqueued_at = time.monotonic()
            queued_frame = _QueuedRGBFrame(
                frame=frame,
                enqueued_at=enqueued_at,
            )
            if len(self._frames) >= _INTERACTIVE_FRAME_QUEUE_SIZE:
                self._frames.popleft()
                self._dropped_for_lag += 1
            self._frames.append(queued_frame)
            self._sender_drained.clear()
            self._enqueued_count += 1
            schedule_wake = not self._wake_scheduled
            self._wake_scheduled = True
        if schedule_wake:
            self._sender_loop.call_soon_threadsafe(self._finish_enqueue)
        return True

    def set_media_connected(self, connected: bool) -> None:
        """Admit frames only while the peer has an active media connection.

        Disconnecting immediately clears queued frames and counts them under
        ``webrtc_sender_discarded_on_disconnect_count``.
        """
        with self._state_lock:
            if self._closed or self._media_connected == connected:
                return
            self._media_connected = connected
            if connected:
                return
            discarded_count = len(self._frames)
            self._frames.clear()
            self._discarded_on_disconnect_count += discarded_count
            if not self._frame_in_flight:
                self._sender_drained.set()
        self._frame_available.clear()

    async def recv(self) -> VideoFrame:
        """Serialize aiortc demand for the bounded frame queue."""
        async with self._recv_lock:
            with self._state_lock:
                if self._frame_in_flight:
                    self._frame_in_flight = False
                    if not self._frames:
                        self._sender_drained.set()
            return await self._recv_one()

    def wait_until_drained(self, timeout_s: float) -> bool:
        """Wait until aiortc requests another frame after the latest handoff."""
        return self._sender_drained.wait(timeout_s)

    async def start_session(self) -> None:
        """Discard queued frames that belong to the replaced session."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Cannot start a session on a closed video track.")
            discarded_count = len(self._frames)
            self._frames.clear()
            self._first_enqueued_at = None
            self._discarded_on_session_change_count += discarded_count
            if not self._frame_in_flight:
                self._sender_drained.set()
        self._frame_available.clear()

    async def _recv_one(self) -> VideoFrame:
        """Return the next send-ready frame immediately when aiortc requests it."""
        if self._closed:
            raise MediaStreamError
        queued_frame = await self._next_queued_frame()
        if self._first_enqueued_at is None:
            self._first_enqueued_at = queued_frame.enqueued_at
        elapsed = queued_frame.enqueued_at - self._first_enqueued_at
        pts = max(self._next_pts, round(elapsed * self._frames_per_second))

        video_frame = queued_frame.frame
        video_frame.pts = pts
        video_frame.time_base = self._time_base
        self._next_pts = pts + 1
        with self._state_lock:
            self._frame_in_flight = True
            self._handed_off_count += 1
        return video_frame

    async def close(self) -> None:
        """Stop the track and release a pending receiver.

        Queued frames still present on a direct close are counted under
        ``webrtc_sender_discarded_on_close_count``.
        """
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._media_connected = False
            self._wake_scheduled = False
            discarded_count = len(self._frames)
            self._frames.clear()
            self._frame_in_flight = False
            self._sender_drained.set()
            self._discarded_on_close_count += discarded_count
        self._frame_available.set()
        self.stop()

    def _finish_enqueue(self) -> None:
        """Wake a waiting receiver after a cross-thread enqueue."""
        with self._state_lock:
            self._wake_scheduled = False
        self._frame_available.set()

    async def _next_queued_frame(self) -> _QueuedRGBFrame:
        while True:
            with self._state_lock:
                if self._frames:
                    queued_frame = self._frames.popleft()
                    if not self._frames:
                        self._frame_available.clear()
                    return queued_frame
                if self._closed:
                    raise MediaStreamError
                self._frame_available.clear()
            await self._frame_available.wait()


@dataclass(frozen=True, slots=True)
class _PendingFileSelection:
    """One open file-selector request and the upload rules it sets."""

    selector_id: str
    """Window selector this upload answers. Never sent to the browser."""

    request: FileSelectionRequest
    """The app's request, whose ``accept`` and limits the upload must meet."""


@dataclass(slots=True)
class _FileUpload:
    """One pick whose files are arriving, one request per file."""

    policy: _PendingFileSelection
    """The open request this upload answers."""

    count: int
    """How many files the browser said it will send."""

    files: list[SelectedFile] = field(default_factory=list)
    """Files received so far, in order."""

    total_bytes: int = 0
    """Bytes received so far across ``files``."""

    reader: asyncio.Task[Any] | None = None
    """The request reading a file now, if any. Another one meanwhile is refused."""

    def stop(self) -> None:
        """Stop the read in progress, so a forgotten upload frees its bytes now."""
        if self.reader is not None:
            self.reader.cancel()


class WebRTCServer:
    """Own the HTTP, signaling, input buffering, and media transport."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        startup_timeout_seconds: float = 10.0,
        auth_token: str | None = None,
        allowed_origins: tuple[str, ...] | None = None,
    ) -> None:
        """
        Args:
            host: Interface on which the HTTP server listens.
            port: Listening port. Zero asks the operating system to choose one.
            startup_timeout_seconds: Maximum time to wait for server startup.
            auth_token: Reusable owner bearer; otherwise read the configured token file.
            allowed_origins: Exact browser origins; otherwise read the environment.

        Raises:
            RuntimeError: The server cannot start.
            TimeoutError: The server does not start before the timeout.
        """
        if not host:
            raise ValueError("host must not be empty.")
        if port < 0 or port > 65535:
            raise ValueError("port must be between 0 and 65535.")
        if startup_timeout_seconds <= 0:
            raise ValueError("startup_timeout_seconds must be > 0.")

        self._host = host
        self._port = port
        self._auth = BrowserSessionAuth(
            host, auth_token=auth_token, allowed_origins=allowed_origins
        )
        if self._auth.no_login:
            logger.info(
                "WebRTC no-login mode trusts every local process and loopback "
                "port forwarder; launch without --no-login on shared hosts."
            )
        self._viewer_callback: Callable[[bool], None] | None = None
        self._viewer_connected = False
        self._startup_timeout_seconds = startup_timeout_seconds
        self._input_callback: Callable[[UserInputEvent], None] | None = None
        self._started = threading.Event()
        self._startup_error: BaseException | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._runner: web.AppRunner | None = None
        self._offer_lock: asyncio.Lock | None = None
        self._peer_connection: RTCPeerConnection | None = None
        self._control_channel: Any | None = None
        self._sent_cursor_options: tuple[bool, bool] | None = None
        self._browser_focus: tuple[int, bool] | None = None
        self._link_lock = threading.Lock()
        self._links: tuple[ClientWindowLink, ...] = ()
        self._pressed_link: tuple[str, int, ClientWindowLink] | None = None
        self._video_track: _VideoTrack | None = None
        self._final_video_track_metrics: dict[str, float | int] | None = None
        self._media_connected = threading.Event()
        self._session_desc: SessionDesc | None = None
        self._window_size: tuple[int, int] | None = None
        self._event_origin_ns: int | None = None
        self._transfer_streams: dict[int, torch.cuda.Stream] = {}
        self._materialization_buffer = _PinnedRGBFrameBuffer()
        self._materialization_count = 0
        self._closed = False
        self._client_connected = False
        self._hide_cursor = False
        self._lock_cursor_to_window = False
        # Upload tokens, touched only on the event loop once it runs.
        self._pending_file_requests: dict[str, _PendingFileSelection] = {}
        self._uploading_file_requests: dict[str, _FileUpload] = {}
        self._file_selector_callback: (
            Callable[[str, SelectedFilesStatus, tuple[SelectedFile, ...]], None] | None
        ) = None
        self._thread = threading.Thread(
            target=self._run_server,
            name="flashdreams-webrtc",
            daemon=True,
        )
        self._thread.start()
        if not self._started.wait(startup_timeout_seconds):
            raise TimeoutError("WebRTC server did not start before the timeout.")
        if self._startup_error is not None:
            raise RuntimeError(
                "WebRTC server failed to start."
            ) from self._startup_error

    @property
    def host(self) -> str:
        """Return the interface on which the server is listening."""
        return self._host

    @property
    def port(self) -> int:
        """Return the bound server port."""
        return self._port

    @property
    def url(self) -> str:
        """Return the browser URL for this server."""
        if self._auth.browser_origin is not None:
            return f"{self._auth.browser_origin}/"
        host = f"[{self._host}]" if ":" in self._host else self._host
        return f"http://{host}:{self._port}/"

    @property
    def pairing_url(self) -> str | None:
        """Return a one-click link carrying the owner bearer, if one is set.

        Browsers never send a URL fragment to the server; the page stores the
        bearer like a pasted one and removes it from the address bar.
        """
        token = self._auth.token
        return None if token is None else f"{self.url}#pair={token}"

    @property
    def browser_focused(self) -> bool | None:
        """Return the last known viewport focus, or ``None`` before it is reported."""
        context = self._browser_focus
        return None if context is None else context[1]

    @property
    def input_timestamp_origin_ns(self) -> int | None:
        """Return the server event clock's monotonic origin."""
        return self._event_origin_ns

    def metrics_snapshot(self) -> dict[str, float | int]:
        """Return non-blocking sender diagnostics."""
        track = self._video_track
        if track is not None:
            sender_metrics = track.metrics_snapshot()
        elif self._final_video_track_metrics is not None:
            sender_metrics = self._final_video_track_metrics
        else:
            sender_metrics = {
                "webrtc_sender_queue_depth_count": 0,
                "webrtc_sender_queue_capacity_count": _INTERACTIVE_FRAME_QUEUE_SIZE,
                "webrtc_sender_enqueued_count": 0,
                "webrtc_sender_handed_off_count": 0,
                "webrtc_sender_dropped_for_lag_count": 0,
                "webrtc_sender_discarded_on_disconnect_count": 0,
                "webrtc_sender_discarded_on_session_change_count": 0,
                "webrtc_sender_discarded_on_close_count": 0,
                "webrtc_sender_oldest_queue_age_s": 0.0,
            }
        return {
            **sender_metrics,
            "webrtc_sender_materialized_count": self._materialization_count,
        }

    def configure_links(self, links: tuple[ClientWindowLink, ...]) -> None:
        """Replace the server-side clickable regions over the output content."""
        with self._link_lock:
            if links != self._links:
                self._links = links
                self._pressed_link = None

    def _cancel_link_press(self) -> None:
        with self._link_lock:
            self._pressed_link = None

    def _consume_link_pointer(
        self,
        pointer: tuple[str, int],
        action: str,
        x: float,
        y: float,
        *,
        in_content: bool,
    ) -> bool:
        """Consume a link press and open its destination only on a matching release."""
        with self._link_lock:
            link = next(
                (
                    candidate
                    for candidate in self._links
                    if in_content
                    and not self._lock_cursor_to_window
                    and candidate.bounds[0] <= x < candidate.bounds[2]
                    and candidate.bounds[1] <= y < candidate.bounds[3]
                ),
                None,
            )
            if action == "start":
                self._pressed_link = (*pointer, link) if link is not None else None
                return link is not None
            pressed = self._pressed_link
            if pressed is None or pressed[:2] != pointer:
                return False
            if action == "move":
                return True
            self._pressed_link = None
            channel = self._control_channel
            if (
                action == "end"
                and link is not None
                and link == pressed[2]
                and channel is not None
                and channel.readyState == "open"
            ):
                channel.send(json.dumps({"type": "open_url", "url": link.url}))
            return True

    def configure_cursor(
        self, *, hide_cursor: bool, lock_cursor_to_window: bool
    ) -> None:
        """Apply cursor options and notify an already-connected browser."""
        if not isinstance(hide_cursor, bool):
            raise TypeError("hide_cursor must be a bool.")
        if not isinstance(lock_cursor_to_window, bool):
            raise TypeError("lock_cursor_to_window must be a bool.")
        if (
            hide_cursor == self._hide_cursor
            and lock_cursor_to_window == self._lock_cursor_to_window
        ):
            return
        self._hide_cursor = hide_cursor
        with self._link_lock:
            self._lock_cursor_to_window = lock_cursor_to_window
            self._pressed_link = None
        loop = self._loop
        if loop is not None and self._control_channel is not None:
            loop.call_soon_threadsafe(self._send_cursor_options)

    def _send_cursor_options(self) -> None:
        """Send current cursor options on the WebRTC event-loop thread."""
        channel = self._control_channel
        if channel is None or channel.readyState != "open":
            return
        cursor_options = (self._hide_cursor, self._lock_cursor_to_window)
        if cursor_options == self._sent_cursor_options:
            return
        channel.send(
            json.dumps(
                {
                    "type": "cursor_options",
                    "hide_cursor": cursor_options[0],
                    "lock_cursor_to_window": cursor_options[1],
                }
            )
        )

        self._sent_cursor_options = cursor_options

    def request_file_selector(
        self, selector_id: str, request: FileSelectionRequest
    ) -> None:
        """Ask the connected browser to open a file selector.

        The browser cannot use a host path, so ``initial_path`` is ignored.
        Without a connected viewer the request completes as ``UNAVAILABLE``.

        Args:
            selector_id: Window selector reported back with this result.
            request: File selector to show.
        """
        policy = _PendingFileSelection(selector_id=selector_id, request=request)
        loop = self._loop
        if loop is None:
            raise RuntimeError("WebRTC server is not running.")
        loop.call_soon_threadsafe(self._open_client_side_file_selector, policy)

    def cancel_file_selectors(self) -> None:
        """Forget every open selector and close the viewer's prompt.

        A later upload for a forgotten selector is refused.
        """
        loop = self._loop
        if loop is None:
            self._pending_file_requests.clear()
            return
        # On the event loop, after any opening still queued for a forgotten selector.
        loop.call_soon_threadsafe(self._withdraw_file_selectors)

    def _withdraw_file_selectors(self) -> None:
        """Forget open selectors and tell the viewer to close its prompt."""
        self._pending_file_requests.clear()
        for upload in self._uploading_file_requests.values():
            upload.stop()
        self._uploading_file_requests.clear()
        channel = self._control_channel
        if channel is not None and channel.readyState == "open":
            channel.send(json.dumps({"type": "file_selector_cancel"}))

    def _open_client_side_file_selector(self, policy: _PendingFileSelection) -> None:
        """Send the selector to the browser and remember its upload policy.

        The browser gets an unguessable token instead of the selector id, so a
        page that cannot read the data channel cannot answer the selector.
        """
        channel = self._control_channel
        if channel is None or channel.readyState != "open":
            self._emit_selected_files(
                policy.selector_id, status=SelectedFilesStatus.UNAVAILABLE
            )
            return
        token = secrets.token_urlsafe(16)
        self._pending_file_requests[token] = policy
        channel.send(
            json.dumps(
                {
                    "type": "file_selector",
                    "id": token,
                    "accept": list(policy.request.accept),
                    "max_file_bytes": policy.request.max_file_bytes,
                    "max_file_count": policy.request.max_file_count,
                }
            )
        )

    def _take_pending_file_request(self, token: str) -> _PendingFileSelection | None:
        """Return and consume the policy for ``token``, if it was pending."""
        return self._pending_file_requests.pop(token, None)

    def _complete_abandoned_file_selectors(self) -> None:
        """Answer every open pick as ``UNAVAILABLE`` because the viewer left."""
        abandoned = (
            *self._pending_file_requests.values(),
            *(upload.policy for upload in self._uploading_file_requests.values()),
        )
        self._pending_file_requests.clear()
        for upload in self._uploading_file_requests.values():
            upload.stop()
        self._uploading_file_requests.clear()
        for policy in abandoned:
            self._emit_selected_files(
                policy.selector_id, status=SelectedFilesStatus.UNAVAILABLE
            )

    def event_timestamp_us(self) -> np.uint64:
        """Return the current timestamp relative to this server's first session.

        Raises:
            RuntimeError: The server has not opened a session.
        """
        timestamp_us = self._timestamp_us()
        if timestamp_us is None:
            raise RuntimeError("Open the WebRTC server before reading its clock.")
        return timestamp_us

    def open(self, session_desc: SessionDesc) -> None:
        """Configure the server for one session's generated video.

        A replacement session may open an active server again when its stream
        format is unchanged. The peer connection stays up and frames still
        queued from the previous session are discarded.

        Args:
            session_desc: Resolved dimensions, frame rate, and tensor layout.

        Raises:
            RuntimeError: The server is closed or has no input callback.
            TimeoutError: The active video track cannot begin the replacement
                before the server timeout.
            ValueError: A replacement changes the negotiated stream format.
        """
        if self._closed:
            raise RuntimeError("Cannot open a closed WebRTC server.")
        if self._input_callback is None:
            raise RuntimeError("Register an input callback before opening WebRTC.")
        current_session_desc = self._session_desc
        if current_session_desc is not None and not _same_stream_format(
            current_session_desc,
            session_desc,
        ):
            raise ValueError(
                "A replacement WebRTC session must keep the same stream format: "
                "output layout, frame rates, width, and height."
            )

        track = self._video_track
        loop = self._loop
        if track is not None and loop is not None:
            future = asyncio.run_coroutine_threadsafe(
                self._start_session_if_active(track), loop
            )
            try:
                future.result(timeout=self._startup_timeout_seconds)
            except BaseException:
                future.cancel()
                raise
        self._session_desc = session_desc
        self.configure_links(())
        if current_session_desc is None:
            self._window_size = (
                session_desc.video_width,
                session_desc.video_height,
            )
        if self._event_origin_ns is None:
            # Keep timestamps comparable across sessions so events buffered
            # during a handoff retain their real order.
            self._event_origin_ns = time.monotonic_ns()
        if loop is None:
            self._pending_file_requests.clear()
        else:
            loop.call_soon_threadsafe(self._pending_file_requests.clear)

    def request_new_window_size(self, new_window_size: tuple[int, int]) -> None:
        """Change the dimensions used to present subsequent UI frames.

        Frames already queued at the old dimensions are discarded before the
        new presentation size becomes active. The fixed session output is
        resampled on its current device before host materialization. WebRTC
        carries each frame's dimensions, so the peer connection and current
        application session stay alive.

        Args:
            new_window_size: Requested ``(width, height)`` in pixels.

        Raises:
            RuntimeError: The server is closed or has no open session.
            TimeoutError: The active video track cannot be reset before the
                server timeout.
        """
        if self._closed:
            raise RuntimeError("Cannot resize a closed WebRTC server.")
        session_desc = self._session_desc
        window_size = self._window_size
        if session_desc is None or window_size is None:
            raise RuntimeError("Open the WebRTC server before resizing.")
        width, height = new_window_size
        if (width, height) == window_size:
            return

        track = self._video_track
        loop = self._loop
        if track is not None and loop is not None:
            future = asyncio.run_coroutine_threadsafe(
                self._start_session_if_active(track), loop
            )
            try:
                future.result(timeout=self._startup_timeout_seconds)
            except BaseException:
                future.cancel()
                raise
        self._window_size = (width, height)

    def register_input_callback(
        self, callback: Callable[[UserInputEvent], None]
    ) -> None:
        """Register the function called for each received browser event.

        Args:
            callback: Function that accepts one validated, timestamped event.

        Raises:
            RuntimeError: A callback has already been registered.
        """
        if self._input_callback is not None:
            raise RuntimeError("An input callback is already registered.")
        self._input_callback = callback

    def register_file_selector_callback(
        self,
        callback: Callable[[str, SelectedFilesStatus, tuple[SelectedFile, ...]], None],
    ) -> None:
        """Register how open file selectors report back, by selector id.

        Args:
            callback: Called once per selector on the server thread, with its
                status and files.
        """
        self._file_selector_callback = callback

    def write(self, result: StepResult) -> None:
        """Materialize and admit one generated result to the sender mailbox.

        Args:
            result: Generated frames matching the description passed to
                :meth:`open`.

        Raises:
            RuntimeError: The server is not open or has been closed.
            ValueError: The result shape, layout, or frame count is invalid.
        """
        if self._closed:
            raise RuntimeError("Cannot write to a closed WebRTC server.")
        session_desc = self._session_desc
        window_size = self._window_size
        if session_desc is None or window_size is None:
            raise RuntimeError("Open the WebRTC server before writing.")
        frames = _validated_result_frames(
            result,
            session_desc,
            window_size,
        )
        if result.frame_count != 1:
            raise ValueError(
                "WebRTC window writes must contain exactly one UI-composited frame."
            )
        track = self._video_track
        if track is None:
            return
        queued_frame = self._materialize_video_frame(
            result,
            frames[0],
            window_size,
        )
        track.enqueue(queued_frame)

    def close(self) -> None:
        """Close the peer connection and stop the WebRTC server."""
        if self._closed:
            return
        self.configure_links(())
        self._closed = True
        failures: list[BaseException] = []
        track = self._video_track
        if track is not None and self._media_connected.is_set():
            try:
                track.wait_until_drained(_SHUTDOWN_DRAIN_TIMEOUT_SECONDS)
            except BaseException as error:
                failures.append(error)
        loop = self._loop
        if loop is not None:
            future = None
            try:
                future = asyncio.run_coroutine_threadsafe(
                    asyncio.wait_for(
                        self._shutdown(),
                        timeout=self._startup_timeout_seconds,
                    ),
                    loop,
                )
                future.result(timeout=self._startup_timeout_seconds + 1.0)
            except BaseException as error:
                if future is not None:
                    future.cancel()
                failures.append(error)
        transfer_streams = tuple(self._transfer_streams.values())
        transfers_drained = True
        for stream in transfer_streams:
            try:
                stream.synchronize()
            except BaseException as error:
                transfers_drained = False
                failures.append(error)
        self._transfer_streams.clear()
        if transfers_drained:
            self._materialization_buffer.close()
        else:
            with _QUARANTINED_CUDA_TRANSFERS_LOCK:
                _QUARANTINED_CUDA_TRANSFERS.append(
                    (transfer_streams, self._materialization_buffer)
                )
        if loop is not None:
            try:
                loop.call_soon_threadsafe(loop.stop)
            except BaseException as error:
                failures.append(error)
        try:
            self._thread.join(timeout=self._startup_timeout_seconds)
        except BaseException as error:
            failures.append(error)
        if self._thread.is_alive():
            failures.append(
                TimeoutError("WebRTC server did not stop before the timeout.")
            )
        self._loop = None
        if failures:
            primary = failures[0]
            for secondary in failures[1:]:
                logger.opt(exception=secondary).warning(
                    "Additional WebRTC cleanup failure"
                )
            raise primary

    def _materialize_video_frame(
        self,
        result: StepResult,
        frame: torch.Tensor,
        window_size: tuple[int, int],
    ) -> VideoFrame:
        """Return one owned video frame before admitting it to WebRTC."""
        if not frame.is_cuda:
            frame = _resize_video_frame(frame, window_size)
            materialized = _prepare_cpu_video_frame(frame)
            self._materialization_count += 1
            return materialized
        device = resolve_cuda_device(frame.device)
        transfer_stream = self._transfer_stream(device)
        with torch.cuda.device(device), torch.cuda.stream(transfer_stream):
            result.read_output()
            frame = _resize_video_frame(frame, window_size)
        materialized = _materialize_cuda_video_frame(
            frame,
            transfer_stream=transfer_stream,
            buffer=self._materialization_buffer,
        )
        self._materialization_count += 1
        return materialized

    def _transfer_stream(
        self,
        device: torch.device,
    ) -> torch.cuda.Stream:
        """Return the sink-owned high-priority CUDA transfer stream."""
        device = resolve_cuda_device(device)
        assert device.index is not None
        stream = self._transfer_streams.get(device.index)
        if stream is None:
            with torch.cuda.device(device):
                stream = torch.cuda.Stream(
                    device=device,
                    priority=_TRANSFER_STREAM_PRIORITY,
                )
            self._transfer_streams[device.index] = stream
        return stream

    def _run_server(self) -> None:
        """Own the WebRTC asyncio loop for the lifetime of the server."""
        loop = asyncio.new_event_loop()
        loop.set_exception_handler(_handle_webrtc_loop_exception)
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._start_server())
        except BaseException as error:
            self._startup_error = error
            self._started.set()
            loop.close()
            return
        self._started.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    async def _start_server(self) -> None:
        """Create and bind the standalone aiohttp application."""
        self._offer_lock = asyncio.Lock()
        app = web.Application(middlewares=[self._authorize_request])
        app.router.add_get("/", self._serve_browser)
        app.router.add_get("/app.js", self._serve_browser_script)
        app.router.add_get("/healthz", self._health)
        app.router.add_post("/api/webrtc/offer", self._offer)
        app.router.add_post("/api/files", self._upload_selected_file)
        # Requests may contain application query data; never log credentials or URLs.
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        address_family = socket.AF_INET6 if ":" in self._host else socket.AF_INET
        server_socket = socket.socket(address_family, socket.SOCK_STREAM)
        try:
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind((self._host, self._port))
            server_socket.setblocking(False)
            server_socket.listen(128)
            self._port = int(server_socket.getsockname()[1])
            site = web.SockSite(runner, server_socket)
            await site.start()
        except Exception:
            server_socket.close()
            await runner.cleanup()
            raise
        self._runner = runner

    @web.middleware
    async def _authorize_request(
        self, request: web.Request, handler: Callable[[web.Request], Any]
    ) -> web.StreamResponse:
        """Apply one policy to browser assets, readiness, signaling, and uploads."""
        try:
            self._auth.authorize(
                request, self._port, protected=request.path not in {"/", "/app.js"}
            )
            response = await handler(request)
        except web.HTTPException as error:
            response = error
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": (
                    "default-src 'self'; script-src 'self'; "
                    "style-src 'self' 'unsafe-inline'; media-src 'self' blob:; "
                    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
                ),
            }
        )
        if isinstance(response, web.HTTPException):
            raise response
        return response

    def register_viewer_callback(self, callback: Callable[[bool], None]) -> None:
        """Report active-peer connection transitions on the server thread."""
        self._viewer_callback = callback

    def _set_viewer_connected(self, connected: bool) -> None:
        """Report connectivity and invalidate consumers on every retirement."""
        if self._viewer_connected != connected or not connected:
            self._viewer_connected = connected
            if self._viewer_callback is not None:
                self._viewer_callback(connected)

    def rotate_auth_token(self, token: str | None) -> None:
        """Disconnect the owner and revoke pending offers, uploads, and old bearers.

        Call from the application thread. ``None`` disables admission until a
        new token is installed; it never enables no-login access.
        """
        loop = self._loop
        if loop is None or self._closed:
            raise RuntimeError("WebRTC server is not running.")
        if threading.current_thread() is self._thread:
            raise RuntimeError("Rotate WebRTC credentials from the application thread.")
        future = asyncio.run_coroutine_threadsafe(self._rotate_auth_token(token), loop)
        future.result(timeout=self._startup_timeout_seconds)

    async def _rotate_auth_token(self, token: str | None) -> None:
        """Fence authorization before awaiting active-peer cleanup."""
        self._auth.rotate(token)
        peer = self._peer_connection
        if peer is not None:
            await self._release_peer_connection(peer)
        else:
            self._set_viewer_connected(False)
            self._complete_abandoned_file_selectors()

    async def _serve_browser(self, _: web.Request) -> web.Response:
        """Return the minimal browser client."""
        return web.Response(text=_BROWSER_PAGE, content_type="text/html")

    async def _serve_browser_script(self, _: web.Request) -> web.Response:
        """Return the browser client's JavaScript."""
        return web.Response(text=_BROWSER_SCRIPT, content_type="text/javascript")

    async def _health(self, _: web.Request) -> web.Response:
        """Report whether the server has an open session and client."""
        return web.json_response(
            {
                "open": self._session_desc is not None,
                "client_connected": self._client_connected,
                "hide_cursor": self._hide_cursor,
                "lock_cursor_to_window": self._lock_cursor_to_window,
            }
        )

    async def _upload_selected_file(self, request: web.Request) -> web.Response:
        """Receive one chosen file; the last one answers the pick.

        The browser posts each file as its own request, in order, with the raw
        file bytes as the body. Every byte read is then a file byte, held to
        the request's own limits before it is read.
        """
        generation = self._auth.authorize(request, self._port, protected=True)
        peer = self._peer_connection
        if self._closed:
            raise web.HTTPServiceUnavailable(reason="WebRTC server is closed.")
        if self._timestamp_us() is None:
            raise web.HTTPConflict(reason="WebRTC server is not open.")
        token = request.query.get("id")
        if not isinstance(token, str) or not token:
            raise web.HTTPBadRequest(reason="File upload requires an id.")
        count = _query_int(request, "count")
        upload = self._uploading_file_requests.get(token)
        if upload is None:
            policy = self._take_pending_file_request(token)
            if policy is None:
                raise web.HTTPConflict(reason="No pending file selection for this id.")
            # Tracked until it ends so a viewer that leaves mid-upload is answered.
            upload = _FileUpload(policy=policy, count=count or 0)
            self._uploading_file_requests[token] = upload

        def finish(
            status: SelectedFilesStatus, files: tuple[SelectedFile, ...] = ()
        ) -> None:
            if self._uploading_file_requests.get(token) is upload:
                del self._uploading_file_requests[token]
                self._emit_selected_files(
                    upload.policy.selector_id, status=status, files=files
                )

        limits = upload.policy.request
        name = request.query.get("name", "")
        size = request.content_length
        if (
            upload.reader is not None
            or upload.count < 1
            or count != upload.count
            or _query_int(request, "index") != len(upload.files)
            or not name
        ):
            finish(SelectedFilesStatus.UNAVAILABLE)
            raise web.HTTPBadRequest(reason="File upload is out of order.")
        if upload.count > limits.max_file_count:
            finish(SelectedFilesStatus.TOO_LARGE)
            raise web.HTTPBadRequest(reason="File upload has too many files.")
        if not selected_file_suffix_allowed(name, limits.accept):
            finish(SelectedFilesStatus.DISALLOWED_TYPE)
            return web.Response(status=204)
        if request.headers.get("Content-Encoding", "identity").lower() != "identity":
            # aiohttp would inflate it, past the length checked below.
            finish(SelectedFilesStatus.UNAVAILABLE)
            raise web.HTTPBadRequest(reason="File uploads must not be encoded.")
        if size is None:
            finish(SelectedFilesStatus.UNAVAILABLE)
            raise web.HTTPLengthRequired()
        allowed = min(
            limits.max_file_bytes, limits.max_total_bytes - upload.total_bytes
        )
        if size > allowed:
            finish(SelectedFilesStatus.TOO_LARGE)
            raise web.HTTPRequestEntityTooLarge(max_size=allowed, actual_size=size)
        upload.reader = asyncio.current_task()
        try:
            data = await request.content.readexactly(size)
        except asyncio.IncompleteReadError as error:
            finish(SelectedFilesStatus.UNAVAILABLE)
            raise web.HTTPBadRequest(reason="File upload ended early.") from error
        except BaseException:
            finish(SelectedFilesStatus.UNAVAILABLE)
            raise
        finally:
            upload.reader = None
        self._auth.check_generation(generation)
        if (
            self._peer_connection is not peer
            or self._uploading_file_requests.get(token) is not upload
        ):
            raise web.HTTPConflict(reason="File selection owner changed.")
        upload.files.append(SelectedFile(name=name, data=data))
        upload.total_bytes += size
        if len(upload.files) < upload.count:
            return web.Response(status=204)
        files = tuple(upload.files)
        rejected = selected_files_policy_status(
            [(chosen.name, len(chosen.data)) for chosen in files], limits
        )
        if rejected is None:
            finish(SelectedFilesStatus.OK, files)
        else:
            finish(rejected)
        return web.Response(status=204)

    async def _offer(self, request: web.Request) -> web.Response:
        """Negotiate one browser peer connection."""
        generation = self._auth.authorize(request, self._port, protected=True)
        if self._closed:
            raise web.HTTPServiceUnavailable(reason="WebRTC server is closed.")
        if self._session_desc is None:
            raise web.HTTPConflict(reason="WebRTC server is not open.")

        try:
            payload = await request.json()
        except (json.JSONDecodeError, web.HTTPException) as error:
            raise web.HTTPBadRequest(reason="Expected a JSON WebRTC offer.") from error
        self._auth.check_generation(generation)
        if not isinstance(payload, dict):
            raise web.HTTPBadRequest(reason="WebRTC offer must be an object.")
        sdp = payload.get("sdp")
        offer_type = payload.get("type")
        if not isinstance(sdp, str) or not isinstance(offer_type, str):
            raise web.HTTPBadRequest(
                reason="WebRTC offer requires string sdp and type."
            )

        offer_lock = self._offer_lock
        if offer_lock is None:
            raise web.HTTPServiceUnavailable(reason="WebRTC server is not ready.")
        async with offer_lock:
            self._auth.check_generation(generation)
            if self._closed:
                raise web.HTTPServiceUnavailable(reason="WebRTC server is closed.")
            session_desc = self._session_desc
            if session_desc is None:
                raise web.HTTPConflict(reason="WebRTC server is not open.")

            peer_connection = RTCPeerConnection()
            video_track = _VideoTrack(session_desc.frames_per_second_for_ui)
            peer_connection.addTrack(video_track)
            has_reliable_control = False
            control_channel: Any | None = None

            def is_active() -> bool:
                return (
                    self._peer_connection is peer_connection
                    and self._auth.generation == generation
                )

            @peer_connection.on("datachannel")
            def on_datachannel(channel: Any) -> None:
                nonlocal control_channel, has_reliable_control
                is_reliable_control = channel.label == "controls"
                if is_reliable_control:
                    has_reliable_control = True
                    control_channel = channel
                    if is_active():
                        self._client_connected = True
                        self._control_channel = channel

                        self._sent_cursor_options = None
                        self._cancel_link_press()

                    @channel.on("open")
                    def on_open() -> None:
                        if is_active():
                            self._send_cursor_options()

                    if is_active() and channel.readyState == "open":
                        self._send_cursor_options()

                @channel.on("message")
                def on_message(message: Any) -> None:
                    if (
                        not is_active()
                        or peer_connection.connectionState != "connected"
                    ):
                        return
                    try:
                        self._buffer_browser_message(message)
                    except ValueError as error:
                        channel.send(
                            json.dumps({"type": "error", "message": str(error)})
                        )

                @channel.on("close")
                async def on_close() -> None:
                    if is_reliable_control:
                        await self._release_peer_connection(peer_connection)

            @peer_connection.on("connectionstatechange")
            async def on_connectionstatechange() -> None:
                if not is_active():
                    return
                if peer_connection.connectionState == "connected":
                    video_track.set_media_connected(True)
                    self._media_connected.set()
                    self._set_viewer_connected(True)
                elif peer_connection.connectionState == "disconnected":
                    video_track.set_media_connected(False)
                    self._media_connected.clear()
                    self._set_viewer_connected(False)
                    self._cancel_link_press()
                elif peer_connection.connectionState in {"failed", "closed"}:
                    await self._release_peer_connection(peer_connection)

            try:
                await peer_connection.setRemoteDescription(
                    RTCSessionDescription(sdp=sdp, type=offer_type)
                )
                self._auth.check_generation(generation)
                answer = await peer_connection.createAnswer()
                self._auth.check_generation(generation)
                await peer_connection.setLocalDescription(answer)
                self._auth.check_generation(generation)
            except ValueError as error:
                await self._release_peer_connection(
                    peer_connection,
                    detached_video_track=video_track,
                )
                raise web.HTTPBadRequest(reason="Invalid WebRTC offer.") from error
            except BaseException:
                await self._release_peer_connection(
                    peer_connection,
                    detached_video_track=video_track,
                )
                raise

            local_description = peer_connection.localDescription
            if local_description is None:
                await self._release_peer_connection(
                    peer_connection,
                    detached_video_track=video_track,
                )
                raise web.HTTPInternalServerError(
                    reason="WebRTC peer did not create an answer."
                )

            existing_peer = self._peer_connection
            if existing_peer is not None:
                # Only the current owner may refresh this singleton session.
                try:
                    await self._release_peer_connection(existing_peer)
                    self._auth.check_generation(generation)
                except BaseException:
                    await self._release_peer_connection(
                        peer_connection,
                        detached_video_track=video_track,
                    )
                    raise

            self._media_connected.clear()
            video_track.set_media_connected(False)
            self._final_video_track_metrics = None
            self._browser_focus = None
            self._peer_connection = peer_connection
            self._video_track = video_track
            self._client_connected = has_reliable_control
            if peer_connection.connectionState == "connected":
                video_track.set_media_connected(True)
                self._media_connected.set()
                self._set_viewer_connected(True)
            self._control_channel = control_channel
            self._sent_cursor_options = None
            self._cancel_link_press()
            if control_channel is not None and control_channel.readyState == "open":
                self._send_cursor_options()
            query_string = request.rel_url.raw_query_string
            if query_string:
                timestamp_us = self._timestamp_us()
                if timestamp_us is not None:
                    self._append_event(
                        QueryStringUserInputEvent(
                            timestamp=timestamp_us,
                            query_string=query_string,
                        )
                    )
            return web.json_response(
                {"sdp": local_description.sdp, "type": local_description.type}
            )

    def _buffer_browser_message(
        self,
        raw_message: object,
    ) -> None:
        """Validate and append one data-channel message."""
        if not isinstance(raw_message, str):
            raise ValueError("Browser event must be a JSON string.")
        try:
            payload = json.loads(raw_message)
        except json.JSONDecodeError as error:
            raise ValueError("Browser event must contain valid JSON.") from error
        if not isinstance(payload, dict):
            raise ValueError("Browser event must be a JSON object.")

        event_type = payload.get("type")
        timestamp_us = self._timestamp_us()
        if timestamp_us is None:
            return

        focus_context = None
        if "focus_context" in payload:
            context = payload["focus_context"]
            if not isinstance(context, dict):
                raise ValueError("Focus context must be an object.")
            generation = _nonnegative_int(
                context.get("generation"), label="Focus generation"
            )
            focused = context.get("focused")
            if not isinstance(focused, bool):
                raise ValueError("Focus context requires a boolean focused value.")
            previous = self._browser_focus
            if previous is not None:
                if generation < previous[0]:
                    return
                if generation == previous[0] and focused != previous[1]:
                    raise ValueError(
                        "A focus generation cannot change its focused value."
                    )
            if event_type == "focus" and payload.get("focused") is not focused:
                raise ValueError("Focus event and focus context must agree.")
            focus_context = (generation, focused)

        if event_type == "keyboard":
            key = payload.get("key")
            pressed = payload.get("pressed")
            if not isinstance(key, str) or not key:
                raise ValueError("Keyboard event requires a non-empty key.")
            if not isinstance(pressed, bool):
                raise ValueError("Keyboard event requires a boolean pressed value.")
            event = KeyboardUserInputEvent(
                timestamp=timestamp_us,
                key=key,
                state=(
                    KeyboardInputState.PRESSED
                    if pressed
                    else KeyboardInputState.RELEASED
                ),
            )
        elif event_type == "mouse":
            action = payload.get("action")
            if action not in {"move", "button", "wheel"}:
                raise ValueError(
                    "Mouse event action must be 'move', 'button', or 'wheel'."
                )
            x = _finite_number(payload.get("x"), label="Mouse x")
            y = _finite_number(payload.get("y"), label="Mouse y")
            button = payload.get("button", 0)
            pressed = payload.get("pressed", False)
            wheel_x = _finite_number(payload.get("wheel_x", 0.0), label="wheel_x")
            wheel_y = _finite_number(payload.get("wheel_y", 0.0), label="wheel_y")
            if isinstance(button, bool) or not isinstance(button, int) or button < 0:
                raise ValueError("Mouse button must be a non-negative integer.")
            if not isinstance(pressed, bool):
                raise ValueError("Mouse pressed must be a boolean.")
            if action == "button":
                cancelled = payload.get("cancelled", False)
                in_content = payload.get("in_content", True)
                if not isinstance(cancelled, bool) or not isinstance(in_content, bool):
                    raise ValueError("Mouse cancelled and in_content must be booleans.")
                self._apply_browser_focus(focus_context, timestamp_us)
                if button == 0 and self._consume_link_pointer(
                    ("mouse", 0),
                    "cancel" if cancelled else "start" if pressed else "end",
                    x,
                    y,
                    in_content=in_content,
                ):
                    return
            event = MouseUserInputEvent(
                timestamp=timestamp_us,
                action=action,
                x=x,
                y=y,
                button=button,
                pressed=pressed,
                wheel_x=wheel_x,
                wheel_y=wheel_y,
            )
        elif event_type == "focus":
            focused = payload.get("focused")
            if not isinstance(focused, bool):
                raise ValueError("Focus event requires a boolean focused value.")
            if not focused:
                self._cancel_link_press()
            event = FocusUserInputEvent(
                timestamp=timestamp_us,
                focused=focused,
            )
        elif event_type == "touch":
            action = payload.get("action")
            if action not in {"start", "move", "end", "cancel"}:
                raise ValueError(
                    "Touch event action must be 'start', 'move', 'end', or 'cancel'."
                )
            primary = payload.get("primary", False)
            if not isinstance(primary, bool):
                raise ValueError("Touch primary must be a boolean.")
            in_content = payload.get("in_content", True)
            if not isinstance(in_content, bool):
                raise ValueError("Touch in_content must be a boolean.")
            event = TouchUserInputEvent(
                timestamp=timestamp_us,
                action=action,
                touch_id=_nonnegative_int(payload.get("touch_id"), label="touch_id"),
                x=_normalized_coordinate(payload.get("x"), label="Touch x"),
                y=_normalized_coordinate(payload.get("y"), label="Touch y"),
                pressure=_unit_number(
                    payload.get("pressure", 0.0), label="Touch pressure"
                ),
                primary=primary,
            )
            if (action != "start" or primary) and self._consume_link_pointer(
                ("touch", event.touch_id),
                action,
                event.x,
                event.y,
                in_content=in_content,
            ):
                return
        elif event_type == "gamepad":
            buttons = _number_tuple(payload.get("buttons", ()), label="buttons")
            pressed = _bool_tuple(payload.get("pressed", ()), label="pressed")
            if len(buttons) != len(pressed):
                raise ValueError("Gamepad buttons and pressed must have equal length.")
            event = GamepadUserInputEvent(
                timestamp=timestamp_us,
                action=_controller_action(payload),
                index=_nonnegative_int(payload.get("index", 0), label="index"),
                controller_id=_string(
                    payload.get("controller_id", payload.get("id", "")),
                    label="controller_id",
                ),
                mapping=_string(payload.get("mapping", ""), label="mapping"),
                axes=_number_tuple(payload.get("axes", ()), label="axes"),
                buttons=buttons,
                pressed=pressed,
            )
        elif event_type == "game_wheel":
            event = GameWheelUserInputEvent(
                timestamp=timestamp_us,
                action=_controller_action(payload),
                index=_nonnegative_int(payload.get("index", 0), label="index"),
                controller_id=_string(
                    payload.get("controller_id", payload.get("id", "")),
                    label="controller_id",
                ),
                steering=_bounded_number(
                    payload.get("steering", 0.0),
                    label="steering",
                    low=-1.0,
                    high=1.0,
                ),
                throttle=_unit_number(payload.get("throttle", 0.0), label="throttle"),
                brake=_unit_number(payload.get("brake", 0.0), label="brake"),
                clutch=_unit_number(payload.get("clutch", 0.0), label="clutch"),
                buttons=_bool_tuple(payload.get("buttons", ()), label="buttons"),
            )
        elif event_type == "xr_controller":
            handedness = payload.get("handedness", "none")
            if handedness not in {"left", "right", "none"}:
                raise ValueError("XR handedness must be 'left', 'right', or 'none'.")
            buttons = _number_tuple(payload.get("buttons", ()), label="buttons")
            pressed = _bool_tuple(payload.get("pressed", ()), label="pressed")
            if len(buttons) != len(pressed):
                raise ValueError("XR buttons and pressed must have equal length.")
            event = XRControllerUserInputEvent(
                timestamp=timestamp_us,
                action=_controller_action(payload),
                handedness=handedness,
                controller_id=_string(
                    payload.get("controller_id", payload.get("id", "")),
                    label="controller_id",
                ),
                axes=_number_tuple(payload.get("axes", ()), label="axes"),
                buttons=buttons,
                pressed=pressed,
                position=cast(
                    tuple[float, float, float] | None,
                    _fixed_number_tuple(
                        payload.get("position"), label="position", length=3
                    ),
                ),
                orientation=cast(
                    tuple[float, float, float, float] | None,
                    _fixed_number_tuple(
                        payload.get("orientation"), label="orientation", length=4
                    ),
                ),
            )
        elif event_type == "reset":
            self._cancel_link_press()
            event = ResetUserInputEvent(timestamp=timestamp_us)
        elif event_type == "close":
            self._cancel_link_press()
            event = CloseUserInputEvent(timestamp=timestamp_us)
        elif event_type == "file_selector_result":
            token = payload.get("id")
            if not isinstance(token, str) or not token:
                raise ValueError("File selector result requires a non-empty id.")
            try:
                status = SelectedFilesStatus(payload.get("status"))
            except ValueError as error:
                raise ValueError("File selector result status is invalid.") from error
            if status is SelectedFilesStatus.OK:
                raise ValueError(
                    "File selector result must not set status ok; send files "
                    "with POST /api/files."
                )
            policy = self._take_pending_file_request(token)
            if policy is None:
                upload = self._uploading_file_requests.pop(token, None)
                if upload is None:
                    return
                upload.stop()
                policy = upload.policy
            self._emit_selected_files(policy.selector_id, status=status)
            return
        else:
            raise ValueError("Unsupported browser event type.")
        self._apply_browser_focus(focus_context, timestamp_us)
        if focus_context is not None and isinstance(event, FocusUserInputEvent):
            return
        self._append_event(event)

    def _apply_browser_focus(
        self, context: tuple[int, bool] | None, timestamp_us: np.uint64
    ) -> None:
        """Publish a generation's focus before any input that depends on it."""
        previous = self._browser_focus
        if context is None or context == previous:
            return
        self._browser_focus = context
        if previous is not None and previous[1] and context[1]:
            # A faster channel can skip the intervening blur; release old holds.
            self._cancel_link_press()
            self._append_event(
                FocusUserInputEvent(timestamp=timestamp_us, focused=False)
            )
        if not context[1]:
            self._cancel_link_press()
        self._append_event(
            FocusUserInputEvent(timestamp=timestamp_us, focused=context[1])
        )

    def _append_event(self, event: UserInputEvent) -> None:
        """Buffer one validated browser event."""
        callback = self._input_callback
        if callback is None:
            raise RuntimeError("WebRTC input callback is not registered.")
        callback(event)

    def _emit_selected_files(
        self,
        selector_id: str,
        *,
        status: SelectedFilesStatus,
        files: tuple[SelectedFile, ...] = (),
    ) -> None:
        """Report the result of one open file selector to the window."""
        callback = self._file_selector_callback
        if callback is None:
            raise RuntimeError("WebRTC file selector callback is not registered.")
        callback(selector_id, status, files)

    async def _release_peer_connection(
        self,
        peer_connection: RTCPeerConnection,
        *,
        detached_video_track: _VideoTrack | None = None,
    ) -> None:
        """Release one disconnected peer while leaving the server open."""
        is_active = self._peer_connection is peer_connection
        if not is_active and detached_video_track is None:
            return
        failures: list[BaseException] = []
        if is_active:
            # Detach all peer state before notifying consumers: a raising
            # callback must not leave the retired track or focus installed.
            self._peer_connection = None
            self._media_connected.clear()
            self._client_connected = False
            track = self._video_track
            if track is not None:
                track.set_media_connected(False)
            self._control_channel = None
            self._video_track = None
            self._sent_cursor_options = None
            self._browser_focus = None
            for notify in (
                lambda: self._set_viewer_connected(False),
                self._cancel_link_press,
                self._complete_abandoned_file_selectors,
            ):
                try:
                    notify()
                except BaseException as error:
                    failures.append(error)
        else:
            track = detached_video_track
        if track is not None:
            try:
                await track.close()
            except BaseException as error:
                failures.append(error)
            if is_active:
                try:
                    self._final_video_track_metrics = track.metrics_snapshot()
                except BaseException as error:
                    failures.append(error)
        if peer_connection.connectionState != "closed":
            try:
                await peer_connection.close()
            except BaseException as error:
                failures.append(error)
        if failures:
            primary = failures[0]
            for secondary in failures[1:]:
                logger.opt(exception=secondary).warning(
                    "Additional WebRTC peer cleanup failure"
                )
            raise primary

    async def _start_session_if_active(self, track: _VideoTrack) -> None:
        """Reset ``track`` only if it still belongs to the active peer."""
        if self._video_track is track:
            await track.start_session()

    def _timestamp_us(self) -> np.uint64 | None:
        """Return the current server-relative event timestamp."""
        event_origin_ns = self._event_origin_ns
        if event_origin_ns is None:
            return None
        return np.uint64((time.monotonic_ns() - event_origin_ns) // 1_000)

    async def _shutdown(self) -> None:
        """Release async server resources on their owning loop."""
        self._auth.rotate(None)
        failures: list[BaseException] = []
        peer_connection = self._peer_connection
        if peer_connection is not None:
            try:
                await self._release_peer_connection(peer_connection)
            except BaseException as error:
                failures.append(error)
        self._media_connected.clear()
        self._client_connected = False
        track = self._video_track
        self._video_track = None
        if track is not None:
            try:
                await track.close()
            except BaseException as error:
                failures.append(error)
            try:
                self._final_video_track_metrics = track.metrics_snapshot()
            except BaseException as error:
                failures.append(error)
        runner = self._runner
        self._runner = None
        if runner is not None:
            try:
                await runner.cleanup()
            except BaseException as error:
                failures.append(error)
        if failures:
            primary = failures[0]
            for secondary in failures[1:]:
                logger.opt(exception=secondary).warning(
                    "Additional WebRTC cleanup failure"
                )
            raise primary


def _query_int(request: web.Request, key: str) -> int | None:
    """Return the query value at ``key`` as an integer, or ``None``."""
    try:
        return int(request.query[key])
    except (KeyError, ValueError):
        return None


def _same_stream_format(first: SessionDesc, second: SessionDesc) -> bool:
    """Return whether two sessions can share one negotiated video track."""
    return (
        first.output_layout == second.output_layout
        and first.frames_per_second_for_ui == second.frames_per_second_for_ui
        and first.frames_per_second_for_step == second.frames_per_second_for_step
        and first.video_width == second.video_width
        and first.video_height == second.video_height
    )


def _finite_number(value: object, *, label: str) -> float:
    """Return a finite browser-input number."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be numeric.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite.")
    return result


def _normalized_coordinate(value: object, *, label: str) -> float:
    """Return a normalized browser pointer coordinate."""
    result = _finite_number(value, label=label)
    if result < 0.0 or result > 1.0:
        raise ValueError(f"{label} must be between 0 and 1.")
    return result


def _bounded_number(value: object, *, label: str, low: float, high: float) -> float:
    """Return a finite browser-input number within an inclusive range."""
    result = _finite_number(value, label=label)
    if result < low or result > high:
        raise ValueError(f"{label} must be between {low} and {high}.")
    return result


def _unit_number(value: object, *, label: str) -> float:
    """Return a browser-input number in ``[0, 1]``."""
    return _bounded_number(value, label=label, low=0.0, high=1.0)


def _nonnegative_int(value: object, *, label: str) -> int:
    """Return a non-negative browser-input integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer.")
    return value


def _string(value: object, *, label: str) -> str:
    """Return a browser-input string."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string.")
    return value


def _number_tuple(value: object, *, label: str) -> tuple[float, ...]:
    """Return a tuple of finite browser-input numbers."""
    if not isinstance(value, list | tuple):
        raise ValueError(f"{label} must be an array.")
    return tuple(
        _finite_number(item, label=f"{label}[{index}]")
        for index, item in enumerate(value)
    )


def _bool_tuple(value: object, *, label: str) -> tuple[bool, ...]:
    """Return a tuple of browser-input booleans."""
    if not isinstance(value, list | tuple) or not all(
        isinstance(item, bool) for item in value
    ):
        raise ValueError(f"{label} must be a boolean array.")
    return cast(tuple[bool, ...], tuple(value))


def _fixed_number_tuple(
    value: object, *, label: str, length: int
) -> tuple[float, ...] | None:
    """Return an optional fixed-length tuple of finite numbers."""
    if value is None:
        return None
    result = _number_tuple(value, label=label)
    if len(result) != length:
        raise ValueError(f"{label} must contain exactly {length} values.")
    return result


def _controller_action(
    payload: dict[str, object],
) -> Literal["connected", "disconnected", "state"]:
    """Return a validated controller lifecycle action."""
    action = payload.get("action", "state")
    if action not in {"connected", "disconnected", "state"}:
        raise ValueError(
            "Controller action must be 'connected', 'disconnected', or 'state'."
        )
    return cast(Literal["connected", "disconnected", "state"], action)


def _validated_result_frames(
    result: StepResult,
    session_desc: SessionDesc,
    presentation_size: tuple[int, int],
) -> torch.Tensor:
    """Return validated time-major frames without materializing them on the host."""
    # This path may inspect metadata and create views only. The transfer-stream
    # read orders the result before any CUDA operation consumes those views.
    output = result.read_output(sync_with_event=False).detach()
    if result.output_layout == VideoTensorLayout.tchw:
        frames = output
    elif result.output_layout == VideoTensorLayout.btchw:
        if output.ndim != 5 or output.shape[0] != 1:
            raise ValueError("btchw WebRTC output requires a batch size of one.")
        frames = output[0]
    elif result.output_layout == VideoTensorLayout.bcthw:
        if output.ndim != 5 or output.shape[0] != 1:
            raise ValueError("bcthw WebRTC output requires a batch size of one.")
        frames = output[0].permute(1, 0, 2, 3)
    elif result.output_layout == VideoTensorLayout.bvtchw:
        if output.ndim != 6 or output.shape[:2] != (1, 1):
            raise ValueError(
                "bvtchw WebRTC output requires one batch and one video view."
            )
        frames = output[0, 0]
    else:
        raise ValueError(f"Unsupported WebRTC output layout: {result.output_layout}.")

    if frames.ndim != 4:
        raise ValueError("WebRTC output must resolve to a tchw tensor.")
    if frames.shape[0] != result.frame_count:
        raise ValueError("StepResult.frame_count does not match its output tensor.")
    if frames.shape[1] not in (1, 3):
        raise ValueError("WebRTC output must have one or three color channels.")

    if result.output_layout != session_desc.output_layout:
        raise ValueError("StepResult.output_layout does not match SessionDesc.")

    return frames


def _rgb_uint8_thwc(frames: torch.Tensor) -> torch.Tensor:
    """Convert validated frames to contiguous ``[T, H, W, C]`` uint8 storage."""

    if frames.shape[1] == 1:
        frames = frames.repeat(1, 3, 1, 1)
    if frames.is_floating_point():
        frames = ((frames.to(torch.float32).clamp(-1.0, 1.0) + 1.0) * 127.5).round()
    frames = frames.clamp(0, 255).to(torch.uint8)
    return frames.permute(0, 2, 3, 1).contiguous()


def _resize_video_frame(
    frame: torch.Tensor,
    window_size: tuple[int, int],
) -> torch.Tensor:
    """Resample one CHW frame on its current device."""
    width, height = window_size
    if frame.shape[1:] == (height, width):
        return frame
    source_is_floating_point = frame.is_floating_point()
    resized = F.interpolate(
        frame.unsqueeze(0) if source_is_floating_point else frame[None].float(),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    if source_is_floating_point:
        return resized
    return resized.round().to(frame.dtype)


def _prepare_cpu_video_frame(frame: torch.Tensor) -> VideoFrame:
    """Materialize one CPU tensor as independently owned RGB pixels."""
    rgb_frame = _rgb_uint8_thwc(frame.unsqueeze(0))[0]
    return VideoFrame.from_ndarray(np.asarray(rgb_frame.numpy()), format="rgb24")


def _materialize_cuda_video_frame(
    source: torch.Tensor,
    *,
    transfer_stream: torch.cuda.Stream,
    buffer: _PinnedRGBFrameBuffer,
) -> VideoFrame:
    """Synchronously convert and copy one CUDA frame into an owned AV frame."""
    if not source.is_cuda:
        raise ValueError("CUDA RGB materialization requires a CUDA tensor.")
    device = resolve_cuda_device(source.device)
    if resolve_cuda_device(transfer_stream.device) != device:
        raise ValueError("CUDA RGB source and transfer stream must match.")
    _, height, width = source.shape
    host_frame = buffer.get((height, width, 3))
    copy_enqueued = False
    try:
        with torch.cuda.device(device), torch.cuda.stream(transfer_stream):
            rgb = _rgb_uint8_thwc(source.unsqueeze(0))
            host_frame.copy_(rgb[0], non_blocking=True)
            copy_enqueued = True
            ready_event = torch.cuda.Event()
            ready_event.record(transfer_stream)
        ready_event.synchronize()
        return VideoFrame.from_ndarray(
            np.asarray(host_frame.numpy()),
            format="rgb24",
        )
    except BaseException:
        if copy_enqueued:
            try:
                transfer_stream.synchronize()
            except BaseException:
                logger.exception(
                    "Failed to drain a WebRTC transfer after materialization "
                    "failed; retiring its pinned frame."
                )
                buffer.retire()
        raise
