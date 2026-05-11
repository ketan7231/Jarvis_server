"""
device_service.py — J.A.R.V.I.S Device Management Service

Manages registered devices, command queues, and response tracking.
Thread-safe, in-memory store (swap out for Redis for production scaling).
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("J.A.R.V.I.S.device_service")

COMMAND_TTL_SECONDS      = 300   # Commands expire after 5 min if not fetched
DEVICE_TIMEOUT_SECONDS   = 90    # Device considered offline if no heartbeat for 90s
MAX_QUEUE_PER_DEVICE     = 50    # Hard cap on queued commands per device
LONG_POLL_TIMEOUT        = 28.0  # Seconds to wait in long-poll before returning empty


# ─────────────────────────────── Data Models ───────────────────────────────

@dataclass
class RegisteredDevice:
    device_id:    str
    device_type:  str
    capabilities: List[str]
    registered_at: float = field(default_factory=time.time)
    last_seen:     float = field(default_factory=time.time)
    ip_address:    Optional[str] = None

    @property
    def is_online(self) -> bool:
        return (time.time() - self.last_seen) < DEVICE_TIMEOUT_SECONDS

    def to_dict(self) -> Dict:
        return {
            "device_id":    self.device_id,
            "device_type":  self.device_type,
            "capabilities": self.capabilities,
            "registered_at": self.registered_at,
            "last_seen":    self.last_seen,
            "online":       self.is_online,
            "ip_address":   self.ip_address,
        }


@dataclass
class PendingCommand:
    command_id:  str
    device_id:   str
    action:      str
    params:      Dict[str, Any]
    created_at:  float = field(default_factory=time.time)
    source:      str = "api"   # "api" | "ai_brain" | "scheduler"

    @property
    def is_expired(self) -> bool:
        return (time.time() - self.created_at) > COMMAND_TTL_SECONDS

    def to_dict(self) -> Dict:
        return {
            "command_id": self.command_id,
            "device_id":  self.device_id,
            "action":     self.action,
            "params":     self.params,
            "created_at": self.created_at,
            "source":     self.source,
        }


@dataclass
class CommandResponse:
    command_id:    str
    device_id:     str
    status:        str          # "success" | "error" | "partial"
    data:          Any
    error_message: Optional[str]
    received_at:   float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            "command_id":    self.command_id,
            "device_id":     self.device_id,
            "status":        self.status,
            "data":          self.data,
            "error_message": self.error_message,
            "received_at":   self.received_at,
        }


# ──────────────────────────── Device Service ────────────────────────────────

class DeviceService:
    """
    Central registry for all connected laptop/device agents.

    Thread safety: All mutations go through asyncio — call only from
    async context (FastAPI request handlers / background tasks).
    """

    def __init__(self):
        # device_id → RegisteredDevice
        self._devices: Dict[str, RegisteredDevice] = {}

        # device_id → asyncio.Queue[PendingCommand]
        self._command_queues: Dict[str, asyncio.Queue] = {}

        # command_id → CommandResponse
        self._responses: Dict[str, CommandResponse] = {}

        # command_id → asyncio.Event  (set when response arrives)
        self._response_events: Dict[str, asyncio.Event] = {}

        logger.info("[DeviceService] Initialized")

    # ─────────── Registration ───────────

    def register_device(
        self,
        device_id:    str,
        device_type:  str,
        capabilities: List[str],
        ip_address:   Optional[str] = None,
    ) -> RegisteredDevice:
        """Register or refresh a device. Idempotent — safe to call on reconnect."""
        existing = self._devices.get(device_id)

        if existing:
            existing.last_seen    = time.time()
            existing.capabilities = capabilities
            existing.device_type  = device_type
            if ip_address:
                existing.ip_address = ip_address
            logger.info("[DeviceService] Re-registered device: %s", device_id)
            return existing

        device = RegisteredDevice(
            device_id=device_id,
            device_type=device_type,
            capabilities=capabilities,
            ip_address=ip_address,
        )
        self._devices[device_id] = device
        self._command_queues[device_id] = asyncio.Queue(maxsize=MAX_QUEUE_PER_DEVICE)
        logger.info(
            "[DeviceService] New device registered: %s | type=%s | caps=%s",
            device_id, device_type, capabilities,
        )
        return device

    def heartbeat(self, device_id: str) -> bool:
        """Update last-seen timestamp. Returns False if device is unknown."""
        device = self._devices.get(device_id)
        if not device:
            return False
        device.last_seen = time.time()
        return True

    def get_device(self, device_id: str) -> Optional[RegisteredDevice]:
        return self._devices.get(device_id)

    def list_devices(self) -> List[Dict]:
        return [d.to_dict() for d in self._devices.values()]

    # ─────────── Command Dispatch ───────────

    async def enqueue_command(
        self,
        device_id: str,
        action:    str,
        params:    Dict[str, Any],
        source:    str = "api",
    ) -> Optional[PendingCommand]:
        """
        Push a command onto the device's queue.
        Returns the PendingCommand (with its command_id) so callers can
        optionally await the response via wait_for_response().
        """
        device = self._devices.get(device_id)
        if not device:
            logger.warning("[DeviceService] enqueue_command: unknown device %s", device_id)
            return None

        q = self._command_queues.get(device_id)
        if not q:
            return None

        cmd = PendingCommand(
            command_id=str(uuid.uuid4()),
            device_id=device_id,
            action=action,
            params=params,
            source=source,
        )

        # Pre-create response event so callers can await before the response arrives
        self._response_events[cmd.command_id] = asyncio.Event()

        try:
            q.put_nowait(cmd)
        except asyncio.QueueFull:
            logger.warning("[DeviceService] Queue full for device %s — dropping command", device_id)
            self._response_events.pop(cmd.command_id, None)
            return None

        logger.info(
            "[DeviceService] Queued command %s → device=%s action=%s",
            cmd.command_id[:8], device_id, action,
        )
        return cmd

    async def fetch_next_command(self, device_id: str) -> Optional[PendingCommand]:
        """
        Long-poll: waits up to LONG_POLL_TIMEOUT seconds for a command.
        Returns None on timeout or unknown device.

        Expired commands are silently discarded and the wait continues.
        """
        device = self._devices.get(device_id)
        if not device:
            return None

        # Update heartbeat on every poll — proves device is alive
        device.last_seen = time.time()

        q = self._command_queues.get(device_id)
        if not q:
            return None

        deadline = time.monotonic() + LONG_POLL_TIMEOUT

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None          # Timeout — client should re-poll immediately

            try:
                cmd: PendingCommand = await asyncio.wait_for(q.get(), timeout=remaining)
            except asyncio.TimeoutError:
                return None

            if cmd.is_expired:
                logger.debug("[DeviceService] Dropped expired command %s", cmd.command_id[:8])
                continue            # Discard and keep waiting

            return cmd

    # ─────────── Response Handling ───────────

    def record_response(
        self,
        command_id:    str,
        device_id:     str,
        status:        str,
        data:          Any,
        error_message: Optional[str] = None,
    ) -> CommandResponse:
        """Store a command response and signal any waiters."""
        resp = CommandResponse(
            command_id=command_id,
            device_id=device_id,
            status=status,
            data=data,
            error_message=error_message,
        )
        self._responses[command_id] = resp

        # Signal any caller waiting on this command
        event = self._response_events.get(command_id)
        if event:
            event.set()

        logger.info(
            "[DeviceService] Response received | cmd=%s device=%s status=%s",
            command_id[:8], device_id, status,
        )
        return resp

    async def wait_for_response(
        self,
        command_id: str,
        timeout:    float = 60.0,
    ) -> Optional[CommandResponse]:
        """
        Async-wait for a device to respond to a specific command.
        Returns None on timeout.
        """
        event = self._response_events.get(command_id)
        if not event:
            return self._responses.get(command_id)  # Already arrived

        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

        return self._responses.get(command_id)

    def get_response(self, command_id: str) -> Optional[CommandResponse]:
        return self._responses.get(command_id)


# Singleton — imported by the router
device_service = DeviceService()
