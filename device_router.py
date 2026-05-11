"""
device_router.py — J.A.R.V.I.S Device Management API Router

Exposes the endpoints that the Laptop Agent connects to.
Mount this router in app/main.py with:

    from app.routers.device_router import router as device_router
    app.include_router(device_router)
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request, Query
from pydantic import BaseModel, Field

from app.services.device_service import device_service

logger = logging.getLogger("J.A.R.V.I.S.device_router")

router = APIRouter(prefix="/devices", tags=["Device Management"])


# ────────────────────────── Pydantic Models ──────────────────────────────────

class DeviceRegisterRequest(BaseModel):
    device_id:    str = Field(..., min_length=1, max_length=64)
    device_type:  str = Field(..., min_length=1, max_length=64)
    capabilities: List[str] = Field(default_factory=list)


class DeviceRegisterResponse(BaseModel):
    status:    str
    device_id: str
    message:   str


class SendCommandRequest(BaseModel):
    """Body for POST /devices/command/{device_id}"""
    action: str = Field(..., min_length=1, max_length=128)
    params: Dict[str, Any] = Field(default_factory=dict)
    wait_for_response: bool = Field(
        default=False,
        description="If true, the request blocks until the device replies (max 60s)"
    )


class SendCommandResponse(BaseModel):
    command_id: str
    status:     str
    device_id:  str
    response:   Optional[Dict] = None


class DeviceResponseRequest(BaseModel):
    """Body the laptop agent POSTs back after executing a command."""
    command_id:    str
    device_id:     str
    status:        str = Field(..., pattern="^(success|error|partial)$")
    data:          Any = None
    error_message: Optional[str] = None


class HeartbeatRequest(BaseModel):
    device_id: str


# ────────────────────────── Endpoints ────────────────────────────────────────

@router.post("/register", response_model=DeviceRegisterResponse)
async def register_device(body: DeviceRegisterRequest, request: Request):
    """
    Called by the laptop agent on startup.
    Idempotent — safe to call on every reconnect.
    """
    ip = request.client.host if request.client else None
    device = device_service.register_device(
        device_id=body.device_id,
        device_type=body.device_type,
        capabilities=body.capabilities,
        ip_address=ip,
    )
    return DeviceRegisterResponse(
        status="registered",
        device_id=device.device_id,
        message=f"Device '{device.device_id}' registered successfully.",
    )


@router.get("/list")
async def list_devices():
    """Returns all known devices with online/offline status."""
    return {"devices": device_service.list_devices()}


@router.get("/{device_id}")
async def get_device(device_id: str):
    device = device_service.get_device(device_id)
    if not device:
        raise HTTPException(status_code=404, detail=f"Device '{device_id}' not found")
    return device.to_dict()


@router.post("/heartbeat")
async def heartbeat(body: HeartbeatRequest):
    """Lightweight keep-alive ping from the laptop agent."""
    ok = device_service.heartbeat(body.device_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Unknown device")
    return {"status": "ok", "device_id": body.device_id}


@router.get("/poll/{device_id}")
async def poll_command(device_id: str):
    """
    Long-polling endpoint for the laptop agent.

    The agent calls this in a loop. The request blocks (up to ~28s) until
    a command is available, then returns it. The agent processes the command
    and POSTs the result to /devices/response.

    Returns 204 No Content when the poll times out (no pending command).
    """
    device = device_service.get_device(device_id)
    if not device:
        raise HTTPException(status_code=404, detail=f"Unknown device: {device_id}")

    cmd = await device_service.fetch_next_command(device_id)

    if cmd is None:
        # No command arrived before timeout — tell agent to re-poll
        from fastapi.responses import Response
        return Response(status_code=204)

    return cmd.to_dict()


@router.post("/command/{device_id}", response_model=SendCommandResponse)
async def send_command_to_device(device_id: str, body: SendCommandRequest):
    """
    Send a command to a registered device.

    Set wait_for_response=true to block until the device replies (max 60s).
    This enables synchronous request/response from the web UI or phone app.

    Example body:
        {"action": "shutdown"}
        {"action": "set_brightness", "value": 50}
        {"action": "open_app", "app": "chrome"}
    """
    device = device_service.get_device(device_id)
    if not device:
        raise HTTPException(status_code=404, detail=f"Unknown device: {device_id}")

    if not device.is_online:
        raise HTTPException(status_code=503, detail=f"Device '{device_id}' appears offline")

    cmd = await device_service.enqueue_command(
        device_id=device_id,
        action=body.action,
        params=body.params,
        source="api",
    )

    if cmd is None:
        raise HTTPException(status_code=503, detail="Command queue full or device unavailable")

    # Optionally wait for response
    if body.wait_for_response:
        resp = await device_service.wait_for_response(cmd.command_id, timeout=60.0)
        if resp:
            return SendCommandResponse(
                command_id=cmd.command_id,
                status="completed",
                device_id=device_id,
                response=resp.to_dict(),
            )
        else:
            return SendCommandResponse(
                command_id=cmd.command_id,
                status="timeout",
                device_id=device_id,
                response=None,
            )

    return SendCommandResponse(
        command_id=cmd.command_id,
        status="queued",
        device_id=device_id,
    )


@router.post("/response")
async def receive_device_response(body: DeviceResponseRequest):
    """
    The laptop agent calls this after executing a command to report the result.
    """
    resp = device_service.record_response(
        command_id=body.command_id,
        device_id=body.device_id,
        status=body.status,
        data=body.data,
        error_message=body.error_message,
    )
    return {"status": "received", "command_id": resp.command_id}


@router.get("/response/{command_id}")
async def get_command_response(command_id: str):
    """
    Retrieve a stored command response by ID (non-blocking).
    Returns 404 if the response hasn't arrived yet.
    """
    resp = device_service.get_response(command_id)
    if not resp:
        raise HTTPException(status_code=404, detail="Response not yet available")
    return resp.to_dict()


@router.get("/response/{command_id}/wait")
async def wait_for_command_response(
    command_id: str,
    timeout: float = Query(default=60.0, ge=1.0, le=120.0),
):
    """Wait (long-poll) for a specific command's response."""
    resp = await device_service.wait_for_response(command_id, timeout=timeout)
    if not resp:
        raise HTTPException(status_code=408, detail="Timed out waiting for device response")
    return resp.to_dict()
