"""Dispatch matched outbound SIP calls to either the AMD v1 or AMD v2 worker.

Usage:
    uv run --directory simple-ones/amd-v1-vs-v2/v2 python ../make_call.py v1 +15551234567
    uv run --directory simple-ones/amd-v1-vs-v2/v2 python ../make_call.py v2 +15551234567
    uv run --directory simple-ones/amd-v1-vs-v2/v2 python ../make_call.py v2 +15551234567 --voicemail-mode hangup
    uv run --directory simple-ones/amd-v1-vs-v2/v2 python ../make_call.py v2 +15551234567 --opening-text "Hi, this is Alex from Acme Dental."
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import uuid
from pathlib import Path

from dotenv import load_dotenv
from livekit import api

load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env")

logger = logging.getLogger("amd-make-call")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

AGENT_NAMES = {
    "v1": "amd-v1-outbound",
    "v2": "amd-v2-outbound",
}


async def dispatch_call(
    version: str,
    phone_number: str,
    *,
    voicemail_mode: str,
    opening_text: str | None,
) -> None:
    agent_name = AGENT_NAMES[version]
    room_name = f"amd-{version}-{uuid.uuid4().hex[:8]}"

    payload: dict[str, str] = {"phone_number": phone_number}
    if version == "v2":
        payload["voicemail_mode"] = voicemail_mode
        if opening_text:
            payload["opening_text"] = opening_text

    lkapi = api.LiveKitAPI()
    try:
        logger.info(
            "dispatching version=%s agent=%s room=%s phone=%s metadata=%s",
            version,
            agent_name,
            room_name,
            phone_number,
            json.dumps(payload),
        )
        dispatch = await lkapi.agent_dispatch.create_dispatch(
            api.CreateAgentDispatchRequest(
                agent_name=agent_name,
                room=room_name,
                metadata=json.dumps(payload),
            )
        )
        logger.info(
            "dispatch created id=%s | room=%s — watch the %s worker terminal & LiveKit Cloud Agent Console",
            dispatch.id,
            room_name,
            version,
        )
    finally:
        await lkapi.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dispatch an outbound SIP call to the AMD v1 or AMD v2 worker."
    )
    parser.add_argument(
        "version",
        choices=("v1", "v2"),
        help="Target AMD worker version to dispatch.",
    )
    parser.add_argument(
        "phone_number",
        help="E.164 destination phone number, e.g. +15551234567",
    )
    parser.add_argument(
        "--voicemail-mode",
        choices=("auto", "hangup"),
        default="auto",
        help="AMD v2 only: 'auto' leaves a message + waits for post-VM menu; 'hangup' sets voicemail_instructions=None.",
    )
    parser.add_argument(
        "--opening-text",
        default=None,
        help="AMD v2 only: fixed opening phrase spoken as soon as the call is answered.",
    )
    args = parser.parse_args()
    asyncio.run(
        dispatch_call(
            args.version,
            args.phone_number,
            voicemail_mode=args.voicemail_mode,
            opening_text=args.opening_text,
        )
    )


if __name__ == "__main__":
    main()
