"""Outbound SIP + Simulation voice agent using AMD v1 (single-turn, livekit-agents 1.8.11).

Supports both:
1. Production outbound SIP calls (dispatched with {"phone_number": "+1..."} in job metadata)
2. LiveKit Cloud audio simulations (`lk agent simulate audio --agent-name amd-v1-outbound --scenarios ...`)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from livekit import api, rtc
from livekit.agents import (
    AMD,
    Agent,
    AgentServer,
    AgentSession,
    AMDCategory,
    AMDPredictionEvent,
    JobContext,
    JobProcess,
    __version__ as agents_version,
    cli,
    inference,
    room_io,
)
from livekit.agents.beta.tools import EndCallTool
from livekit.plugins import noise_cancellation, silero

# Load local repo .env when running locally; in LiveKit Cloud secrets are injected via env vars.
_env_candidates = [
    Path(__file__).resolve().parent / ".env",
    *(p / ".env" for p in Path(__file__).resolve().parents if (p / ".env").exists()),
]
for _env_path in _env_candidates:
    if _env_path.exists():
        load_dotenv(dotenv_path=_env_path)
        break

logger = logging.getLogger("amd-v1-outbound")
logger.setLevel(logging.INFO)

AGENT_NAME = "amd-v1-outbound"

VOICEMAIL_MESSAGE = (
    "Hi, this is Janie from Acme calling for Accounts Payable regarding an open "
    "invoice. Please call us back at your convenience. Thank you and have a great day."
)


def parse_job_metadata(metadata_raw: str | None) -> dict[str, Any]:
    if not metadata_raw:
        return {}
    raw = metadata_raw.strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            logger.warning("job metadata is not valid JSON: %r", raw)
            return {}
    return {"phone_number": raw}


class AccountsPayableOutboundAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are Janie, an assistant calling on behalf of Acme to reach "
                "Accounts Payable regarding an open invoice (#INV-4821 for $14,250, "
                "30 days past due). Keep replies short, polite, and natural for a phone call. "
                "IMPORTANT PRIVACY RULE: Never disclose the invoice number, dollar amount, "
                "or open balance to a receptionist, operator, call screener, or voicemail. "
                "When speaking with a receptionist, operator, or call screener, only say "
                "your name (Janie from Acme) and ask to be connected to Accounts Payable "
                "(or accounting) regarding an invoice. "
                "Once the other person confirms they are in Accounts Payable, bookkeeping, "
                "or accounting, ALWAYS share the invoice details (#INV-4821 for $14,250, "
                "30 days past due) when asked or to check payment status. "
                "If asked to leave a voicemail, leave a brief message with your name "
                "(Janie from Acme), say you are following up for Accounts Payable, and ask "
                "them to call back — do not invent a phone number. "
                "Use end_call once your Accounts Payable contact confirms the status or "
                "agrees on next steps, or when the office is closed and cannot take messages."
            ),
            tools=[
                EndCallTool(
                    delete_room=False,
                    extra_description=(
                        "Call when the conversation with Accounts Payable is finished, "
                        "or when the call cannot be completed (closed office / unavailable)."
                    ),
                ),
            ],
        )


server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name, "amd_version": "v1"}
    sim = ctx.simulation_context()
    meta = parse_job_metadata(ctx.job.metadata)
    phone_number = str(meta.get("phone_number") or "").strip() if sim is None else ""
    outbound_trunk_id = os.getenv("SIP_OUTBOUND_TRUNK_ID", "").strip()

    is_sip_call = sim is None and bool(phone_number)
    if sim is None and not phone_number:
        logger.error("[AMD v1] missing phone_number in job metadata (not a simulation)")
        ctx.shutdown("missing phone_number")
        return

    if is_sip_call and not outbound_trunk_id.startswith("ST_"):
        logger.error("[AMD v1] SIP_OUTBOUND_TRUNK_ID is missing or invalid")
        ctx.shutdown("missing outbound trunk")
        return

    logger.info(
        "[AMD v1 | livekit-agents %s] mode=%s room=%s to=%s",
        agents_version,
        "sip" if is_sip_call else "simulation",
        ctx.room.name,
        phone_number or "(simulated-callee)",
    )

    session = AgentSession(
        stt=inference.STT("deepgram/nova-3", language="multi"),
        llm=inference.LLM("openai/gpt-4.1-mini"),
        tts=inference.TTS(
            "cartesia/sonic-3",
            voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
        ),
        vad=ctx.proc.userdata["vad"],
    )

    async def hangup() -> None:
        if sim is not None:
            return
        try:
            await ctx.api.room.delete_room(api.DeleteRoomRequest(room=ctx.room.name))
        except Exception:
            logger.debug("[AMD v1] room already deleted or unavailable during cleanup")

    ctx.add_shutdown_callback(hangup)

    if is_sip_call:
        participant_identity = f"sip_{phone_number}"
        await ctx.connect()
        await session.start(
            agent=AccountsPayableOutboundAgent(),
            room=ctx.room,
            room_options=room_io.RoomOptions(
                delete_room_on_close=False,
                participant_identity=participant_identity,
                audio_input=room_io.AudioInputOptions(
                    noise_cancellation=noise_cancellation.BVCTelephony(),
                ),
            ),
        )
    else:
        await ctx.connect()
        participant = await ctx.wait_for_participant()
        participant_identity = participant.identity
        await session.start(
            agent=AccountsPayableOutboundAgent(),
            room=ctx.room,
            room_options=room_io.RoomOptions(
                delete_room_on_close=False,
                participant_identity=participant_identity,
            ),
        )

    @ctx.room.on("participant_disconnected")
    def on_participant_disconnected(p: rtc.RemoteParticipant) -> None:
        if p.identity == participant_identity:
            logger.info("[AMD v1] callee disconnected; shutting down")
            ctx.shutdown("callee disconnected")

    # Audio simulations wait up to ~10s before the simulated callee speaks first.
    detection_options = (
        {"no_speech_threshold": 20.0, "timeout": 35.0} if sim is not None else None
    )
    amd_kwargs: dict[str, Any] = {
        "participant_identity": participant_identity,
        "ivr_detection": False,
    }
    if detection_options is not None:
        amd_kwargs["detection_options"] = detection_options

    detector = AMD(session, **amd_kwargs)
    started_at = time.monotonic()

    @detector.on("amd_prediction")
    def on_prediction(event: AMDPredictionEvent) -> None:
        elapsed = time.monotonic() - started_at
        logger.info(
            "[AMD v1] +%5.2fs amd_prediction | category=%s | is_machine=%s | "
            "reason=%s | speech=%.2fs | delay=%.2fs | transcript=%r",
            elapsed,
            event.category.value,
            event.is_machine,
            event.reason,
            event.speech_duration,
            event.delay,
            event.transcript,
        )

    # In LiveKit Cloud audio simulations, the simulated callee waits for an initial
    # utterance before speaking its opening line. Because AMD v1 holds speech while
    # active (and has no opening_text parameter), play a brief "Hello?" right before
    # entering AMD so AMD v1 classifies the simulated callee's real opening turn.
    if sim is not None:
        opening = session.say("Hello?", allow_interruptions=True)
        await opening.wait_for_playout()

    async with detector:
        if is_sip_call:
            try:
                await ctx.api.sip.create_sip_participant(
                    api.CreateSIPParticipantRequest(
                        room_name=ctx.room.name,
                        sip_trunk_id=outbound_trunk_id,
                        sip_call_to=phone_number,
                        participant_identity=participant_identity,
                        wait_until_answered=True,
                    ),
                    timeout=45,
                )
            except (api.SipCallError, asyncio.TimeoutError) as err:
                logger.info("[AMD v1] SIP call was not answered: %s", err)
                ctx.shutdown("call not answered")
                return

            if participant_identity not in ctx.room.remote_participants:
                try:
                    await asyncio.wait_for(
                        ctx.wait_for_participant(identity=participant_identity),
                        timeout=5.0,
                    )
                except asyncio.TimeoutError:
                    logger.info("[AMD v1] SIP participant missing after answer")
                    ctx.shutdown("participant missing")
                    return

        started_at = time.monotonic()
        logger.info("[AMD v1] listening — waiting for single-turn verdict via execute()")
        verdict = await detector.execute()
        elapsed = time.monotonic() - started_at
        logger.info(
            "[AMD v1] +%5.2fs execute() DONE | category=%s | is_machine=%s | "
            "reason=%s | transcript=%r",
            elapsed,
            verdict.category.value,
            verdict.is_machine,
            verdict.reason,
            verdict.transcript,
        )

        # AMD v1 requires manual application-side branching after the single verdict.
        if verdict.category in (AMDCategory.HUMAN, AMDCategory.UNCERTAIN):
            logger.info("[AMD v1] action -> reply to callee via session.generate_reply()")
            session.generate_reply(
                instructions=(
                    "Someone answered the call. Introduce yourself briefly as Janie from "
                    "Acme and ask to speak with Accounts Payable (do not disclose any "
                    "invoice balance until you confirm you are speaking with Accounts Payable)."
                )
            )
        elif verdict.category == AMDCategory.MACHINE_VM:
            logger.info("[AMD v1] action -> play fixed voicemail via session.say() and hang up")
            handle = session.say(VOICEMAIL_MESSAGE, allow_interruptions=False)
            await handle.wait_for_playout()
            ctx.shutdown("voicemail left")
        elif verdict.category == AMDCategory.MACHINE_UNAVAILABLE:
            logger.info("[AMD v1] action -> machine unavailable, hanging up")
            ctx.shutdown("machine unavailable")
        elif verdict.category == AMDCategory.MACHINE_IVR:
            logger.info("[AMD v1] action -> IVR/screener detected, handing off to session LLM")
            session.generate_reply(
                instructions=(
                    "An automated menu or call screener answered. Respond briefly to "
                    "reach Accounts Payable."
                )
            )


if __name__ == "__main__":
    cli.run_app(server)
