"""Outbound SIP + Simulation voice agent using AMD v2 (multi-turn, livekit-agents 1.9.0).

Supports both:
1. Production outbound SIP calls (dispatched with {"phone_number": "+1..."} in job metadata)
2. LiveKit Cloud audio simulations (`lk agent simulate audio --agent-name amd-v2-outbound --scenarios ...`)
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
    NOT_GIVEN,
    Agent,
    AgentServer,
    AgentSession,
    AMDCategory,
    AMDCompletedEvent,
    AMDMenuObservedEvent,
    AMDPredictionEvent,
    AMDReason,
    JobContext,
    JobProcess,
    __version__ as agents_version,
    cli,
    inference,
    room_io,
)
from livekit.agents.beta.tools import EndCallTool
from livekit.plugins import ai_coustics, silero

# Load local repo .env when running locally; in LiveKit Cloud secrets are injected via env vars.
_env_candidates = [
    Path(__file__).resolve().parent / ".env",
    *(p / ".env" for p in Path(__file__).resolve().parents if (p / ".env").exists()),
]
for _env_path in _env_candidates:
    if _env_path.exists():
        load_dotenv(dotenv_path=_env_path)
        break

logger = logging.getLogger("amd-v2-outbound")
logger.setLevel(logging.INFO)

PREPARED_OPENING = (
    "Hi, this is Janie from Acme calling for Accounts Payable regarding an invoice. "
    "Could you please connect me with Accounts Payable?"
)

HUMAN_INSTRUCTIONS = (
    "Call state: a human has answered. Speak the prepared opening naturally and concisely: "
    f'"{PREPARED_OPENING}" '
    "If they already confirmed they are in Accounts Payable, introduce yourself as Janie from "
    "Acme and ask about invoice #INV-4821 ($14,250, 30 days past due). Otherwise do NOT "
    "disclose the invoice number or dollar balance until Accounts Payable confirms."
)

IVR_INSTRUCTIONS = (
    "Call state: an automated phone menu. Go quiet until the menu prompt finishes, then work "
    "the menu to reach Accounts Payable (or Main Office / Operator if Accounts Payable is not "
    "listed). ONLY call send_dtmf_events when the prompt explicitly offers a keypad digit to "
    "press; if the prompt asks you to say a department name, respond verbally with that "
    "department name and do NOT call send_dtmf_events. Do not invent a menu option. After "
    "acting, stay quiet and wait for the next prompt."
)

VOICEMAIL_INSTRUCTIONS = (
    "Call state: voicemail. Leave one concise, self-contained callback message: identify "
    "yourself as Janie from Acme calling for Accounts Payable regarding an invoice, and ask "
    "them to call back. Do NOT disclose the invoice number or dollar balance, do NOT invent a "
    "phone number, and do NOT call end_call."
)

AGENT_NAME = "amd-v2-outbound"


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
                "After leaving a voicemail, wait for any follow-up prompts. "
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
    ctx.log_context_fields = {"room": ctx.room.name, "amd_version": "v2"}
    sim = ctx.simulation_context()
    meta = parse_job_metadata(ctx.job.metadata)

    phone_number = str(meta.get("phone_number") or "").strip() if sim is None else ""
    outbound_trunk_id = os.getenv("SIP_OUTBOUND_TRUNK_ID", "").strip()
    voicemail_mode = str(meta.get("voicemail_mode") or "auto").strip().lower()
    opening_text_raw = meta.get("opening_text")
    opening_text = str(opening_text_raw).strip() if opening_text_raw else None

    sim_opening_override = False
    sim_idle_timeout: float | None = None
    sim_max_uncertain_turns: int | None = None
    if sim is not None:
        sim_ud = sim.userdata()
        if isinstance(sim_ud, dict):
            if sim_ud.get("voicemail_mode"):
                voicemail_mode = str(sim_ud["voicemail_mode"]).strip().lower()
            if "opening_text" in sim_ud:
                sim_opening_override = True
                raw_open = sim_ud["opening_text"]
                opening_text = str(raw_open).strip() if raw_open else None
            if sim_ud.get("idle_timeout") is not None:
                sim_idle_timeout = float(sim_ud["idle_timeout"])
            if sim_ud.get("max_uncertain_turns") is not None:
                sim_max_uncertain_turns = int(sim_ud["max_uncertain_turns"])

    is_sip_call = sim is None and bool(phone_number)
    if sim is None and not phone_number:
        logger.error("[AMD v2] missing phone_number in job metadata (not a simulation)")
        ctx.shutdown("missing phone_number")
        return

    if is_sip_call and not outbound_trunk_id.startswith("ST_"):
        logger.error("[AMD v2] SIP_OUTBOUND_TRUNK_ID is missing or invalid")
        ctx.shutdown("missing outbound trunk")
        return

    logger.info(
        "[AMD v2 | livekit-agents %s] mode=%s room=%s to=%s voicemail_mode=%s opening_text=%r",
        agents_version,
        "sip" if is_sip_call else "simulation",
        ctx.room.name,
        phone_number or "(simulated-callee)",
        voicemail_mode,
        opening_text,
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
            await ctx.delete_room()
        except Exception:
            logger.debug("[AMD v2] room already deleted or unavailable during cleanup")

    ctx.add_shutdown_callback(hangup)

    if is_sip_call:
        participant_identity = f"sip_{phone_number}"
        await ctx.connect()
        await session.start(
            agent=AccountsPayableOutboundAgent(),
            room=ctx.room,
            room_options=room_io.RoomOptions(
                participant_identity=participant_identity,
                audio_input=room_io.AudioInputOptions(
                    noise_cancellation=ai_coustics.audio_enhancement(
                        model=ai_coustics.EnhancerModel.QUAIL_VF_S,
                    ),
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
                participant_identity=participant_identity,
            ),
        )

    @ctx.room.on("participant_disconnected")
    def on_participant_disconnected(p: rtc.RemoteParticipant) -> None:
        if p.identity == participant_identity:
            logger.info("[AMD v2] callee disconnected; shutting down")
            ctx.shutdown("callee disconnected")

    # Configure optional v2 behaviors:
    # - voicemail_mode="hangup" passes voicemail_instructions=None (customer-handled stage).
    #   When voicemail_mode="auto", pass VOICEMAIL_INSTRUCTIONS (never pass NOT_GIVEN in 1.9.0).
    # - In LiveKit Cloud audio simulations, the simulated callee waits for an initial
    #   utterance before speaking its opening line; use AMD v2's native opening_text="Hello?"
    #   unless a scenario explicitly overrides opening_text (e.g. "" to simulate a silent no-verdict line).
    if sim is not None and not sim_opening_override and not opening_text:
        opening_text = "Hello?"
    idle_timeout = sim_idle_timeout if sim_idle_timeout is not None else (15.0 if sim is not None else 10.0)
    overall_timeout = 90.0 if sim is not None else 60.0

    amd_kwargs: dict[str, Any] = {
        "participant_identity": participant_identity,
        "opening_text": opening_text,
        "human_instructions": HUMAN_INSTRUCTIONS,
        "ivr_instructions": IVR_INSTRUCTIONS,
        "voicemail_instructions": None if voicemail_mode == "hangup" else VOICEMAIL_INSTRUCTIONS,
        "idle_timeout": idle_timeout,
        "timeout": overall_timeout,
    }
    if sim_max_uncertain_turns is not None:
        amd_kwargs["max_uncertain_turns"] = sim_max_uncertain_turns

    detector = AMD(session, **amd_kwargs)

    started_at = time.monotonic()

    @detector.on("amd_prediction")
    def on_prediction(event: AMDPredictionEvent) -> None:
        elapsed = time.monotonic() - started_at
        inf_s = f"{event.inference_duration:.2f}s" if event.inference_duration is not None else "n/a"
        logger.info(
            "[AMD v2] +%5.2fs amd_prediction | turn=%s | category=%s | stage=%s | "
            "reason=%s | speech=%.2fs | delay=%.2fs | inf=%s | transcript=%r",
            elapsed,
            event.turn_id,
            event.category.value,
            event.stage.value,
            event.reason,
            event.speech_duration,
            event.delay,
            inf_s,
            event.transcript,
            extra={"lk.pii.amd.prediction": event.model_dump_json()},
        )

    @detector.on("amd_menu_observed")
    def on_menu(event: AMDMenuObservedEvent) -> None:
        elapsed = time.monotonic() - started_at
        options_summary = [
            {
                "label": opt.label,
                "dtmf": opt.dtmf,
                "spoken": opt.spoken_response,
            }
            for opt in event.options
        ]
        logger.info(
            "[AMD v2] +%5.2fs amd_menu_observed | turn=%s | menu=%r | options=%s",
            elapsed,
            event.turn_id,
            event.menu,
            json.dumps(options_summary),
            extra={"lk.pii.amd.menu": event.model_dump_json()},
        )

    @detector.on("amd_completed")
    def on_completed(event: AMDCompletedEvent) -> None:
        elapsed = time.monotonic() - started_at
        logger.info(
            "[AMD v2] +%5.2fs amd_completed | category=%s | reason=%s | "
            "voicemail_played=%s | is_error=%s",
            elapsed,
            event.category.value,
            event.reason.value,
            event.voicemail_message_played,
            event.is_error,
            extra={"lk.pii.amd.result": event.model_dump_json()},
        )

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
                        # Keep SIP krisp off when using ai-coustics voice focus to avoid double-filtering.
                        krisp_enabled=False,
                    ),
                    timeout=45,
                )
            except (api.SipCallError, asyncio.TimeoutError) as err:
                logger.info("[AMD v2] SIP call was not answered: %s", err)
                ctx.shutdown("call not answered")
                return

            if participant_identity not in ctx.room.remote_participants:
                logger.info("[AMD v2] SIP participant missing after answer, ending")
                ctx.shutdown("participant missing")
                return

        started_at = time.monotonic()
        logger.info("[AMD v2] listening — running multi-turn stage machine via execute()")
        result = await detector.execute()

    # Explicit verdict routing across all 6 AMD outcomes:
    #   1. human / uncertain      -> speak the prepared opening
    #   2. machine-ivr            -> went quiet & worked the menu
    #   3. machine-vm             -> left the voicemail message (or hung up if voicemail_mode=hangup)
    #   4. machine-unavailable    -> hang up immediately without a message
    #   5. no verdict             -> log it and greet anyway with the prepared opening
    no_verdict_reasons = {
        AMDReason.IDLE_TIMEOUT,
        AMDReason.TIMEOUT,
        AMDReason.INFERENCE_TIMEOUT,
        AMDReason.INFERENCE_ERROR,
        AMDReason.INTERNAL_ERROR,
    }
    is_no_verdict = (
        result.last_prediction is None or result.reason in no_verdict_reasons
    ) and result.reason not in (
        AMDReason.PARTICIPANT_DISCONNECTED,
        AMDReason.PARTICIPANT_MISSING,
        AMDReason.CANCELLED,
    )

    if result.reason in (
        AMDReason.PARTICIPANT_DISCONNECTED,
        AMDReason.PARTICIPANT_MISSING,
        AMDReason.CANCELLED,
    ):
        logger.info("[AMD v2] branch=disconnected | reason=%s -> shutting down", result.reason.value)
        ctx.shutdown(result.reason.value)
    elif result.category == AMDCategory.MACHINE_UNAVAILABLE:
        logger.info("[AMD v2] branch=machine-unavailable -> hanging up without a message")
        ctx.shutdown("machine unavailable")
    elif result.voicemail_message_played and result.category != AMDCategory.HUMAN:
        logger.info("[AMD v2] branch=machine-vm -> voicemail message left, shutting down")
        ctx.shutdown("voicemail completed")
    elif result.category == AMDCategory.MACHINE_VM and voicemail_mode == "hangup":
        logger.info("[AMD v2] branch=machine-vm (hangup mode) -> hanging up without a message")
        ctx.shutdown("voicemail hangup")
    elif is_no_verdict:
        logger.warning(
            "[AMD v2] branch=no-verdict | reason=%s | category=%s | is_error=%s -> "
            "logging no verdict and greeting anyway with prepared opening",
            result.reason.value,
            result.category.value,
            result.is_error,
        )
        handle = session.say(PREPARED_OPENING, allow_interruptions=True)
        await handle.wait_for_playout()
    elif result.category == AMDCategory.UNCERTAIN:
        logger.info(
            "[AMD v2] branch=uncertain | reason=%s -> speaking prepared opening",
            result.reason.value,
        )
        handle = session.say(PREPARED_OPENING, allow_interruptions=True)
        await handle.wait_for_playout()
    elif result.category == AMDCategory.HUMAN:
        logger.info(
            "[AMD v2] branch=human | reason=%s -> prepared opening spoken via human_instructions, continuing live call",
            result.reason.value,
        )
    else:
        logger.info(
            "[AMD v2] branch=%s | reason=%s -> handed off to live session",
            result.category.value,
            result.reason.value,
        )


if __name__ == "__main__":
    cli.run_app(server)
