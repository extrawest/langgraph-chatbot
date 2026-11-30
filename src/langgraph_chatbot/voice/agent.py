import asyncio
import logging
import os
from uuid import UUID

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobProcess,
    TurnHandlingOptions,
    inference,
)
from livekit.plugins import elevenlabs, langchain, silero

from langgraph_chatbot.ai.bootstrap import build_runtime
from langgraph_chatbot.ai.context import ContextSchema, Mode
from langgraph_chatbot.ai.memory import UserMemory
from langgraph_chatbot.config import VOICE_AGENT_NAME, get_settings
from langgraph_chatbot.logger import log_context, setup_logging
from langgraph_chatbot.voice.spoken_graph import SpokenOnly

# .env first: setup_logging reads LOG_LEVEL / LOG_FORMAT from the environment
load_dotenv()
setup_logging()

logger = logging.getLogger(__name__)


class Assistant(Agent):
    def __init__(self) -> None:
        # The real system prompt lives in the graph (VOICE_SYSTEM_PROMPT): the graph
        # only looks at the current turn, so these instructions never reach the model.
        # No chat_ctx either - history comes from Qdrant inside the graph.
        super().__init__(instructions="")


# dev mode keeps 0 idle processes, so the first call pays for the process spawn, the
# imports and the prewarm itself; one warm process moves all of that before the call
server = AgentServer(num_idle_processes=1)


def prewarm(proc: JobProcess):
    settings = get_settings()
    proc.userdata["vad"] = silero.VAD.load()
    proc.userdata["user_memory"] = UserMemory.from_settings(settings)
    proc.userdata["settings"] = settings


server.setup_fnc = prewarm


# os.environ, not get_settings(): this line runs at import, and Settings reads .env,
# so building it here would make importing this module require a full config
@server.rtc_session(agent_name=os.environ.get("VOICE_AGENT_NAME", VOICE_AGENT_NAME))
async def entrypoint(ctx: agents.JobContext):
    settings = ctx.proc.userdata["settings"]
    build_runtime_task = asyncio.create_task(
        build_runtime(
            settings,
            ensure_collection=False,
            user_memory=ctx.proc.userdata["user_memory"],
        )
    )
    await ctx.connect()

    try:
        participant = await ctx.wait_for_participant()
    except RuntimeError:
        build_runtime_task.cancel()
        logger.info("Room closed before a participant joined")
        return

    raw_chat_id = participant.attributes.get("chat_id")
    if not raw_chat_id:
        build_runtime_task.cancel()
        logger.error("Participant %s joined without a chat_id", participant.identity)
        ctx.shutdown(reason="missing chat_id")
        return

    try:
        user_id = UUID(participant.identity)
        chat_id = UUID(raw_chat_id)
    except ValueError:
        build_runtime_task.cancel()
        logger.error("Participant %s joined with a malformed id", participant.identity)
        ctx.shutdown(reason="malformed id")
        return
    log_context.set({"chat_id": str(chat_id), "user_id": str(user_id), "mode": "voice"})

    try:
        runtime = await build_runtime_task
    except Exception:
        logger.exception("Voice runtime failed to start")
        ctx.shutdown(reason="runtime failed to start")
        return

    session: AgentSession[None] = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=elevenlabs.STT(model="scribe_v2_realtime"),
        llm=langchain.LLMAdapter(
            graph=SpokenOnly(runtime.graph),  # type: ignore[arg-type]
            context=ContextSchema(
                user_id=user_id,
                chat_id=chat_id,
                mode=Mode.VOICE,
            ),
        ),
        tts=elevenlabs.TTS(voice_id=settings.eleven_voice_id),
        turn_handling=TurnHandlingOptions(turn_detection=inference.TurnDetector()),
    )

    @session.on("error")
    def _on_error(ev):
        logger.error("Voice session error from %s: %s", type(ev.source).__name__, ev.error)

    ctx.add_shutdown_callback(runtime.aclose)
    await session.start(room=ctx.room, agent=Assistant())


if __name__ == "__main__":
    agents.cli.run_app(server)
