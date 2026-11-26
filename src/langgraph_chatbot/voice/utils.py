from datetime import timedelta
from uuid import uuid4

from livekit.api import AccessToken, VideoGrants
from livekit.protocol.agent_dispatch import RoomAgentDispatch
from livekit.protocol.room import RoomConfiguration

from langgraph_chatbot.config import Settings


def build_voice_token(settings: Settings, *, user_id, chat_id) -> str:
    key, secret = settings.livekit_api_key, settings.livekit_api_secret
    if key is None or secret is None:
        raise RuntimeError("LiveKit API key and secret are not configured")

    room = f"voice-{chat_id}-{uuid4().hex[:8]}"
    return (
        AccessToken(key.get_secret_value(), secret.get_secret_value())
        .with_identity(str(user_id))
        .with_attributes({"chat_id": str(chat_id)})
        .with_ttl(timedelta(minutes=10))
        .with_grants(VideoGrants(room_join=True, room=room))
        .with_room_config(
            RoomConfiguration(agents=[RoomAgentDispatch(agent_name=settings.voice_agent_name)])
        )
        .to_jwt()
    )
