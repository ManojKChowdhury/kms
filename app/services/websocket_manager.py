import json
import logging

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class ConnectionManager:
    def __init__(self):
        # Maps user_id (int) -> list of active WebSockets
        self.active_connections: dict[int, list[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, user_id: int):
        await websocket.accept()
        if user_id not in self.active_connections:
            self.active_connections[user_id] = []
        self.active_connections[user_id].append(websocket)

    def disconnect(self, websocket: WebSocket, user_id: int):
        if user_id in self.active_connections:
            if websocket in self.active_connections[user_id]:
                self.active_connections[user_id].remove(websocket)
            if not self.active_connections[user_id]:
                del self.active_connections[user_id]

    async def send_to_user(self, message: dict, user_id: int):
        """Sends a JSON message to all active WebSocket sessions of a specific user."""
        if user_id in self.active_connections:
            dead_sockets = []
            for websocket in self.active_connections[user_id]:
                try:
                    await websocket.send_text(json.dumps(message))
                except (RuntimeError, ConnectionError) as exc:
                    logger.debug("Dropping dead socket for user %s: %s", user_id, exc)
                    dead_sockets.append(websocket)

            # Clean up disconnected sockets
            for socket in dead_sockets:
                self.disconnect(socket, user_id)

    async def broadcast(self, message: dict):
        """Sends a JSON message to all active WebSocket connections globally."""
        for user_id, sockets in list(self.active_connections.items()):
            dead_sockets = []
            for websocket in sockets:
                try:
                    await websocket.send_text(json.dumps(message))
                except (RuntimeError, ConnectionError) as exc:
                    logger.debug("Dropping dead socket for user %s: %s", user_id, exc)
                    dead_sockets.append(websocket)

            for socket in dead_sockets:
                self.disconnect(socket, user_id)


ws_manager = ConnectionManager()
