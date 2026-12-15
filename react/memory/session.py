"""Session management for multi-turn conversation"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from react.llm_types import Event


class Session(BaseModel):
    """Container for persistent conversation state across multiple run() calls"""

    session_id: str
    user_id: str | None = None
    events: list[Event] = Field(default_factory=list)
    state: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class BaseSessionManager(ABC):
    """Abstract base class for session management"""

    @abstractmethod
    async def create(
        self,
        session_id: str,
        user_id: str | None = None,
    ) -> Session:
        """Create a new session"""
        pass

    @abstractmethod
    async def get(self, session_id: str) -> Session | None:
        """Retrieve a session by ID. Returns none if not found."""
        pass


    @abstractmethod
    async def save(self, session: Session) -> None:
        """Persist session changes to storage"""
        pass


    async def get_or_create(
        self,
        session_id: str,
        user_id: str | None = None,
    ) -> Session:
        session = await self.get(session_id)
        if session is None:
            session = await self.create(session_id, user_id)
        return session



class InMemorySessionManager(BaseSessionManager):
    """Inmemory session storage for development and testing"""


    def __init__(self):
        self._sessions: dict[str, Session] = {}


    async def create(
        self,
        session_id: str,
        user_id: str | None = None
    ) -> Session:
        """Create a new session"""
        if session_id in self._sessions:
            raise ValueError(f"Session {session_id} already exists")

        session = Session(session_id=session_id, user_id=user_id)
        self._sessions[session_id] = session
        return session


    async def get(self, session_id: str) -> Session | None:
        """Retrieve a session by ID."""
        return self._sessions.get(session_id)


    async def save(self, session: Session) -> None:
        """Persist session changes to storage"""
        self._sessions[session.session_id] = session
