"""Long-term memory with ChromaDB for task memory storage and retrieval."""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from pydantic import BaseModel, Field

from react.context import ExecutionContext
from react.llm_types import Event, Message, ToolCall, ToolResult

if TYPE_CHECKING:
    from react.llm import LlmClient


class TaskMemory(BaseModel):
    """Structured memory for GAIA problem-solving records."""

    task_summary: str = Field(description="What the problem asked")
    approach: str = Field(description="Methods and tools used to solve it")
    final_answer: str = Field(description="The agent's submitted answer")
    is_correct: bool | None = Field(
        default=None,
        description="Whether the answer was verified as correct; null if unknown",
    )
    error_analysis: str | None = Field(
        default=None,
        description="Why the attempt failed, if it did",
    )

    def to_embedding_text(self) -> str:
        """Generate text for vector search."""
        return f"Task: {self.task_summary}"


class DuplicateCheckResult(BaseModel):
    """Result of duplicate check."""

    decision: str = Field(description="ADD (new information) or SKIP (duplicate)")
    reason: str = Field(description="Explanation for the decision")


TASK_MEMORY_EXTRACTION_PROMPT = """Analyze the following execution history and extract a structured task memory.

Execution History:
{execution_history}

Extract:
- task_summary: What the problem asked
- approach: Methods and tools used to solve it
- final_answer: The best corrected answer supported by the execution history
- is_correct: true only when the user explicitly confirms or corrects the answer;
  false when the user explicitly says it is wrong; null when correctness is unknown
- error_analysis: If incorrect, explain why; otherwise leave null

When the user explicitly says an earlier answer was incorrect and supplies a
correction, preserve the original task, use the supplied correction in
final_answer, and mark the corrected result as correct. Do not copy a later
assistant acknowledgement in place of the corrected answer. Use error_analysis
to explain the earlier mistake.

Do not infer correctness just because an answer sounds plausible, cautious, or
helpful. Without explicit user validation, set is_correct to null.
"""


DUPLICATE_CHECK_PROMPT = """Compare the new memory against existing memories to determine if it's a duplicate.

Existing memories:
{existing_memories}

New memory:
{new_memory}

Respond with one of:
- ADD: This is new information that should be stored
- SKIP: Similar information already exists, no need to store

Judgment criteria:
- Same problem with different approach or different result counts as new information
- Same problem with same approach and same result is a duplicate
"""


class TaskMemoryManager:
    """Memory manager for GAIA problem-solving learning."""

    def __init__(
        self,
        llm_client: "LlmClient",
        collection_name: str = "task_memories",
    ):
        self.llm_client = llm_client

        # ChromaDB setup
        self.client = chromadb.Client()
        embedding_fn = OpenAIEmbeddingFunction(
            model_name="text-embedding-3-small"
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_fn,
        )

    async def _extract_memory(self, execution_history: str) -> TaskMemory | None:
        """Extract structured memory from execution history."""
        prompt = TASK_MEMORY_EXTRACTION_PROMPT.format(
            execution_history=execution_history
        )
        try:
            return await self.llm_client.ask(
                prompt=prompt,
                response_format=TaskMemory,
            )
        except Exception as e:
            print(f"Memory extraction failed: {e}")
            return None

    def _format_execution_history(self, events: list[Event]) -> str:
        """Convert event list to text."""
        lines = []
        for event in events:
            for item in event.content:
                if isinstance(item, Message):
                    lines.append(f"[{item.role}]: {item.content}")
                elif isinstance(item, ToolCall):
                    lines.append(f"[Tool Call]: {item.name}({item.arguments})")
                elif isinstance(item, ToolResult):
                    content_preview = str(item.content[0])[:500] if item.content else ""
                    lines.append(f"[Tool Result]: {item.name} -> {content_preview}")
        return "\n".join(lines)

    def _has_explicit_correction(self, events: list[Event]) -> bool:
        user_text = "\n".join(
            item.content
            for event in events
            for item in event.content
            if isinstance(item, Message) and item.role == "user"
        )
        return bool(
            re.search(r"\b(?:correction|feedback)\b", user_text, re.IGNORECASE)
            and re.search(r"\b(?:incorrect|wrong)\b", user_text, re.IGNORECASE)
        )

    async def _is_duplicate(
        self,
        new_memory: TaskMemory,
        existing_results: dict,
    ) -> bool:
        """Determine if a new memory duplicates an existing one."""
        if not existing_results["metadatas"] or not existing_results["metadatas"][0]:
            return False

        existing_texts = []
        for meta in existing_results["metadatas"][0]:
            existing_texts.append(
                f"task_summary: {meta.get('task_summary')}, "
                f"- approach: {meta.get('approach')}, "
                f"- final_answer: {meta.get('final_answer')}, "
                f"is_correct: {meta.get('is_correct')}"
            )

        prompt = DUPLICATE_CHECK_PROMPT.format(
            existing_memories="\n".join(existing_texts),
            new_memory=(
                f"task_summary: {new_memory.task_summary}, "
                f"approach: {new_memory.approach}, "
                f"is_correct: {new_memory.is_correct}"
            ),
        )

        try:
            result = await self.llm_client.ask(
                prompt=prompt,
                response_format=DuplicateCheckResult,
            )
            return result.decision == "SKIP"
        except Exception:
            return False

    async def save(self, context: ExecutionContext) -> str | None:
        """Extract and save memory from execution context.

        Returns:
            memory_id if saved, None if ignored as duplicate
        """
        # 1. Convert execution history to text
        execution_history = self._format_execution_history(context.events)

        # 2. Extract structured memory using LLM
        memory = await self._extract_memory(execution_history)
        if memory is None:
            return None
        if self._has_explicit_correction(context.events):
            memory.is_correct = True
        else:
            memory.is_correct = None

        # 3. Duplicate check using the same text used for storage
        existing = self.collection.query(
            query_texts=[memory.to_embedding_text()],
            n_results=3,
        )

        # Promote an explicitly corrected result instead of letting the
        # duplicate check discard it as another attempt at the same task.
        existing_ids = existing.get("ids", [[]])[0] or []
        existing_metadatas = existing.get("metadatas", [[]])[0] or []
        task_summary = " ".join(memory.task_summary.casefold().split())
        final_answer = " ".join(memory.final_answer.casefold().split())
        correction_adds_information = False
        if memory.is_correct:
            for existing_id, metadata in zip(existing_ids, existing_metadatas):
                existing_summary = " ".join(
                    str(metadata.get("task_summary", "")).casefold().split()
                )
                existing_answer = " ".join(
                    str(metadata.get("final_answer", "")).casefold().split()
                )
                if (
                    existing_summary == task_summary
                    and metadata.get("is_correct") is not True
                ):
                    updated_metadata = memory.model_dump()
                    updated_metadata = {
                        key: ("" if value is None else value)
                        for key, value in updated_metadata.items()
                    }
                    self.collection.update(
                        ids=[existing_id],
                        documents=[memory.to_embedding_text()],
                        metadatas=[updated_metadata],
                    )
                    return existing_id
                if (
                    metadata.get("is_correct") is not True
                    and existing_answer != final_answer
                ):
                    correction_adds_information = True

        if (
            not correction_adds_information
            and await self._is_duplicate(memory, existing)
        ):
            return None

        # 4. Store in ChromaDB
        memory_id = str(uuid.uuid4())
        metadata = memory.model_dump()
        # ChromaDB metadata cannot store None values
        metadata = {k: ("" if v is None else v) for k, v in metadata.items()}
        self.collection.add(
            ids=[memory_id],
            documents=[memory.to_embedding_text()],
            metadatas=[metadata],
        )
        return memory_id

    async def search(self, query: str, top_k: int = 5) -> list[TaskMemory]:
        """Search for memories related to the query."""
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
        )

        if not results["metadatas"] or not results["metadatas"][0]:
            return []

        memories = []
        for metadata in results["metadatas"][0]:
            normalized_metadata = dict(metadata)
            if normalized_metadata.get("is_correct") == "":
                normalized_metadata["is_correct"] = None
            if normalized_metadata.get("error_analysis") == "":
                normalized_metadata["error_analysis"] = None
            memories.append(TaskMemory(**normalized_metadata))

        verified = [memory for memory in memories if memory.is_correct is True]
        return verified[:top_k] if verified else memories