"""Sympozium-ai backend for OpenShift Lightspeed.

Proxies user queries to Sympozium's OpenAI-compatible web-proxy endpoint
(/v1/chat/completions) and translates the streaming responses into OLS
StreamedChunk events, including tool_approval_request events for the
human-in-the-loop flow.
"""

import json
import logging
from typing import AsyncGenerator, Optional

import httpx

from ols.app.models.models import StreamChunkType, StreamedChunk

logger = logging.getLogger(__name__)


class SympoziumBackend:
    """Client for the Sympozium web-proxy OpenAI-compatible API."""

    def __init__(
        self,
        base_url: str,
        instance_name: str = "openshift-lightspeed",
        api_key: str = "",
        timeout: float = 300.0,
    ):
        """Initialize the Sympozium backend client.

        Args:
            base_url: Sympozium web-proxy base URL (e.g. http://sympozium-web-proxy:8080).
            instance_name: The SympoziumInstance name to target.
            api_key: Optional API key for authentication.
            timeout: HTTP request timeout in seconds.
        """
        self.base_url = base_url.rstrip("/")
        self.instance_name = instance_name
        self.api_key = api_key
        self.timeout = timeout

    async def stream_query(
        self,
        query: str,
        conversation_id: str,
        system_prompt: str = "",
        history: Optional[list[dict]] = None,
        rag_context: str = "",
    ) -> AsyncGenerator[StreamedChunk, None]:
        """Send a query to Sympozium and stream back responses.

        Args:
            query: The user's question.
            conversation_id: Conversation UUID for session tracking.
            system_prompt: System prompt to prepend.
            history: Previous conversation messages.
            rag_context: RAG context to inject as system message.

        Yields:
            StreamedChunk events for the OLS streaming pipeline.
        """
        messages = []

        full_system = system_prompt or "You are an OpenShift Lightspeed assistant."
        if rag_context:
            full_system += f"\n\n## Reference Documentation\n\n{rag_context}"
        messages.append({"role": "system", "content": full_system})

        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": query})

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers["X-Sympozium-Instance"] = self.instance_name

        payload = {
            "model": "default",
            "messages": messages,
            "stream": True,
        }

        url = f"{self.base_url}/v1/chat/completions"
        logger.info(
            "Proxying query to Sympozium: url=%s instance=%s",
            url,
            self.instance_name,
        )

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST", url, json=payload, headers=headers
            ) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    error_msg = f"Sympozium returned {response.status_code}: {body.decode()}"
                    logger.error(error_msg)
                    yield StreamedChunk(type=StreamChunkType.TEXT, text=error_msg)
                    return

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue

                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    async for streamed in self._process_chunk(chunk):
                        yield streamed

    async def _process_chunk(
        self, chunk: dict
    ) -> AsyncGenerator[StreamedChunk, None]:
        """Process a single SSE chunk from Sympozium's OpenAI-compatible stream.

        The Sympozium web-proxy emits standard OpenAI streaming chunks plus
        custom event types for tool approvals.
        """
        # Check for custom Sympozium events (approval requests, tool lifecycle, reasoning)
        event_type = chunk.get("event")
        if event_type == "tool_approval_request":
            yield StreamedChunk(
                type=StreamChunkType.TOOL_APPROVAL_REQUEST,
                data=chunk.get("data", {}),
            )
            return
        if event_type == "tool_call":
            yield StreamedChunk(
                type=StreamChunkType.TOOL_CALL,
                data=chunk.get("data", {}),
            )
            return
        if event_type == "tool_result":
            yield StreamedChunk(
                type=StreamChunkType.TOOL_RESULT,
                data=chunk.get("data", {}),
            )
            return
        if event_type == "actions":
            yield StreamedChunk(
                type=StreamChunkType.ACTIONS,
                data=chunk.get("data", {}),
            )
            return
        # Standard OpenAI streaming format
        choices = chunk.get("choices", [])
        for choice in choices:
            delta = choice.get("delta", {})
            content = delta.get("content")

            if content:
                yield StreamedChunk(type=StreamChunkType.TEXT, text=content)

            tool_calls = delta.get("tool_calls")
            if tool_calls:
                for tc in tool_calls:
                    yield StreamedChunk(
                        type=StreamChunkType.TOOL_CALL,
                        data={
                            "id": tc.get("id", ""),
                            "name": tc.get("function", {}).get("name", ""),
                            "arguments": tc.get("function", {}).get("arguments", ""),
                        },
                    )

    async def submit_approval(
        self, approval_id: str, approved: bool, message: str = ""
    ) -> bool:
        """Submit an approval decision to Sympozium.

        Args:
            approval_id: The approval request ID.
            approved: Whether the tool execution is approved.
            message: Optional message from the user.

        Returns:
            True if the decision was submitted successfully.
        """
        url = f"{self.base_url}/v1/approvals/{approval_id}"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers["X-Sympozium-Instance"] = self.instance_name

        payload = {
            "approved": approved,
            "message": message,
        }

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code == 200:
                    logger.info("Approval decision submitted: id=%s approved=%s", approval_id, approved)
                    return True
                logger.error(
                    "Failed to submit approval: status=%d body=%s",
                    resp.status_code,
                    resp.text,
                )
                return False
        except httpx.HTTPError as e:
            logger.error("HTTP error submitting approval: %s", e)
            return False
