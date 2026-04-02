"""Unit tests for the Sympozium backend _process_chunk method."""

import pytest

from ols.app.models.models import StreamChunkType, StreamedChunk
from ols.src.backends.sympozium import SympoziumBackend


@pytest.fixture
def backend():
    return SympoziumBackend(
        base_url="http://localhost:8080",
        instance_name="test",
        api_key="test-key",
    )


async def _collect_chunks(backend, chunk):
    """Helper to collect all chunks from _process_chunk."""
    results = []
    async for item in backend._process_chunk(chunk):
        results.append(item)
    return results


@pytest.mark.asyncio
async def test_process_chunk_tool_call(backend):
    chunk = {
        "event": "tool_call",
        "data": {
            "id": "call_123",
            "name": "execute_command",
            "args": '{"command":"oc get pods"}',
        },
    }
    results = await _collect_chunks(backend, chunk)
    assert len(results) == 1
    assert results[0].type == StreamChunkType.TOOL_CALL
    assert results[0].data["id"] == "call_123"
    assert results[0].data["name"] == "execute_command"


@pytest.mark.asyncio
async def test_process_chunk_tool_result(backend):
    chunk = {
        "event": "tool_result",
        "data": {
            "id": "call_123",
            "status": "success",
            "content": "NAME   READY\nnginx  1/1",
        },
    }
    results = await _collect_chunks(backend, chunk)
    assert len(results) == 1
    assert results[0].type == StreamChunkType.TOOL_RESULT
    assert results[0].data["status"] == "success"
    assert results[0].data["id"] == "call_123"


@pytest.mark.asyncio
async def test_process_chunk_tool_result_error(backend):
    chunk = {
        "event": "tool_result",
        "data": {
            "id": "call_456",
            "status": "error",
            "content": "Error: permission denied",
        },
    }
    results = await _collect_chunks(backend, chunk)
    assert len(results) == 1
    assert results[0].type == StreamChunkType.TOOL_RESULT
    assert results[0].data["status"] == "error"


@pytest.mark.asyncio
async def test_process_chunk_status_badge_analyzing(backend):
    """Status badges like Analyzing/Reasoning are emitted as tool_call events."""
    chunk = {
        "event": "tool_call",
        "data": {
            "id": "status-0",
            "name": "Analyzing",
            "args": "",
        },
    }
    results = await _collect_chunks(backend, chunk)
    assert len(results) == 1
    assert results[0].type == StreamChunkType.TOOL_CALL
    assert results[0].data["id"] == "status-0"
    assert results[0].data["name"] == "Analyzing"


@pytest.mark.asyncio
async def test_process_chunk_status_badge_reasoning_result(backend):
    """Status badge completion is emitted as a tool_result event."""
    chunk = {
        "event": "tool_result",
        "data": {
            "id": "status-0",
            "status": "success",
            "content": "",
        },
    }
    results = await _collect_chunks(backend, chunk)
    assert len(results) == 1
    assert results[0].type == StreamChunkType.TOOL_RESULT
    assert results[0].data["id"] == "status-0"
    assert results[0].data["status"] == "success"


@pytest.mark.asyncio
async def test_process_chunk_actions(backend):
    chunk = {
        "event": "actions",
        "data": {
            "suggestions": ["Run security scan", "Check installed version"],
        },
    }
    results = await _collect_chunks(backend, chunk)
    assert len(results) == 1
    assert results[0].type == StreamChunkType.ACTIONS
    assert results[0].data["suggestions"] == ["Run security scan", "Check installed version"]


@pytest.mark.asyncio
async def test_process_chunk_tool_approval_request(backend):
    chunk = {
        "event": "tool_approval_request",
        "data": {
            "id": "approval_1",
            "toolName": "execute_command",
            "toolArgs": {"command": "oc delete pod nginx"},
            "reason": "State-changing operation",
        },
    }
    results = await _collect_chunks(backend, chunk)
    assert len(results) == 1
    assert results[0].type == StreamChunkType.TOOL_APPROVAL_REQUEST
    assert results[0].data["id"] == "approval_1"


@pytest.mark.asyncio
async def test_process_chunk_text_content(backend):
    chunk = {
        "choices": [
            {
                "delta": {"content": "Hello world"},
            }
        ]
    }
    results = await _collect_chunks(backend, chunk)
    assert len(results) == 1
    assert results[0].type == StreamChunkType.TEXT
    assert results[0].text == "Hello world"


@pytest.mark.asyncio
async def test_process_chunk_empty_content(backend):
    chunk = {
        "choices": [
            {
                "delta": {},
            }
        ]
    }
    results = await _collect_chunks(backend, chunk)
    assert len(results) == 0


@pytest.mark.asyncio
async def test_process_chunk_openai_tool_calls(backend):
    chunk = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "function": {
                                "name": "execute_command",
                                "arguments": '{"cmd": "ls"}',
                            },
                        }
                    ]
                },
            }
        ]
    }
    results = await _collect_chunks(backend, chunk)
    assert len(results) == 1
    assert results[0].type == StreamChunkType.TOOL_CALL
    assert results[0].data["id"] == "call_abc"
    assert results[0].data["name"] == "execute_command"
