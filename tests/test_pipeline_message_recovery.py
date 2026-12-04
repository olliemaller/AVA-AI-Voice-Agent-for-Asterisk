"""Opt-in message recovery: a reply says the caller's message is saved, but the model never called the tool.

One forced request for the configured message tool; the call runs through the normal tool path (so the tool's
own checks decide what is saved), with no follow-up reply and nothing extra said when it fails.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.config import AppConfig
from src.core.models import CallSession
from src.engine import Engine
from src.pipelines.base import LLMComponent, LLMResponse
from src.tools.base import Tool, ToolCategory, ToolDefinition, ToolParameter
from src.tools.registry import ToolRegistry

from tests.test_pipeline_runner_lifecycle import _ResultStreamingStubSTT, _SilentTTS, _StubResolution
from tests.test_pipeline_transfer_recovery import _Recovering, _session, _Store

TOOL = "mcp_attendant_take_message"
CFG = {"message_recovery": {"enabled": True}}
REPLY = "Thanks, Alex. I've noted that and I'll let Sam know."
ARGS = {"caller_name": "Alex Taylor", "for_person": "Sam", "message": "Call me back about Saturday."}


def _call(name=TOOL, args=ARGS):
    return {"name": name, "arguments": json.dumps(args) if isinstance(args, dict) else args}


def _engine(session, tools_cfg=CFG):
    engine = Engine.__new__(Engine)
    engine.session_store = _Store(session)
    engine._tool_config_for_session = lambda s: {"tools": tools_cfg}
    engine._pipeline_output_allowed = lambda *a, **k: True
    return engine


async def _recover(engine, session, llm, *, reply=REPLY, finish="stop", newer=False, tools=(TOOL,)):
    return await engine._pipeline_message_recovery(
        call_id="c1",
        session=session,
        pipeline=SimpleNamespace(llm_adapter=llm),
        transcript_text="Could Sam call me back about Saturday?",
        context_for_llm={"prior_messages": []},
        llm_options={"tools": list(tools)},
        response_text=reply,
        finish_reason=finish,
        newer_input=lambda: newer,
    )


@pytest.mark.parametrize(
    "reply",
    [
        REPLY,
        "Message saved, Alex.",
        "Got it. I'll pass that on to Sam.",
        "I've got your message, Alex. Sam will be told you called.",
        "Of course. I'll make sure Sam knows to call you back.",
    ],
)
def test_claims(reply):
    assert Engine._message_claim(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "Sure, I can take a message for Sam. What's your name?",
        "What would you like me to pass on to Sam?",
        "Would you like me to let Sam know?",
        "Sorry, I couldn't save that message.",
        "Sam isn't available right now.",
    ],
)
def test_not_claims(reply):
    assert not Engine._message_claim(reply)


@pytest.mark.asyncio
async def test_a_claim_without_the_tool_recovers_one_call():
    session = _session()
    llm = _Recovering([_call()])
    result = await _recover(_engine(session), session, llm)
    assert result["tool_call"]["name"] == TOOL and result["tool_call"]["parameters"] == ARGS
    assert llm.requests == [("Could Sam call me back about Saturday?", TOOL)]


@pytest.mark.asyncio
async def test_nothing_when_disabled_not_allowed_not_a_claim_or_not_finished():
    session = _session()
    llm = _Recovering([_call()])
    assert await _recover(_engine(session, {}), session, llm) is None
    assert await _recover(_engine(session, {"message_recovery": {"enabled": False}}), session, llm) is None
    assert await _recover(_engine(session), session, llm, tools=("blind_transfer",)) is None
    assert await _recover(_engine(session), session, llm, reply="What's your name, please?") is None
    assert await _recover(_engine(session), session, llm, finish="length") is None
    assert llm.requests == []


@pytest.mark.asyncio
async def test_nothing_once_the_tool_already_succeeded_on_this_call():
    session = _session(tool_calls=[{"name": TOOL, "status": "success"}])
    llm = _Recovering([_call()])
    assert await _recover(_engine(session), session, llm) is None
    assert llm.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "record",
    [
        {"name": TOOL, "status": "error"},
        # The MCP call itself succeeded, but the attendant refused the message in its own content.
        {"name": TOOL, "status": "success", "message": '{"ok": false, "error": "the caller hasn\'t said that name"}'},
    ],
)
async def test_a_failed_or_refused_earlier_try_still_allows_recovery(record):
    session = _session(tool_calls=[record])
    assert (await _recover(_engine(session), session, _Recovering([_call()])))["tool_call"]


@pytest.mark.parametrize(
    "message, succeeded",
    [('{"ok": true, "saved": true}', True), ("Message saved.", True), (None, True), ('{"ok": false}', False)],
)
def test_tool_record_success_reads_the_tools_own_ok(message, succeeded):
    assert Engine._tool_record_succeeded({"status": "success", "message": message}) is succeeded


@pytest.mark.asyncio
async def test_stale_results_are_dropped():
    session = _session()
    assert await _recover(_engine(session), session, _Recovering([_call()]), newer=True) == {"stale": True}
    gone = _engine(session)
    gone.session_store = _Store(None)
    assert await _recover(gone, session, _Recovering([_call()])) == {"stale": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        [_call(), _call()],
        [_call(name="blind_transfer")],
        [_call(args="not json")],
        [_call(args=json.dumps(["a list"]))],
        [None],
    ],
)
async def test_anything_but_one_well_formed_call_to_the_tool_is_ignored(raw):
    session = _session()
    assert await _recover(_engine(session), session, _Recovering(raw)) is None


@pytest.mark.asyncio
async def test_timeout_is_ignored():
    session = _session()
    engine = _engine(session, {"message_recovery": {"enabled": True, "timeout_sec": 0.5}})
    assert await _recover(engine, session, _Recovering([_call()], delay=2)) is None


# ── Through the pipeline turn ──


SHORT_REPLY = "Message saved, Alex."


class _TakeMessage(Tool):
    def __init__(self):
        self.calls = []

    @property
    def definition(self):
        return ToolDefinition(
            name=TOOL,
            description="Save a message",
            category=ToolCategory.BUSINESS,
            parameters=[ToolParameter(name="message", type="string", description="text", required=True)],
        )

    async def execute(self, parameters, context):
        self.calls.append(dict(parameters))
        return {"status": "success", "message": "saved"}


class _ClaimOnlyLLM(LLMComponent):
    def __init__(self, recovered):
        self.recovered = recovered
        self.generated = 0
        self.recovery_requests = []

    async def generate(self, call_id, transcript, context, options):
        self.generated += 1
        return LLMResponse(text=SHORT_REPLY, tool_calls=[], metadata={"finish_reason": "stop"})

    async def recover_tool_call(self, call_id, transcript, context, options, tool_name):
        self.recovery_requests.append(tool_name)
        return self.recovered


@pytest.mark.asyncio
async def test_turn_runs_the_recovered_tool_once_with_no_follow_up_reply(monkeypatch):
    engine = Engine(
        AppConfig(
            default_provider="local",
            providers={"local": {"enabled": True}},
            asterisk={"host": "127.0.0.1", "port": 8088, "username": "u", "password": "p", "app_name": "a"},
            llm={"initial_greeting": "", "prompt": "You are helpful", "model": "gpt-4o"},
            pipelines={"p": {}},
            active_pipeline="p",
            audio_transport="audiosocket",
        )
    )
    engine.pipeline_orchestrator._started = True
    stt = _ResultStreamingStubSTT()
    llm = _ClaimOnlyLLM([_call(args={"message": "Call me back about Saturday."})])
    resolution = _StubResolution(
        stt_adapter=stt, stt_options={"streaming": True, "chunk_ms": 80}, llm_adapter=llm, tts_adapter=_SilentTTS()
    )
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: resolution)
    monkeypatch.setattr(
        engine.transport_orchestrator,
        "get_context_config",
        lambda *a, **k: SimpleNamespace(
            prompt=None, greeting=None, tools=[TOOL], in_call_http_tools={}, disable_global_in_call_tools=[]
        ),
    )
    engine.ari_client.set_channel_var = AsyncMock(return_value=True)
    session = CallSession(call_id="call-message", caller_channel_id="call-message")
    session.pipeline_name = "p"
    session.context_name = "ctx"
    session.allowed_tools = [TOOL]
    session.tool_runtime_config = {"tools": CFG}
    tool = _TakeMessage()
    registry = ToolRegistry.isolated()
    registry.register_instance(tool)
    session.tool_runtime_registry = registry
    await engine.session_store.upsert_call(session)
    await engine._ensure_pipeline_runner(session, forced=True)
    await asyncio.wait_for(stt.started.wait(), timeout=2)
    await stt.results.put("Could Sam call me back about Saturday?")
    for _ in range(250):
        if tool.calls:
            break
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.2)
    assert tool.calls == [{"message": "Call me back about Saturday."}]
    assert llm.recovery_requests == [TOOL] and llm.generated == 1  # no continuation reply after the tool
    replies = [m["content"] for m in session.conversation_history if m["role"] == "assistant"]
    assert replies == [SHORT_REPLY]
    await engine._cleanup_call("call-message")
