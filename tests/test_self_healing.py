from typing import List

import pytest

from llmutils.self_healing import DEFAULT_MODEL_NAME, heal_text


class StubMessage:
    def __init__(self, content: str):
        self.content = content


class RecordingStub:
    def __init__(self, response):
        self.response = response
        self.messages: List[StubMessage] | None = None

    def __call__(self, messages):
        self.messages = messages
        return self.response


def test_heal_text_builds_prompt_with_context():
    response = StubMessage("healed")
    stub = RecordingStub(response)

    result = heal_text(
        "broken",
        task_description="Fix grammar",
        expected_format="line1: <text>",
        llm_client=stub,
    )

    assert result == "healed"
    assert stub.messages is not None
    prompt = stub.messages[0].content
    assert "Fix grammar" in prompt
    assert "line1: <text>" in prompt
    assert "broken" in prompt
    assert "Return only the corrected text" in prompt


def test_heal_text_includes_additional_instructions():
    response = StubMessage("healed")
    stub = RecordingStub(response)

    result = heal_text(
        "broken",
        additional_instructions="Always respond in lowercase.",
        llm_client=stub,
    )

    assert result == "healed"
    assert stub.messages is not None
    prompt = stub.messages[0].content
    assert "Additional instructions:" in prompt
    assert "Always respond in lowercase." in prompt


def test_heal_text_accepts_string_response():
    stub = RecordingStub("clean")

    assert (
        heal_text(
            "broken",
            task_description="Fix",
            expected_format="<text>",
            llm_client=stub,
        )
        == "clean"
    )


def test_heal_text_raises_for_unexpected_response():
    class Unexpected:
        pass

    stub = RecordingStub(Unexpected())

    with pytest.raises(TypeError):
        heal_text("broken", llm_client=stub)


def test_heal_text_requires_api_key_when_creating_client(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(RuntimeError):
        heal_text("broken", llm_client=None, model_name=DEFAULT_MODEL_NAME)


def test_heal_text_supports_client_with_invoke_method():
    class Client:
        def __init__(self):
            self.messages = None

        def invoke(self, messages):
            self.messages = messages
            return StubMessage("result")

    client = Client()

    assert (
        heal_text(
            "needs repair",
            llm_client=client,
        )
        == "result"
    )
    assert client.messages is not None


def test_heal_text_rejects_invalid_client():
    with pytest.raises(TypeError):
        heal_text("broken", llm_client=object())
