import pytest
from unittest.mock import MagicMock
from llmutils.self_healing import heal_llm_output

# Mock the ChatOpenAI class
@pytest.fixture
def mock_chat_openai(mocker):
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "clue_id: 123\nanswer: test answer"
    mock_llm.invoke.return_value = mock_response
    mocker.patch("llmutils.self_healing.ChatOpenAI", return_value=mock_llm)
    return mock_llm

def test_heal_llm_output_success(mock_chat_openai):
    """
    Tests that heal_llm_output successfully corrects a malformed text string.
    """
    broken_text = "The clue is 123 and the answer is test answer"
    expected_format_instructions = "The required output format is exactly two lines, as follows:\nclue_id: <clue id>\nanswer: <answer text>"
    
    healed_text = heal_llm_output(broken_text, expected_format_instructions)

    assert healed_text == "clue_id: 123\nanswer: test answer"
    
    # Verify that the LLM was called with the correct prompt structure
    mock_chat_openai.invoke.assert_called_once()
    call_args = mock_chat_openai.invoke.call_args
    prompt_message = call_args[0][0][0].content
    assert broken_text in prompt_message
    assert expected_format_instructions in prompt_message

def test_heal_llm_output_api_failure(mocker):
    """
    Tests that heal_llm_output raises an exception when the API call fails.
    """
    mocker.patch("llmutils.self_healing.ChatOpenAI").side_effect = Exception("API Error")

    broken_text = "Some broken text"
    expected_format_instructions = "Some format"

    with pytest.raises(Exception, match="API Error"):
        heal_llm_output(broken_text, expected_format_instructions)