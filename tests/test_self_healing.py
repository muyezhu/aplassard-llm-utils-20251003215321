"""
Tests for the self_healing module.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain_core.messages import AIMessage

from llmutils.self_healing import TextHealer, heal_text


class TestTextHealer:
    """Test cases for the TextHealer class."""
    
    @patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test-key'})
    def test_init_with_env_key(self):
        """Test initialization with API key from environment."""
        healer = TextHealer()
        assert healer.api_key == 'test-key'
        assert healer.model_name == 'openai/gpt-4o-mini'
        assert healer.api_base == 'https://openrouter.ai/api/v1'
    
    def test_init_with_explicit_key(self):
        """Test initialization with explicit API key."""
        healer = TextHealer(api_key='explicit-key')
        assert healer.api_key == 'explicit-key'
    
    def test_init_without_key_raises(self):
        """Test that initialization without API key raises error."""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="API key must be provided"):
                TextHealer()
    
    @patch('llmutils.self_healing.ChatOpenAI')
    def test_heal_text_basic(self, mock_chat):
        """Test basic text healing functionality."""
        # Setup mock
        mock_llm = Mock()
        mock_llm.invoke.return_value = AIMessage(content="id: 123\nanswer: forty two")
        mock_chat.return_value = mock_llm
        
        # Create healer and heal text
        healer = TextHealer(api_key='test-key')
        result = healer.heal_text("id: 123 ans: forty two")
        
        # Verify
        assert result == "id: 123\nanswer: forty two"
        mock_llm.invoke.assert_called_once()
        
        # Check the prompt content
        call_args = mock_llm.invoke.call_args[0][0]
        assert len(call_args) == 1
        assert "correct the formatting" in call_args[0].content
        assert "id: 123 ans: forty two" in call_args[0].content
    
    @patch('llmutils.self_healing.ChatOpenAI')
    def test_heal_text_with_format(self, mock_chat):
        """Test text healing with specific output format."""
        # Setup mock
        mock_llm = Mock()
        mock_llm.invoke.return_value = AIMessage(content="clue_id: 42\nanswer: the answer")
        mock_chat.return_value = mock_llm
        
        # Create healer and heal text with format
        healer = TextHealer(api_key='test-key')
        result = healer.heal_text(
            "clue 42: the answer",
            output_format="clue_id: <number>\nanswer: <text>"
        )
        
        # Verify
        assert result == "clue_id: 42\nanswer: the answer"
        
        # Check that format was included in prompt
        call_args = mock_llm.invoke.call_args[0][0]
        assert "Required output format:" in call_args[0].content
        assert "clue_id: <number>" in call_args[0].content
    
    @patch('llmutils.self_healing.ChatOpenAI')
    def test_heal_text_with_extraction_fields(self, mock_chat):
        """Test text healing with extraction fields."""
        # Setup mock
        mock_llm = Mock()
        mock_llm.invoke.return_value = AIMessage(content="name: John Doe\nage: 30")
        mock_chat.return_value = mock_llm
        
        # Create healer and heal text with extraction fields
        healer = TextHealer(api_key='test-key')
        result = healer.heal_text(
            "john doe 30 years",
            extraction_fields={
                "name": "Person's full name",
                "age": "Person's age in years"
            }
        )
        
        # Verify
        assert result == "name: John Doe\nage: 30"
        
        # Check that extraction fields were included in prompt
        call_args = mock_llm.invoke.call_args[0][0]
        assert "Extract the following fields:" in call_args[0].content
        assert "name: Person's full name" in call_args[0].content
        assert "age: Person's age in years" in call_args[0].content
    
    @patch('llmutils.self_healing.ChatOpenAI')
    def test_heal_text_with_additional_instructions(self, mock_chat):
        """Test text healing with additional instructions."""
        # Setup mock
        mock_llm = Mock()
        mock_llm.invoke.return_value = AIMessage(content="ID: 123")
        mock_chat.return_value = mock_llm
        
        # Create healer and heal text with additional instructions
        healer = TextHealer(api_key='test-key')
        result = healer.heal_text(
            "id 123",
            additional_instructions="Always use uppercase for field names"
        )
        
        # Verify
        assert result == "ID: 123"
        
        # Check that additional instructions were included
        call_args = mock_llm.invoke.call_args[0][0]
        assert "Additional instructions:" in call_args[0].content
        assert "Always use uppercase for field names" in call_args[0].content
    
    @patch('llmutils.self_healing.ChatOpenAI')
    def test_heal_text_error_handling(self, mock_chat):
        """Test error handling when LLM call fails."""
        # Setup mock to raise exception
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("API Error")
        mock_chat.return_value = mock_llm
        
        # Create healer and test error
        healer = TextHealer(api_key='test-key')
        with pytest.raises(Exception, match="API Error"):
            healer.heal_text("broken text")
    
    @patch('llmutils.self_healing.ChatOpenAI')
    @patch('llmutils.self_healing.logger')
    def test_logging(self, mock_logger, mock_chat):
        """Test that appropriate logging occurs."""
        # Setup mock
        mock_llm = Mock()
        mock_llm.invoke.return_value = AIMessage(content="healed text")
        mock_chat.return_value = mock_llm
        
        # Create healer and heal text
        healer = TextHealer(api_key='test-key')
        healer.heal_text("broken text")
        
        # Verify logging
        mock_logger.info.assert_any_call("Attempting to heal text with model: openai/gpt-4o-mini...")
        mock_logger.info.assert_any_call("Text healing successful.")


class TestHealTextFunction:
    """Test cases for the heal_text convenience function."""
    
    @patch('llmutils.self_healing.TextHealer')
    def test_heal_text_function(self, mock_healer_class):
        """Test the convenience function."""
        # Setup mock
        mock_healer = Mock()
        mock_healer.heal_text.return_value = "healed text"
        mock_healer_class.return_value = mock_healer
        
        # Call function
        result = heal_text(
            "broken text",
            model_name="custom-model",
            output_format="format",
            additional_instructions="instructions",
            extraction_fields={"field": "desc"},
            api_key="test-key"
        )
        
        # Verify
        assert result == "healed text"
        mock_healer_class.assert_called_once_with(
            model_name="custom-model",
            api_key="test-key"
        )
        mock_healer.heal_text.assert_called_once_with(
            "broken text",
            output_format="format",
            additional_instructions="instructions",
            extraction_fields={"field": "desc"}
        )


class TestPromptBuilding:
    """Test cases for prompt building functionality."""
    
    @patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test-key'})
    @patch('llmutils.self_healing.ChatOpenAI')
    def test_prompt_minimal(self, mock_chat):
        """Test minimal prompt generation."""
        healer = TextHealer()
        prompt = healer._build_prompt("broken text")
        
        assert "Your task is to correct the formatting" in prompt
        assert "IMPORTANT: Return ONLY the corrected text" in prompt
        assert "Here is the text to fix:\nbroken text" in prompt
    
    @patch.dict('os.environ', {'OPENROUTER_API_KEY': 'test-key'})
    @patch('llmutils.self_healing.ChatOpenAI')
    def test_prompt_with_all_options(self, mock_chat):
        """Test prompt generation with all options."""
        healer = TextHealer()
        prompt = healer._build_prompt(
            "broken text",
            output_format="line1\nline2",
            additional_instructions="Be careful",
            extraction_fields={"id": "ID field", "name": "Name field"}
        )
        
        assert "Required output format:\nline1\nline2" in prompt
        assert "Additional instructions:\nBe careful" in prompt
        assert "Extract the following fields:" in prompt
        assert "- id: ID field" in prompt
        assert "- name: Name field" in prompt