"""
Self-healing text module for LLM-Utils.

This module provides functionality to correct malformed text using LLMs.
"""

import os
import logging
from typing import Optional, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)


class TextHealer:
    """
    A class for healing malformed text using LLMs.
    
    This class provides a flexible interface for correcting text formatting
    and structure issues using various LLM models.
    """
    
    def __init__(
        self,
        model_name: str = "openai/gpt-4o-mini",
        api_base: str = "https://openrouter.ai/api/v1",
        api_key: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize the TextHealer with LLM configuration.
        
        Args:
            model_name: The name of the model to use
            api_base: The API base URL
            api_key: The API key (defaults to OPENROUTER_API_KEY env var)
            **kwargs: Additional arguments to pass to ChatOpenAI
        """
        self.model_name = model_name
        self.api_base = api_base
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self.llm_kwargs = kwargs
        
        if not self.api_key:
            raise ValueError(
                "API key must be provided either directly or via OPENROUTER_API_KEY environment variable"
            )
        
        self._init_llm()
    
    def _init_llm(self):
        """Initialize the LLM client."""
        self.llm = ChatOpenAI(
            model_name=self.model_name,
            openai_api_base=self.api_base,
            openai_api_key=self.api_key,
            **self.llm_kwargs
        )
    
    def heal_text(
        self,
        broken_text: str,
        output_format: Optional[str] = None,
        additional_instructions: Optional[str] = None,
        extraction_fields: Optional[Dict[str, str]] = None
    ) -> str:
        """
        Heal malformed text by correcting its structure and formatting.
        
        Args:
            broken_text: The malformed text to heal
            output_format: Optional description of the desired output format
            additional_instructions: Optional additional instructions for the LLM
            extraction_fields: Optional dict of field_name -> description for structured extraction
        
        Returns:
            The healed text
        
        Raises:
            Exception: If the LLM call fails
        """
        prompt = self._build_prompt(
            broken_text,
            output_format,
            additional_instructions,
            extraction_fields
        )
        
        logger.info(f"Attempting to heal text with model: {self.model_name}...")
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            healed_text = response.content
            logger.info("Text healing successful.")
            return healed_text
        except Exception as e:
            logger.error(f"Text healing failed. Error: {e}")
            raise
    
    def _build_prompt(
        self,
        broken_text: str,
        output_format: Optional[str] = None,
        additional_instructions: Optional[str] = None,
        extraction_fields: Optional[Dict[str, str]] = None
    ) -> str:
        """Build the prompt for the LLM."""
        prompt_parts = [
            "Your task is to correct the formatting and structure of the text provided below."
        ]
        
        if output_format:
            prompt_parts.append(f"\nRequired output format:\n{output_format}")
        
        if extraction_fields:
            fields_desc = "\n".join(
                f"- {field}: {desc}" for field, desc in extraction_fields.items()
            )
            prompt_parts.append(f"\nExtract the following fields:\n{fields_desc}")
        
        if additional_instructions:
            prompt_parts.append(f"\nAdditional instructions:\n{additional_instructions}")
        
        prompt_parts.extend([
            "\nIMPORTANT: Return ONLY the corrected text without any extra explanations, "
            "conversation, or markdown formatting.",
            f"\nHere is the text to fix:\n{broken_text}"
        ])
        
        return "\n".join(prompt_parts)


def heal_text(
    broken_text: str,
    model_name: str = "openai/gpt-4o-mini",
    output_format: Optional[str] = None,
    additional_instructions: Optional[str] = None,
    extraction_fields: Optional[Dict[str, str]] = None,
    **kwargs
) -> str:
    """
    Convenience function to heal malformed text using default settings.
    
    Args:
        broken_text: The malformed text to heal
        model_name: The name of the model to use
        output_format: Optional description of the desired output format
        additional_instructions: Optional additional instructions for the LLM
        extraction_fields: Optional dict of field_name -> description for structured extraction
        **kwargs: Additional arguments to pass to TextHealer
    
    Returns:
        The healed text
    
    Example:
        >>> heal_text("id: 123 ans: forty two", output_format="id: <number>\\nanswer: <text>")
        "id: 123\\nanswer: forty two"
    """
    healer = TextHealer(model_name=model_name, **kwargs)
    return healer.heal_text(
        broken_text,
        output_format=output_format,
        additional_instructions=additional_instructions,
        extraction_fields=extraction_fields
    )