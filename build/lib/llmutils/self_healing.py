import os
import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def heal_llm_output(
    broken_text: str,
    expected_format_instructions: str,
    model_name: str = "openai/gpt-4o-mini",
) -> str:
    """
    Takes malformed text and uses an LLM to correct its structure based on provided instructions.

    Args:
        broken_text: The malformed text to be corrected.
        expected_format_instructions: A string describing the expected output format.
        model_name: The name of the language model to use for healing.

    Returns:
        The healed text, corrected according to the provided format instructions.

    Raises:
        Exception: If the LLM call fails after retries.
    """
    prompt = f"""
Your task is to correct the formatting of the text provided below.
{expected_format_instructions}
You MUST NOT include any extra text, conversation, explanations, or markdown formatting like ```.
Only return the text in the specified format.

Here is the text to fix:
{broken_text}
"""

    logger.info(f"Attempting to heal LLM output with model: {model_name}...")
    try:
        llm = ChatOpenAI(
            model_name=model_name,
            openai_api_base="https://openrouter.ai/api/v1",
            openai_api_key=os.environ.get("OPENROUTER_API_KEY"),
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        healed_text = response.content
        logger.info("LLM healing call successful.")
        return healed_text
    except Exception as e:
        logger.error(f"LLM healing call failed. Error: {e}")
        # Depending on desired behavior, could return original text or raise
        # For now, re-raising the exception to make it visible if healing fails.
        raise