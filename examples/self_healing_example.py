"""
Example usage of the self-healing text functionality.
"""

import os
from llmutils.self_healing import heal_text, TextHealer

# Make sure to set your API key
# export OPENROUTER_API_KEY="your-api-key-here"

def example_basic_healing():
    """Basic text healing example."""
    print("=== Basic Text Healing ===")
    
    broken_text = "id: 123 ans: forty two"
    healed = heal_text(broken_text)
    
    print(f"Original: {broken_text}")
    print(f"Healed: {healed}")
    print()


def example_with_format():
    """Example with specific output format."""
    print("=== Healing with Output Format ===")
    
    broken_text = "clue 42: the meaning of life"
    healed = heal_text(
        broken_text,
        output_format="clue_id: <number>\nanswer: <text>"
    )
    
    print(f"Original: {broken_text}")
    print(f"Healed: {healed}")
    print()


def example_with_extraction():
    """Example with field extraction."""
    print("=== Healing with Field Extraction ===")
    
    broken_text = "john doe 30 years software engineer"
    healed = heal_text(
        broken_text,
        extraction_fields={
            "name": "Person's full name",
            "age": "Person's age",
            "occupation": "Person's job title"
        }
    )
    
    print(f"Original: {broken_text}")
    print(f"Healed: {healed}")
    print()


def example_with_custom_instructions():
    """Example with custom instructions."""
    print("=== Healing with Custom Instructions ===")
    
    broken_text = "product: laptop price: 999 stock: 15"
    healed = heal_text(
        broken_text,
        output_format="PRODUCT: <name>\nPRICE: $<amount>\nSTOCK: <quantity> units",
        additional_instructions="Always use uppercase for field names and include currency symbol for price"
    )
    
    print(f"Original: {broken_text}")
    print(f"Healed: {healed}")
    print()


def example_with_class():
    """Example using the TextHealer class directly."""
    print("=== Using TextHealer Class ===")
    
    # Create a healer instance with custom model
    healer = TextHealer(model_name="openai/gpt-3.5-turbo")
    
    # Heal multiple texts with the same configuration
    texts = [
        "user123 logged in 2024-01-15",
        "user456 failed login 2024-01-16",
        "user789 logout 2024-01-17"
    ]
    
    for text in texts:
        healed = healer.heal_text(
            text,
            output_format="user_id: <id>\naction: <action>\ndate: <date>"
        )
        print(f"Original: {text}")
        print(f"Healed:\n{healed}")
        print()


if __name__ == "__main__":
    # Check if API key is set
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("Please set OPENROUTER_API_KEY environment variable")
        print("export OPENROUTER_API_KEY='your-api-key-here'")
        exit(1)
    
    # Run examples
    try:
        example_basic_healing()
        example_with_format()
        example_with_extraction()
        example_with_custom_instructions()
        example_with_class()
    except Exception as e:
        print(f"Error running examples: {e}")
        print("Make sure your API key is valid and you have internet connection")