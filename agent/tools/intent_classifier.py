from typing import Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from agent.state import IntentType


class IntentClassifier:
    """Classifies user intent for routing"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    def classify_intent(self, user_message: str, has_image: bool = False) -> str:
        """Classify user intent based on message content"""
        
        if has_image:
            return IntentType.IMAGE_SEARCH
        
        # Use LLM to classify intent
        system_prompt = """You are an intent classifier for a commerce shopping assistant.
        
        Classify the user's message into one of these categories:
        1. "conversation" - General greetings, questions about capabilities, small talk
        2. "text_search" - Product recommendations, searches, shopping requests  
        3. "product_info" - Questions about specific products already mentioned
        
        Examples:
        - "Hello" -> conversation
        - "What can you do?" -> conversation
        - "Recommend running shoes" -> text_search
        - "Find me a t-shirt" -> text_search
        - "Tell me more about this product" -> product_info
        - "What's the price of the iPhone?" -> text_search
        - "How much does it cost?" -> product_info
        - "What colors does it come in?" -> product_info
        - "Tell me more about them" -> product_info
        - "What's the price for them?" -> product_info
        - "How much are they?" -> product_info
        
        Respond with ONLY the category name, nothing else."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Classify this message: '{user_message}'")
        ]
        
        try:
            response = self.llm.invoke(messages)
            intent = response.content.strip().lower()
            
            # Validate intent
            valid_intents = [IntentType.CONVERSATION, IntentType.TEXT_SEARCH, IntentType.PRODUCT_INFO]
            if intent in valid_intents:
                return intent
            else:
                # Default fallback
                return IntentType.CONVERSATION
                
        except Exception as e:
            print(f"Intent classification error: {e}")
            return IntentType.CONVERSATION


def classify_user_intent(user_message: str, has_image: bool = False) -> str:
    """Tool function for intent classification"""
    classifier = IntentClassifier()
    return classifier.classify_intent(user_message, has_image)