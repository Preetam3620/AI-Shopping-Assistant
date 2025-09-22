from typing import Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from agent.state import AgentState


class ConversationHandler:
    """Handles general conversation and greetings"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
    
    def handle_conversation(self, state: AgentState) -> Dict[str, Any]:
        """Handle general conversation"""
        
        # Get the latest user message
        latest_message = state["messages"][-1].content if state["messages"] else ""
        
        system_prompt = """You are Rufus, a friendly AI-powered shopping assistant for a commerce website.
        
        Your capabilities:
        - Answer general questions about yourself and your features
        - Have friendly conversations with users
        - Help users understand what you can do
        - Recommend products based on text descriptions
        - Search for products using uploaded images
        - Provide detailed product information
        
        Keep responses conversational, helpful, and brief. Always be ready to help with shopping needs.
        
        Available product categories include:
        - Footwear (running shoes, casual shoes)
        - Clothing (t-shirts, jeans, jackets, activewear)  
        - Electronics (smartphones, headphones)
        - Accessories (water bottles, bags)
        
        When users ask what you can do, mention you can help find products through text descriptions or image uploads."""
        
        # Use full conversation history for context
        messages = [SystemMessage(content=system_prompt)]
        messages.extend(state["messages"])  # Add full conversation history
        
        try:
            response = self.llm.invoke(messages)
            ai_message = AIMessage(content=response.content)
            
            return {
                "messages": [ai_message],
                "user_intent": "conversation"
            }
            
        except Exception as e:
            error_message = AIMessage(content="I'm sorry, I encountered an error. How else can I help you today?")
            return {
                "messages": [error_message],
                "user_intent": "conversation"
            }


def conversation_node(state: AgentState) -> Dict[str, Any]:
    """Node function for handling conversations"""
    handler = ConversationHandler()
    result = handler.handle_conversation(state)
    
    # Preserve existing state while updating with new messages
    updated_state = dict(state)
    updated_state.update(result)
    
    return updated_state