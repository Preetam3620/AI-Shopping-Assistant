from typing import TypedDict, Annotated, Optional, List, Dict, Any
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State for the Rufus Commerce Agent"""
    messages: Annotated[List[AnyMessage], add_messages]
    user_intent: Optional[str]  # 'conversation', 'text_search', 'image_search'
    product_context: Optional[Dict[str, Any]]  # Currently focused product
    search_results: Optional[List[Dict[str, Any]]]  # Product search results
    uploaded_image: Optional[str]  # Path to uploaded image for analysis


# Intent types
class IntentType:
    CONVERSATION = "conversation"
    TEXT_SEARCH = "text_search" 
    IMAGE_SEARCH = "image_search"
    PRODUCT_INFO = "product_info"