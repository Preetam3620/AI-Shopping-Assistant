from typing import Dict, Any, Literal, List
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import AnyMessage
from agent.state import AgentState, IntentType
from agent.nodes.conversation_handler import conversation_node
from agent.nodes.text_search_handler import text_search_node
from agent.nodes.image_search_handler import image_search_node
from agent.tools.intent_classifier import classify_user_intent


class RufusCommerceAgent:
    """Main Rufus Commerce Agent using LangGraph"""
    
    def __init__(self):
        self.graph = self._build_graph()
        self._last_search_results = None  # Track search results across conversations
        self._last_product_context = None  # Track product context across conversations
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("intent_classifier", self._intent_classification_node)
        workflow.add_node("conversation_handler", conversation_node)
        workflow.add_node("text_search_handler", text_search_node)
        workflow.add_node("image_search_handler", image_search_node)
        
        # Set entry point
        workflow.add_edge(START, "intent_classifier")
        
        # Add conditional routing from intent classifier
        workflow.add_conditional_edges(
            "intent_classifier",
            self._route_by_intent,
            {
                IntentType.CONVERSATION: "conversation_handler",
                IntentType.TEXT_SEARCH: "text_search_handler", 
                IntentType.IMAGE_SEARCH: "image_search_handler",
                IntentType.PRODUCT_INFO: "text_search_handler"  # Route product info to text search
            }
        )
        
        # All handlers go to END
        workflow.add_edge("conversation_handler", END)
        workflow.add_edge("text_search_handler", END)
        workflow.add_edge("image_search_handler", END)
        
        return workflow.compile()
    
    def _intent_classification_node(self, state: AgentState) -> Dict[str, Any]:
        """Node that classifies user intent"""
        if not state["messages"]:
            return {"user_intent": IntentType.CONVERSATION}
        
        latest_message = state["messages"][-1].content
        has_image = bool(state.get("uploaded_image"))
        
        # Classify intent
        intent = classify_user_intent(latest_message, has_image)
        
        # Update state with classified intent
        updated_state = dict(state)
        updated_state["user_intent"] = intent

        return updated_state
    
    def _route_by_intent(self, state: AgentState) -> str:
        """Route to appropriate handler based on intent"""
        intent = state.get("user_intent", IntentType.CONVERSATION)
        
        if intent == IntentType.CONVERSATION:
            return IntentType.CONVERSATION
        elif intent == IntentType.TEXT_SEARCH or intent == IntentType.PRODUCT_INFO:
            return IntentType.TEXT_SEARCH
        elif intent == IntentType.IMAGE_SEARCH:
            return IntentType.IMAGE_SEARCH
        else:
            # Default fallback
            return IntentType.CONVERSATION
    
    def chat(self, message: str, image_path: str = None) -> Dict[str, Any]:
        """Main chat interface"""
        from langchain_core.messages import HumanMessage
        
        # Create initial state
        initial_state = {
            "messages": [HumanMessage(content=message)],
            "user_intent": None,
            "product_context": None,
            "search_results": None,
            "uploaded_image": image_path
        }

        # # TBD: Print initial state to txt file
        # with open("state_before.txt", "w", encoding="utf-8") as f:
        #     f.write(str(initial_state))

        # Short, easily removable logging for LLM input
        # i = getattr(self, "_state_before_idx", 0)
        # with open(f"state_before_{i}.txt", "w", encoding="utf-8") as f:
        #     f.write(str(initial_state))
        # self._state_before_idx = i + 1

        # Run the graph
        result = self.graph.invoke(initial_state)
        
        return result
    
    def chat_with_history(self, messages: List[AnyMessage], image_path: str = None) -> Dict[str, Any]:
        """Chat interface with full conversation history"""
        
        # Get latest user message
        latest_message = messages[-1].content if messages else ""
        
        # Determine if this is a new search or product-specific question
        is_new_search = self._is_new_search_request(latest_message) or image_path is not None
        
        # Get existing context from previous state
        existing_search_results = self._last_search_results
        existing_product_context = self._last_product_context
        
        # Create initial state with full message history
        initial_state = {
            "messages": messages,  # Full conversation history
            "user_intent": None,
            "product_context": None if is_new_search else existing_product_context,
            "search_results": None if is_new_search else existing_search_results,
            "uploaded_image": image_path
        }

        # Run the graph
        result = self.graph.invoke(initial_state)
        
        # Post-process result for product context management
        final_result = self._manage_product_context(result, latest_message, is_new_search)
        
        # Store state for next conversation
        self._last_search_results = final_result.get("search_results")
        self._last_product_context = final_result.get("product_context")
        
        return final_result
    
    def stream_chat(self, message: str, image_path: str = None):
        """Streaming chat interface"""
        from langchain_core.messages import HumanMessage
        
        # Create initial state
        initial_state = {
            "messages": [HumanMessage(content=message)],
            "user_intent": None,
            "product_context": None,
            "search_results": None,
            "uploaded_image": image_path
        }
        
        # Stream the graph execution
        for chunk in self.graph.stream(initial_state):
            yield chunk
    
    def _is_new_search_request(self, message: str) -> bool:
        """Detect if message is requesting new product search"""
        search_keywords = [
            "find", "search", "recommend", "show me", "looking for", 
            "need", "want", "get me", "help me find"
        ]
        message_lower = message.lower()
        return any(keyword in message_lower for keyword in search_keywords)

    def _extract_product_from_context(self, message: str, search_results: list) -> dict:
        """Extract specific product user is asking about"""
        message_lower = message.lower()
        
        # Check for brand mentions
        for product in search_results:
            brand = product.get('brand', '').lower()
            if brand and brand in message_lower:
                return product
        
        # Check for product name keywords
        for product in search_results:
            name_words = product.get('name', '').lower().split()
            for word in name_words:
                if len(word) > 3 and word in message_lower:
                    return product
        
        return None

    def _manage_product_context(self, result: Dict[str, Any], user_message: str, is_new_search: bool) -> Dict[str, Any]:
        """Manage product context based on conversation flow"""
        
        # Case 1: New search with results - clear product context, keep new search results
        if is_new_search and result.get("search_results"):
            result["product_context"] = None
            result["search_results"] = result.get("search_results")
            return result
        
        # Case 2: New search with no results - clear both contexts
        if is_new_search and not result.get("search_results"):
            result["product_context"] = None
            result["search_results"] = None
            return result
        
        # Case 3: Conversation (not new search) - check for product-specific questions
        if not is_new_search and self._last_search_results:
            # Preserve existing search results
            result["search_results"] = self._last_search_results
            
            # If we already have product_context, keep using it for follow-up questions
            if self._last_product_context:
                result["product_context"] = self._last_product_context  # Just preserve existing
            else:
                # Only try to extract new product if no existing context
                specific_product = self._extract_product_from_context(user_message, self._last_search_results)
                if specific_product:
                    result["product_context"] = specific_product
        
        return result