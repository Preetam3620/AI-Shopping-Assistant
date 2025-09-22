from typing import Dict, Any, List
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from agent.state import AgentState
from agent.tools.advanced_product_search import AdvancedProductSearch


class TextSearchHandler:
    """Handles text-based product search and recommendations"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.3)
        self.search_tool = AdvancedProductSearch()
    
    def handle_text_search(self, state: AgentState) -> Dict[str, Any]:
        """Handle text-based product search"""

        # Get the latest user message
        latest_message = state["messages"][-1].content if state["messages"] else ""

        # Check if we have existing search results and this might be a follow-up question
        existing_search_results = state.get("search_results", [])
        existing_product_context = state.get("product_context")

        # If we have existing results and the query seems like a follow-up, handle differently
        if existing_search_results and self._is_followup_question(latest_message):
            return self._handle_followup_question(latest_message, existing_search_results, existing_product_context, state)

        # Otherwise, perform new product search
        products = self.search_tool.search_products(latest_message)
        
        if not products:
            # No products found
            ai_message = AIMessage(
                content="I couldn't find any products matching your request. Could you try describing what you're looking for differently? For example, you could mention the product category, brand, or intended use."
            )
            return {
                "messages": [ai_message],
                "search_results": [],
                "user_intent": "text_search"
            }
        
        # Generate response with product recommendations
        response_content = self._generate_product_response(latest_message, products)
        ai_message = AIMessage(content=response_content)
        
        return {
            "messages": [ai_message],
            "search_results": products,
            "user_intent": "text_search"
        }
    
    def _generate_product_response(self, user_query: str, products: List[Dict[str, Any]]) -> str:
        """Generate a natural response with product recommendations"""
        
        # Format products for LLM with search reasons
        product_info = []
        for i, product in enumerate(products, 1):
            # Get search reasons if available
            reasons = product.get('search_reasons', [])
            reasons_text = f"\n   Why recommended: {', '.join(reasons)}" if reasons else ""
            
            info = f"""{i}. {product['name']} by {product['brand']} - ${product['price']}
   Description: {product['description']}
   Perfect for: {', '.join(product.get('use_cases', []))}
   Available colors: {', '.join(product.get('colors', []))}{reasons_text}"""
            product_info.append(info)
        
        products_text = "\n\n".join(product_info)
        
        # Determine the primary category of search results
        primary_category = None
        if products:
            primary_category = products[0].get('category', '').replace('_', ' ')
        
        system_prompt = f"""You are Rufus, a helpful shopping assistant. The user searched for products and you found these matches:

{products_text}

Generate a helpful, conversational response that:
1. Acknowledges their specific request
2. Presents ONLY the products shown above - do not suggest products from other categories
3. Highlights key features and benefits of the matched products
4. If multiple products are shown, help them compare within the same category
5. Offers to provide more details about any specific product
6. IMPORTANT: Stay focused on {primary_category if primary_category else 'the requested category'} - do not recommend items from other product categories

Keep the tone friendly and helpful, like a knowledgeable store associate who understands exactly what the customer is looking for."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"User query: '{user_query}'")
        ]
        
        try:
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            print(f"Response generation error: {e}")
            return f"I found {len(products)} products for you, but I'm having trouble describing them right now. Would you like me to try again?"

    def _is_followup_question(self, message: str) -> bool:
        """Detect if message is a follow-up question about existing products"""
        followup_indicators = [
            "price", "cost", "much", "colors", "sizes", "features",
            "them", "it", "this", "that", "these", "those",
            "more info", "tell me more", "details", "available"
        ]
        message_lower = message.lower()
        return any(indicator in message_lower for indicator in followup_indicators)

    def _handle_followup_question(self, question: str, search_results: list, product_context: dict, state: AgentState) -> Dict[str, Any]:
        """Handle follow-up questions about existing search results"""

        # Use conversation history for context
        conversation_history = state.get("messages", [])

        # Focus on specific product if we have product_context, otherwise use all search results
        target_products = [product_context] if product_context else search_results[:3]  # Limit to top 3

        # Generate response using conversation context
        response_content = self._generate_followup_response(question, target_products, conversation_history)
        ai_message = AIMessage(content=response_content)

        return {
            "messages": [ai_message],
            "search_results": search_results,  # Preserve existing results
            "product_context": product_context,  # Preserve product context
            "user_intent": "text_search"
        }

    def _generate_followup_response(self, question: str, products: list, conversation_history: list) -> str:
        """Generate response for follow-up questions using conversation context"""

        # Format products for context
        products_info = []
        for product in products:
            info = f"- {product['name']} by {product['brand']} - ${product['price']}"
            if 'colors' in product:
                info += f"\n  Colors: {', '.join(product['colors'])}"
            if 'sizes' in product:
                info += f"\n  Sizes: {', '.join(product['sizes'])}"
            if 'features' in product:
                info += f"\n  Features: {', '.join(product['features'])}"
            products_info.append(info)

        products_text = "\n\n".join(products_info)

        # Create conversation context for LLM
        system_prompt = f"""You are Rufus, a helpful shopping assistant. The user is asking a follow-up question about products we discussed.

Current products in focus:
{products_text}

Answer the user's follow-up question naturally, using the product information above.
Be conversational and helpful, as if continuing an ongoing conversation about these products."""

        # Include recent conversation history for context
        messages = [SystemMessage(content=system_prompt)]
        messages.extend(conversation_history[-6:])  # Last 6 messages for context

        try:
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            print(f"Followup response generation error: {e}")
            return "I'm having trouble accessing the product details right now. Could you please rephrase your question?"


def text_search_node(state: AgentState) -> Dict[str, Any]:
    """Node function for text-based product search"""
    handler = TextSearchHandler()

    result = handler.handle_text_search(state)
    
    # Preserve existing state while updating with new data
    updated_state = dict(state)
    updated_state.update(result)

    return updated_state