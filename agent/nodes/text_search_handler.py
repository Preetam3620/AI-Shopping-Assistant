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
        
        # Search for products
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


def text_search_node(state: AgentState) -> Dict[str, Any]:
    """Node function for text-based product search"""
    handler = TextSearchHandler()

    result = handler.handle_text_search(state)
    
    # Preserve existing state while updating with new data
    updated_state = dict(state)
    updated_state.update(result)

    return updated_state