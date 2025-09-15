from typing import Dict, Any, List
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from agent.state import AgentState
from agent.tools.image_analysis import ImageAnalyzer


class ImageSearchHandler:
    """Handles image-based product search"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.3)
        self.image_analyzer = ImageAnalyzer()
    
    def handle_image_search(self, state: AgentState) -> Dict[str, Any]:
        """Handle image-based product search"""
        
        image_path = state.get("uploaded_image")
        user_message = state["messages"][-1].content if state["messages"] else ""
        
        if not image_path:
            ai_message = AIMessage(
                content="I don't see an image to analyze. Please upload an image of a product you're interested in, and I'll help you find similar items in our catalog."
            )
            return {
                "messages": [ai_message],
                "search_results": [],
                "user_intent": "image_search"
            }
        
        try:
            # Analyze the uploaded image
            analysis_result = self.image_analyzer.analyze_image(image_path)
            
            # Find similar products
            similar_products = self.image_analyzer.find_similar_products(analysis_result)
            
            if not similar_products:
                # No similar products found
                ai_message = AIMessage(
                    content=f"I analyzed your image and detected: {analysis_result.get('description', 'a product')}, but I couldn't find similar items in our catalog. Try searching with text descriptions instead, or upload a different image."
                )
                return {
                    "messages": [ai_message],
                    "search_results": [],
                    "user_intent": "image_search"
                }
            
            # Generate response with visual search results
            response_content = self._generate_image_search_response(
                user_message, analysis_result, similar_products
            )
            ai_message = AIMessage(content=response_content)
            
            return {
                "messages": [ai_message],
                "search_results": similar_products,
                "user_intent": "image_search"
            }
            
        except Exception as e:
            print(f"Image search error: {e}")
            ai_message = AIMessage(
                content="I had trouble analyzing your image. Please try uploading a clear, well-lit photo of the product you're interested in."
            )
            return {
                "messages": [ai_message],
                "search_results": [],
                "user_intent": "image_search"
            }
    
    def _generate_image_search_response(
        self, 
        user_query: str, 
        analysis: Dict[str, Any], 
        products: List[Dict[str, Any]]
    ) -> str:
        """Generate response for image search results"""
        
        # Format analysis results
        detected_products = analysis.get("products_detected", [])
        image_description = analysis.get("description", "")
        
        detection_info = ""
        if detected_products:
            product_details = []
            for product in detected_products:
                details = f"- {product.get('type', 'Product')}"
                if product.get('brand'):
                    details += f" by {product['brand']}"
                if product.get('color'):
                    details += f" in {product['color']}"
                if product.get('style'):
                    details += f" ({product['style']} style)"
                product_details.append(details)
            detection_info = "\n".join(product_details)
        else:
            detection_info = f"- {image_description}"
        
        # Format product recommendations
        product_info = []
        for i, product in enumerate(products, 1):
            info = f"""{i}. {product['name']} by {product['brand']} - ${product['price']}
   {product['description']}
   Colors: {', '.join(product.get('colors', []))}
   Perfect for: {', '.join(product.get('use_cases', []))}"""
            product_info.append(info)
        
        products_text = "\n\n".join(product_info)
        
        system_prompt = f"""You are Rufus, a helpful shopping assistant. The user uploaded an image and you analyzed it.

Image Analysis Results:
{detection_info}

Based on this analysis, you found these similar products in the catalog:

{products_text}

Generate a helpful response that:
1. Acknowledges what you detected in their image
2. Explains how the recommended products are similar
3. Highlights key features and benefits of the recommendations
4. Offers to help with more details or different options

Keep the tone friendly and conversational, like a knowledgeable store associate who just helped them find similar products."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"User message with image: '{user_query}'")
        ]
        
        try:
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            print(f"Response generation error: {e}")
            return f"I found {len(products)} similar products based on your image, but I'm having trouble describing them right now. Would you like me to try again?"


def image_search_node(state: AgentState) -> Dict[str, Any]:
    """Node function for image-based product search"""
    handler = ImageSearchHandler()
    result = handler.handle_image_search(state)
    
    # Preserve existing state while updating with new data
    updated_state = dict(state)
    updated_state.update(result)
    
    return updated_state