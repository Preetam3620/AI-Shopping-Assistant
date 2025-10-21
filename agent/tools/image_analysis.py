import base64
import os
from typing import Dict, Any, List, Optional
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from agent.tools.vector_product_search import VectorProductSearch


class ImageAnalyzer:
    """Analyzes product images and performs visual search"""

    def __init__(self):
        self.vision_llm = ChatOpenAI(model="gpt-4o")
        self.vector_search = VectorProductSearch()
    
    def analyze_image(self, image_path: str) -> Dict[str, Any]:
        """Analyze an uploaded image to extract product features"""
        try:
            # Read and encode image
            with open(image_path, "rb") as image_file:
                image_bytes = image_file.read()
            image_base64 = base64.b64encode(image_bytes).decode("utf-8")
            
            # Create analysis prompt
            system_prompt = """You are an expert product image analyzer. Analyze the uploaded image and extract detailed information about any products shown.

Return a JSON object with the following structure:
{
    "products_detected": [
        {
            "type": "product category (e.g., shoes, shirt, phone)",
            "brand": "brand name if visible",
            "color": "primary color",
            "style": "style description",
            "features": ["list", "of", "notable", "features"],
            "use_case": "intended use (e.g., running, casual, formal)",
            "material": "material if identifiable",
            "text_visible": "any text/logos visible"
        }
    ],
    "search_terms": ["relevant", "search", "keywords"],
    "description": "Natural language description of the product(s)"
}

If multiple products are visible, include all of them. Be as specific as possible with colors, styles, and features."""
            
            message = [
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": system_prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        }
                    ]
                )
            ]
            
            response = self.vision_llm.invoke(message)
            
            # Parse JSON response
            import json
            try:
                # Clean the response content by removing markdown code blocks
                content = response.content.strip()
                if content.startswith('```json'):
                    content = content[7:]  # Remove ```json
                if content.endswith('```'):
                    content = content[:-3]  # Remove ```
                content = content.strip()
                
                analysis_result = json.loads(content)
                return analysis_result
            except json.JSONDecodeError:
                # Fallback if JSON parsing fails
                return {
                    "products_detected": [],
                    "search_terms": [],
                    "description": response.content
                }
                
        except Exception as e:
            print(f"Image analysis error: {e}")
            return {
                "products_detected": [],
                "search_terms": [],
                "description": "I couldn't analyze the image. Please try uploading a different image."
            }
    
    def find_similar_products(self, analysis_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Find similar products in catalog based on image analysis using Pinecone vector search"""

        # Build a comprehensive search query from the image analysis
        search_query_parts = []

        # Extract information from detected products
        detected_products = analysis_result.get("products_detected", [])
        for product in detected_products:
            product_type = product.get("type", "")
            brand = product.get("brand", "")
            color = product.get("color", "")
            style = product.get("style", "")
            use_case = product.get("use_case", "")
            features = product.get("features", [])

            # Build descriptive query
            if product_type:
                search_query_parts.append(product_type)
            if brand:
                search_query_parts.append(brand)
            if color:
                search_query_parts.append(color)
            if style:
                search_query_parts.append(style)
            if use_case:
                search_query_parts.append(f"for {use_case}")
            if features:
                search_query_parts.extend(features[:3])  # Top 3 features

        # Add search terms
        search_terms = analysis_result.get("search_terms", [])
        search_query_parts.extend(search_terms)

        # Fallback to description if no specific terms
        if not search_query_parts:
            description = analysis_result.get("description", "")
            search_query_parts.append(description)

        # Combine into natural language query for semantic search
        search_query = " ".join(search_query_parts)

        # Use Pinecone vector search for semantic matching
        search_results = self.vector_search.search_products(
            query=search_query,
            max_results=10  # Get more results for re-ranking
        )

        # Re-rank by visual similarity to detected features
        ranked_results = self._rank_by_visual_similarity(search_results, analysis_result)

        return ranked_results[:5]  # Return top 5 matches
    
    def _remove_duplicates(self, products: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate products"""
        seen_ids = set()
        unique_products = []
        
        for product in products:
            product_id = product.get('id')
            if product_id and product_id not in seen_ids:
                seen_ids.add(product_id)
                unique_products.append(product)
        
        return unique_products
    
    def _rank_by_visual_similarity(self, products: List[Dict[str, Any]], analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Rank products by visual similarity to analyzed image"""
        detected_products = analysis.get("products_detected", [])
        
        if not detected_products:
            return products
        
        # Get primary detected product characteristics
        primary_product = detected_products[0] if detected_products else {}
        detected_color = primary_product.get("color", "").lower()
        detected_type = primary_product.get("type", "").lower()
        detected_brand = primary_product.get("brand", "").lower()
        detected_use_case = primary_product.get("use_case", "").lower()
        
        def calculate_similarity_score(product):
            score = 0
            
            # Brand match (highest weight)
            if detected_brand and detected_brand in product.get("brand", "").lower():
                score += 10
            
            # Product type/category match
            product_name = product.get("name", "").lower()
            product_category = product.get("category", "").lower()
            product_subcategory = product.get("subcategory", "").lower()
            
            if detected_type in product_name or detected_type in product_category or detected_type in product_subcategory:
                score += 8
            
            # Color match
            product_colors = [c.lower() for c in product.get("colors", [])]
            if detected_color and any(detected_color in color for color in product_colors):
                score += 6
            
            # Use case match
            product_use_cases = [uc.lower() for uc in product.get("use_cases", [])]
            if detected_use_case and any(detected_use_case in uc for uc in product_use_cases):
                score += 5
            
            # Tag relevance
            product_tags = [tag.lower() for tag in product.get("tags", [])]
            search_terms = [term.lower() for term in analysis.get("search_terms", [])]
            for term in search_terms:
                if any(term in tag for tag in product_tags):
                    score += 2
            
            return score
        
        # Sort by similarity score
        ranked_products = sorted(products, key=calculate_similarity_score, reverse=True)
        return ranked_products


def analyze_product_image(image_path: str) -> Dict[str, Any]:
    """Tool function for image analysis"""
    analyzer = ImageAnalyzer()
    return analyzer.analyze_image(image_path)


def find_products_by_image(image_path: str) -> List[Dict[str, Any]]:
    """Tool function to find products similar to uploaded image"""
    analyzer = ImageAnalyzer()
    analysis = analyzer.analyze_image(image_path)
    return analyzer.find_similar_products(analysis)