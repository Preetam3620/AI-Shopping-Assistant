from typing import List, Dict, Any, Optional
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from utils.catalog import ProductCatalog


class ProductSearchTool:
    """Tool for searching and recommending products"""
    
    def __init__(self):
        self.catalog = ProductCatalog()
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    def search_products(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Search for products based on text query"""
        # Extract search parameters using LLM
        search_params = self._extract_search_parameters(query)
        
        # Start with category-focused search (most precise)
        results = []
        primary_category = search_params.get('category')
        
        # 1. Category-based search (highest priority)
        if primary_category:
            category_results = self.catalog.search_by_category(
                primary_category, 
                search_params.get('subcategory')
            )
            results.extend(category_results)
        
        # 2. Direct text search in product names and descriptions
        text_results = self.catalog.text_search(query)
        results.extend(text_results)
        
        # 3. Brand search (only if category matches or no category specified)
        if search_params.get('brand'):
            brand_results = self.catalog.search_by_brand(search_params['brand'])
            if primary_category:
                # Filter brand results by category
                brand_results = [p for p in brand_results if p.get('category') == primary_category]
            results.extend(brand_results)
        
        # 4. Use case search (only within same category or if no category specified)
        if search_params.get('use_case'):
            use_case_results = self.catalog.search_by_use_case(search_params['use_case'])
            if primary_category:
                # Filter use case results by category to avoid cross-category suggestions
                use_case_results = [p for p in use_case_results if p.get('category') == primary_category]
            results.extend(use_case_results)
        
        # 5. Price range search (only within same category if specified)
        if search_params.get('price_min') or search_params.get('price_max'):
            price_results = self.catalog.search_by_price_range(
                search_params.get('price_min', 0),
                search_params.get('price_max', float('inf'))
            )
            if primary_category:
                # Filter price results by category
                price_results = [p for p in price_results if p.get('category') == primary_category]
            results.extend(price_results)
        
        # Remove duplicates and rank results
        unique_results = self._remove_duplicates(results)
        ranked_results = self._rank_results(unique_results, query, search_params)
        
        return ranked_results[:max_results]
    
    def _extract_search_parameters(self, query: str) -> Dict[str, Any]:
        """Extract search parameters from natural language query"""
        system_prompt = """Extract search parameters from the user's product search query.
        
        Return a JSON object with these possible fields:
        - category: clothing, footwear, electronics, accessories
        - subcategory: t_shirts, jeans, jackets, running_shoes, smartphones, etc.
        - brand: nike, adidas, apple, sony, etc.
        - use_case: running, gym, casual_wear, sports, work, etc.
        - price_min: minimum price (number)
        - price_max: maximum price (number)
        - color: specific color preference
        - size: specific size preference
        
        Only include fields that are clearly mentioned or implied in the query.
        
        Examples:
        "running shoes" -> {"category": "footwear", "subcategory": "running_shoes", "use_case": "running"}
        "nike t-shirt for sports" -> {"category": "clothing", "subcategory": "t_shirts", "brand": "nike", "use_case": "sports"}
        "cheap headphones under $100" -> {"category": "electronics", "subcategory": "headphones", "price_max": 100}
        """
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Extract parameters from: '{query}'")
        ]
        
        try:
            response = self.llm.invoke(messages)
            # Parse JSON response
            import json
            
            # Try to extract JSON from response content
            content = response.content.strip()
            
            # Handle cases where LLM might wrap JSON in code blocks
            if content.startswith('```json'):
                content = content.replace('```json', '').replace('```', '').strip()
            elif content.startswith('```'):
                content = content.replace('```', '').strip()
            
            params = json.loads(content)
            return params
        except Exception as e:
            print(f"Parameter extraction error: {e}")
            # Fallback: simple keyword detection for common cases
            query_lower = query.lower()
            fallback_params = {}
            
            # Detect brand
            brands = ['nike', 'adidas', 'apple', 'sony', 'levis', 'north face', 'yeti', 'under armour']
            for brand in brands:
                if brand in query_lower:
                    fallback_params['brand'] = brand.title()
                    break
            
            # Detect category keywords
            if any(word in query_lower for word in ['shoe', 'sneaker', 'boot']):
                fallback_params['category'] = 'footwear'
            elif any(word in query_lower for word in ['shirt', 'tshirt', 't-shirt', 'jean', 'jacket', 'clothing']):
                fallback_params['category'] = 'clothing'
            elif any(word in query_lower for word in ['phone', 'headphone', 'electronic']):
                fallback_params['category'] = 'electronics'
            elif any(word in query_lower for word in ['bottle', 'accessory']):
                fallback_params['category'] = 'accessories'
            
            return fallback_params
    
    def _remove_duplicates(self, products: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate products from results"""
        seen_ids = set()
        unique_products = []
        
        for product in products:
            product_id = product.get('id')
            if product_id and product_id not in seen_ids:
                seen_ids.add(product_id)
                unique_products.append(product)
        
        return unique_products
    
    def _rank_results(self, products: List[Dict[str, Any]], query: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Rank products by relevance"""
        query_lower = query.lower()
        
        def calculate_score(product):
            score = 0
            
            # Category match gets highest priority (prevents cross-category suggestions)
            if params.get('category') and params['category'].lower() == product.get('category', '').lower():
                score += 15
            
            # Exact name match gets very high score
            if query_lower in product.get('name', '').lower():
                score += 12
            
            # Subcategory match (very specific)
            if params.get('subcategory') and params['subcategory'].lower() == product.get('subcategory', '').lower():
                score += 10
            
            # Brand match
            if params.get('brand') and params['brand'].lower() == product.get('brand', '').lower():
                score += 8
            
            # Use case match (but only if in same category or no category specified)
            if params.get('use_case'):
                use_cases = product.get('use_cases', [])
                if any(params['use_case'].lower() in uc.lower() for uc in use_cases):
                    # Lower score if it's cross-category use case match
                    if params.get('category') and params['category'].lower() != product.get('category', '').lower():
                        score += 2  # Reduced score for cross-category
                    else:
                        score += 6
            
            # Tag relevance
            product_tags = product.get('tags', [])
            query_words = query_lower.split()
            for word in query_words:
                if any(word in tag.lower() for tag in product_tags):
                    score += 2
            
            # Description relevance
            if query_lower in product.get('description', '').lower():
                score += 3
            
            return score
        
        # Sort by score descending
        ranked_products = sorted(products, key=calculate_score, reverse=True)
        return ranked_products


def search_products_tool(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Tool function for product search"""
    search_tool = ProductSearchTool()
    return search_tool.search_products(query, max_results)