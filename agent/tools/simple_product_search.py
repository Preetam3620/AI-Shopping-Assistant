from typing import List, Dict, Any
from utils.catalog import ProductCatalog


class SimpleProductSearch:
    """Simple, reliable product search without LLM complexity"""
    
    def __init__(self):
        self.catalog = ProductCatalog()
    
    def search_products(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Simple keyword-based product search"""
        query_lower = query.lower().strip()
        
        # Get all products
        all_products = self.catalog.get_all_products()
        scored_products = []
        
        for product in all_products:
            score = self._calculate_simple_score(product, query_lower)
            if score > 0:  # Only include products with some relevance
                scored_products.append((product, score))
        
        # Sort by score (descending) and return top results
        scored_products.sort(key=lambda x: x[1], reverse=True)
        return [product for product, score in scored_products[:max_results]]
    
    def _calculate_simple_score(self, product: Dict[str, Any], query_lower: str) -> int:
        """Calculate relevance score using precise keyword matching"""
        score = 0
        query_words = query_lower.split()
        
        # Check each field for keyword matches
        name = product.get('name', '').lower()
        brand = product.get('brand', '').lower()
        category = product.get('category', '').lower()
        subcategory = product.get('subcategory', '').lower()
        description = product.get('description', '').lower()
        tags = [tag.lower() for tag in product.get('tags', [])]
        
        # Product-specific keywords that must match for high relevance
        product_keywords = {
            'shoes': ['shoe', 'sneaker', 'boot', 'footwear'],
            'shirt': ['shirt', 'tshirt', 't-shirt', 'top'],
            'jeans': ['jean', 'denim', 'pants'],
            'headphones': ['headphone', 'headset', 'audio'],
            'phone': ['phone', 'smartphone', 'mobile'],
            'jacket': ['jacket', 'coat', 'outerwear'],
            'bottle': ['bottle', 'flask', 'hydration']
        }
        
        # Check for direct product type matches first
        has_product_match = False
        for word in query_words:
            # Direct name/subcategory match (highest priority)
            if word in name or word in subcategory:
                score += 20
                has_product_match = True
            
            # Check for product keyword matches
            for product_type, keywords in product_keywords.items():
                if word in keywords:
                    # Check if this product actually matches the type
                    if any(keyword in name or keyword in subcategory or keyword in category for keyword in keywords):
                        score += 15
                        has_product_match = True
            
            # Brand match
            if word == brand.lower():  # Exact brand match
                score += 10
            elif word in brand:
                score += 8
        
        # Only add secondary matches if we have a primary product match
        if has_product_match:
            for word in query_words:
                # Category match
                if word in category:
                    score += 5
                
                # Tag match (more restrictive)
                if any(word == tag for tag in tags):  # Exact tag match
                    score += 3
                
                # Description match (very restrictive)
                if len(word) > 3 and word in description:  # Only for longer words
                    score += 1
        
        # Boost for exact phrase matches
        if query_lower in name:
            score += 25
        
        # Minimum score threshold - only return products with strong matches
        return score if score >= 10 else 0
    
    def search_by_category(self, category: str) -> List[Dict[str, Any]]:
        """Search products by category only"""
        return self.catalog.search_by_category(category)
    
    def search_by_brand(self, brand: str) -> List[Dict[str, Any]]:
        """Search products by brand only"""
        return self.catalog.search_by_brand(brand)


def simple_product_search(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Simple function interface for product search"""
    searcher = SimpleProductSearch()
    return searcher.search_products(query, max_results)