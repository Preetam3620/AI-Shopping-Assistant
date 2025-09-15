import json
import re
from typing import Dict, Any, List, Optional, Tuple
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from utils.catalog import ProductCatalog
import random


class AdvancedProductSearch:
    """Advanced product search with intent parsing, ranking, and diversification"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.1)
        self.catalog = ProductCatalog()
        self.products = self.catalog.get_all_products()
        
        # Simulated stock and popularity data (in real app, this would come from database)
        self._initialize_mock_data()
    
    def _initialize_mock_data(self):
        """Initialize mock stock and popularity data"""
        self.stock_levels = {}
        self.popularity_scores = {}
        
        for product in self.products:
            product_id = product['id']
            # Mock stock levels (0-100)
            self.stock_levels[product_id] = random.randint(0, 100)
            # Mock popularity scores based on price (lower price = higher popularity)
            base_popularity = max(0, 100 - (product['price'] / 10))
            self.popularity_scores[product_id] = base_popularity + random.uniform(-20, 20)
    
    def search_products(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """
        Main search pipeline:
        Input → parse intent and attributes → retrieve candidates → re-rank → 
        apply stock and popularity boosts → diversify → return top k with reasons
        """
        
        # Step 1: Parse intent and attributes
        search_intent = self._parse_search_intent(query)
        
        # Step 2: Retrieve candidates
        candidates = self._retrieve_candidates(search_intent)
        
        if not candidates:
            return []
        
        # Step 3: Re-rank based on relevance
        ranked_candidates = self._rerank_by_relevance(candidates, search_intent)
        
        # Step 4: Apply stock and popularity boosts
        boosted_candidates = self._apply_stock_popularity_boosts(ranked_candidates)
        
        # Step 5: Diversify results
        diversified_results = self._diversify_results(boosted_candidates, max_results)
        
        # Step 6: Add reasoning for each result
        final_results = self._add_search_reasons(diversified_results, search_intent, query)
        
        return final_results[:max_results]
    
    def _parse_search_intent(self, query: str) -> Dict[str, Any]:
        """Parse user query to extract search intent and attributes"""
        
        system_prompt = """You are a product search intent parser. Extract structured information from user queries.

Return a JSON object with:
{
    "intent_type": "product_search|comparison|recommendation|specific_brand|price_filter",
    "category": "detected product category",
    "brand": "specific brand mentioned or null",
    "price_range": {"min": number, "max": number} or null,
    "gender": "men|women|unisex|null",
    "color": "specific color mentioned or null",
    "size": "specific size mentioned or null",
    "use_case": "intended use case",
    "style": "style preference",
    "features": ["list", "of", "desired", "features"],
    "keywords": ["relevant", "search", "terms"],
    "sentiment": "positive|neutral|negative"
}

Examples:
- "Find cheap running shoes" → category: "footwear", price_range: {"max": 100}, use_case: "running"
- "Nike Air Max in black" → brand: "Nike", keywords: ["air max"], color: "black"
- "Women's jeans under $50" → category: "clothing", gender: "women", price_range: {"max": 50}"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Parse this search query: '{query}'")
        ]
        
        try:
            response = self.llm.invoke(messages)
            # Clean JSON response (remove markdown if present)
            content = response.content.strip()
            if content.startswith('```json'):
                content = content[7:]
            if content.endswith('```'):
                content = content[:-3]
            content = content.strip()
            
            intent = json.loads(content)
            return intent
            
        except Exception as e:
            print(f"Intent parsing error: {e}")
            # Fallback to basic keyword extraction
            return {
                "intent_type": "product_search",
                "category": None,
                "brand": None,
                "price_range": None,
                "gender": None,
                "color": None,
                "size": None,
                "use_case": None,
                "style": None,
                "features": [],
                "keywords": query.lower().split(),
                "sentiment": "neutral"
            }
    
    def _retrieve_candidates(self, search_intent: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Retrieve candidate products based on parsed intent"""
        candidates = []
        
        for product in self.products:
            score = self._calculate_relevance_score(product, search_intent)
            
            # Higher threshold for category-specific searches
            min_score = 10 if search_intent.get('category') else 5
            
            if score >= min_score:  # Only include products with meaningful relevance
                product_copy = product.copy()
                product_copy['relevance_score'] = score
                candidates.append(product_copy)
        
        return candidates
    
    def _calculate_relevance_score(self, product: Dict[str, Any], intent: Dict[str, Any]) -> float:
        """Calculate relevance score between product and search intent"""
        score = 0.0
        
        # Category match (high weight)
        if intent.get('category'):
            category = intent['category'].lower()
            product_category = product.get('category', '').lower()
            product_subcategory = product.get('subcategory', '').lower()
            product_name = product.get('name', '').lower()
            
            # Strong category matches
            if category == product_category or category == product_subcategory:
                score += 25
            elif category in product_category or category in product_subcategory:
                score += 20
            elif category in product_name:
                score += 15
            
            # Special handling for common categories
            if category in ['headphones', 'earbuds'] and product_subcategory == 'headphones':
                score += 25
            elif category in ['shoes', 'sneakers'] and product_category == 'footwear':
                score += 25
            elif category in ['shirt', 'tshirt', 't-shirt'] and product_subcategory == 't_shirts':
                score += 25
        
        # Brand exact match (very high weight)
        if intent.get('brand'):
            brand = intent['brand'].lower()
            if brand == product.get('brand', '').lower():
                score += 25
            elif brand in product.get('brand', '').lower():
                score += 15
        
        # Price range filter
        if intent.get('price_range'):
            price_range = intent['price_range']
            product_price = product.get('price', 0)
            
            min_price = price_range.get('min') or 0
            max_price = price_range.get('max') or float('inf')
            
            if min_price <= product_price <= max_price:
                score += 10
            else:
                score -= 20  # Penalize products outside price range
        
        # Gender match
        if intent.get('gender'):
            target_gender = product.get('target_gender', 'unisex')
            if intent['gender'] == target_gender or target_gender == 'unisex':
                score += 8
        
        # Color match
        if intent.get('color'):
            color = intent['color'].lower()
            product_colors = [c.lower() for c in product.get('colors', [])]
            if any(color in pc for pc in product_colors):
                score += 12
        
        # Use case match
        if intent.get('use_case'):
            use_case = intent['use_case'].lower()
            product_use_cases = [uc.lower() for uc in product.get('use_cases', [])]
            if any(use_case in puc for puc in product_use_cases):
                score += 10
        
        # Features match
        features = intent.get('features', [])
        product_features = [f.lower() for f in product.get('features', [])]
        for feature in features:
            if any(feature.lower() in pf for pf in product_features):
                score += 5
        
        # Keywords match (search in name, description, tags)
        keywords = intent.get('keywords', [])
        searchable_text = ' '.join([
            product.get('name', ''),
            product.get('description', ''),
            ' '.join(product.get('tags', []))
        ]).lower()
        
        for keyword in keywords:
            if keyword.lower() in searchable_text:
                score += 3
        
        return max(0, score)  # Ensure non-negative score
    
    def _rerank_by_relevance(self, candidates: List[Dict[str, Any]], intent: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Re-rank candidates by relevance score"""
        return sorted(candidates, key=lambda x: x['relevance_score'], reverse=True)
    
    def _apply_stock_popularity_boosts(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Apply stock availability and popularity boosts to ranking"""
        
        for product in candidates:
            product_id = product['id']
            stock_level = self.stock_levels.get(product_id, 50)
            popularity = self.popularity_scores.get(product_id, 50)
            
            # Stock boost (0-10 points)
            if stock_level > 80:
                stock_boost = 10
            elif stock_level > 50:
                stock_boost = 5
            elif stock_level > 20:
                stock_boost = 2
            elif stock_level > 0:
                stock_boost = -5  # Penalize low stock
            else:
                stock_boost = -20  # Heavy penalty for out of stock
            
            # Popularity boost (0-8 points)
            popularity_boost = min(8, popularity / 12.5)
            
            # Apply boosts
            original_score = product['relevance_score']
            product['stock_boost'] = stock_boost
            product['popularity_boost'] = popularity_boost
            product['final_score'] = original_score + stock_boost + popularity_boost
            product['stock_level'] = stock_level
            product['popularity'] = popularity
        
        # Re-sort by final score
        return sorted(candidates, key=lambda x: x['final_score'], reverse=True)
    
    def _diversify_results(self, candidates: List[Dict[str, Any]], max_results: int) -> List[Dict[str, Any]]:
        """Diversify results to avoid showing too many similar products"""
        if len(candidates) <= max_results:
            return candidates
        
        diversified = []
        seen_brands = set()
        seen_subcategories = set()
        
        # First pass: Add top results ensuring brand/category diversity
        for product in candidates:
            if len(diversified) >= max_results:
                break
            
            brand = product.get('brand', '')
            subcategory = product.get('subcategory', '')
            
            # Add if we haven't seen this brand/subcategory combo or if we have space
            brand_subcategory = f"{brand}_{subcategory}"
            if (brand_subcategory not in seen_brands or 
                len(diversified) < max_results // 2):
                diversified.append(product)
                seen_brands.add(brand_subcategory)
                seen_subcategories.add(subcategory)
        
        # Second pass: Fill remaining slots with best remaining products
        for product in candidates:
            if len(diversified) >= max_results:
                break
            if product not in diversified:
                diversified.append(product)
        
        return diversified[:max_results]
    
    def _add_search_reasons(self, results: List[Dict[str, Any]], intent: Dict[str, Any], original_query: str) -> List[Dict[str, Any]]:
        """Add reasoning for why each product was selected"""
        
        for product in results:
            reasons = []
            
            # Relevance reasons
            if intent.get('brand') and intent['brand'].lower() in product.get('brand', '').lower():
                reasons.append(f"Matches your requested brand: {product.get('brand')}")
            
            if intent.get('category'):
                if intent['category'].lower() in product.get('category', '').lower():
                    reasons.append(f"Perfect category match for {intent['category']}")
            
            if intent.get('price_range'):
                price_range = intent['price_range']
                if price_range.get('max'):
                    reasons.append(f"Within your budget of ${price_range['max']}")
            
            if intent.get('color') and intent['color'].lower() in ' '.join(product.get('colors', [])).lower():
                reasons.append(f"Available in {intent['color']}")
            
            if intent.get('use_case'):
                matching_use_cases = [uc for uc in product.get('use_cases', []) 
                                    if intent['use_case'].lower() in uc.lower()]
                if matching_use_cases:
                    reasons.append(f"Perfect for {', '.join(matching_use_cases)}")
            
            # Stock and popularity reasons
            stock_level = product.get('stock_level', 0)
            if stock_level > 80:
                reasons.append("High availability")
            elif stock_level < 10 and stock_level > 0:
                reasons.append("Limited stock - act fast!")
            
            popularity = product.get('popularity', 0)
            if popularity > 80:
                reasons.append("Highly popular choice")
            
            # Quality/rating reasons (mock)
            if product.get('price', 0) > 150:
                reasons.append("Premium quality")
            elif product.get('price', 0) < 50:
                reasons.append("Great value")
            
            # Keyword match reasons
            keywords = intent.get('keywords', [])
            name_lower = product.get('name', '').lower()
            matching_keywords = [kw for kw in keywords if kw in name_lower]
            if matching_keywords and len(matching_keywords) >= 2:
                reasons.append("Strong keyword match")
            
            # Default reason if no specific reasons
            if not reasons:
                reasons.append("Good overall match for your search")
            
            product['search_reasons'] = reasons[:3]  # Limit to top 3 reasons
        
        return results


def advanced_search_products(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Tool function for advanced product search"""
    searcher = AdvancedProductSearch()
    return searcher.search_products(query, max_results)