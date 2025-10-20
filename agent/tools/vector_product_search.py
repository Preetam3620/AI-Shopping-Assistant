"""
Vector-based product search using Pinecone for semantic similarity
"""
from typing import Dict, Any, List
from openai import OpenAI
from agent.tools.pinecone_config import get_pinecone_index


class VectorProductSearch:
    """
    Pure vector-based product search using Pinecone for semantic similarity.
    Uses only embedding-based ranking without simulated business metrics.
    """

    def __init__(self):
        self.openai_client = OpenAI()
        self.index = get_pinecone_index()

    def search_products(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """
        Main search pipeline using Pinecone vector search:
        Input → generate query embedding → vector search in Pinecone →
        diversify → return top k with reasons
        """

        # Step 1: Generate query embedding
        query_embedding = self._generate_embedding(query)

        # Step 2: Search Pinecone for similar products
        search_results = self.index.query(
            vector=query_embedding,
            top_k=max_results * 2,  # Get more candidates for diversity
            include_metadata=True
        )

        if not search_results['matches']:
            return []

        # Step 3: Convert Pinecone results to product format
        candidates = self._convert_pinecone_results(search_results['matches'])

        # Step 4: Diversify results (avoid too many similar products)
        diversified_results = self._diversify_results(candidates, max_results)

        # Step 5: Add reasoning for each result
        final_results = self._add_search_reasons(diversified_results, query)

        return final_results[:max_results]

    def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text using OpenAI"""
        response = self.openai_client.embeddings.create(
            model="text-embedding-3-small",  # 1536 dimensions
            input=text
        )
        return response.data[0].embedding

    def _convert_pinecone_results(self, matches: List[Dict]) -> List[Dict[str, Any]]:
        """Convert Pinecone search results to product format"""
        products = []

        for match in matches:
            metadata = match['metadata']

            # Reconstruct product from metadata
            product = {
                'id': metadata['product_id'],
                'name': metadata['name'],
                'brand': metadata['brand'],
                'category': metadata['category'],
                'subcategory': metadata.get('subcategory', ''),
                'price': metadata['price'],
                'description': metadata['description'],
                'colors': metadata.get('colors', []),
                'use_cases': metadata.get('use_cases', []),
                'tags': metadata.get('tags', []),
                'features': metadata.get('features', []),
                'relevance_score': match['score'] * 100,  # Convert to 0-100 scale
            }

            # Add optional fields
            if 'target_gender' in metadata:
                product['target_gender'] = metadata['target_gender']
            if 'sizes' in metadata:
                product['sizes'] = metadata['sizes']
            if 'storage' in metadata:
                product['storage'] = metadata['storage']

            products.append(product)

        return products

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

    def _add_search_reasons(self, results: List[Dict[str, Any]], original_query: str) -> List[Dict[str, Any]]:
        """Add reasoning for why each product was selected"""

        query_lower = original_query.lower()

        for product in results:
            reasons = []

            # Semantic match reason (primary for vector search)
            relevance = product.get('relevance_score', 0)
            if relevance > 80:
                reasons.append("Excellent semantic match for your search")
            elif relevance > 60:
                reasons.append("Strong match for your query")
            else:
                reasons.append("Good match based on product features")

            # Brand match
            if product.get('brand', '').lower() in query_lower:
                reasons.append(f"Matches your requested brand: {product.get('brand')}")

            # Category match
            category = product.get('category', '').replace('_', ' ')
            if category.lower() in query_lower:
                reasons.append(f"Perfect category match")

            # Use case match
            use_cases = product.get('use_cases', [])
            matching_use_cases = [uc for uc in use_cases if any(word in query_lower for word in uc.lower().split())]
            if matching_use_cases:
                reasons.append(f"Perfect for {', '.join(matching_use_cases[:2])}")

            # Price-based quality indicators
            price = product.get('price', 0)
            if price > 150:
                reasons.append("Premium quality")
            elif price < 50:
                reasons.append("Great value")

            # Default reason if no specific reasons
            if not reasons:
                reasons.append("Recommended based on your search")

            product['search_reasons'] = reasons[:3]  # Limit to top 3 reasons

        return results


def vector_search_products(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Tool function for vector-based product search"""
    searcher = VectorProductSearch()
    return searcher.search_products(query, max_results)
