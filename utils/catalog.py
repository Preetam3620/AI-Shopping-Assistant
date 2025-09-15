import json
import os
from typing import List, Dict, Any, Optional


class ProductCatalog:
    """Handles product catalog operations"""
    
    def __init__(self, catalog_path: str = "data/catalog.json"):
        self.catalog_path = catalog_path
        self.products = self._load_catalog()
    
    def _load_catalog(self) -> List[Dict[str, Any]]:
        """Load products from catalog file"""
        try:
            with open(self.catalog_path, 'r') as f:
                data = json.load(f)
                return data.get('products', [])
        except FileNotFoundError:
            print(f"Catalog file not found: {self.catalog_path}")
            return []
    
    def get_all_products(self) -> List[Dict[str, Any]]:
        """Get all products"""
        return self.products
    
    def get_product_by_id(self, product_id: str) -> Optional[Dict[str, Any]]:
        """Get product by ID"""
        for product in self.products:
            if product.get('id') == product_id:
                return product
        return None
    
    def search_by_category(self, category: str, subcategory: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search products by category"""
        results = []
        for product in self.products:
            if product.get('category', '').lower() == category.lower():
                if subcategory is None or product.get('subcategory', '').lower() == subcategory.lower():
                    results.append(product)
        return results
    
    def search_by_brand(self, brand: str) -> List[Dict[str, Any]]:
        """Search products by brand"""
        results = []
        for product in self.products:
            if product.get('brand', '').lower() == brand.lower():
                results.append(product)
        return results
    
    def search_by_use_case(self, use_case: str) -> List[Dict[str, Any]]:
        """Search products by use case"""
        results = []
        for product in self.products:
            use_cases = product.get('use_cases', [])
            if any(use_case.lower() in uc.lower() for uc in use_cases):
                results.append(product)
        return results
    
    def search_by_tags(self, tags: List[str]) -> List[Dict[str, Any]]:
        """Search products by tags"""
        results = []
        for product in self.products:
            product_tags = product.get('tags', [])
            if any(tag.lower() in [pt.lower() for pt in product_tags] for tag in tags):
                results.append(product)
        return results
    
    def search_by_price_range(self, min_price: float = 0, max_price: float = float('inf')) -> List[Dict[str, Any]]:
        """Search products by price range"""
        results = []
        for product in self.products:
            price = product.get('price', 0)
            if min_price <= price <= max_price:
                results.append(product)
        return results
    
    def text_search(self, query: str) -> List[Dict[str, Any]]:
        """Perform text-based search across product fields"""
        query_lower = query.lower()
        results = []
        
        for product in self.products:
            # Search in name, description, brand, tags, and use_cases
            searchable_fields = [
                product.get('name', ''),
                product.get('description', ''),
                product.get('brand', ''),
                ' '.join(product.get('tags', [])),
                ' '.join(product.get('use_cases', [])),
                product.get('category', ''),
                product.get('subcategory', '')
            ]
            
            if any(query_lower in field.lower() for field in searchable_fields):
                results.append(product)
        
        return results