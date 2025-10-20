"""
One-time script to index products from catalog.json into Pinecone

Run this script once to populate the Pinecone vector database with product embeddings.
After initial indexing, you only need to re-run this if you update catalog.json.

Usage:
    python scripts/index_products_to_pinecone.py
"""
import json
import sys
import os
import time
from typing import List, Dict, Any
from openai import OpenAI
from tqdm import tqdm

# Add parent directory to path to import from agent module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.tools.pinecone_config import PineconeConfig
from dotenv import load_dotenv

load_dotenv()


class ProductIndexer:
    """Index products from catalog.json into Pinecone"""

    def __init__(self, catalog_path: str = "data/catalog.json"):
        self.catalog_path = catalog_path
        self.openai_client = OpenAI()
        self.pinecone_config = PineconeConfig()
        self.index = self.pinecone_config.get_index()

    def load_catalog(self) -> List[Dict[str, Any]]:
        """Load products from catalog.json"""
        try:
            with open(self.catalog_path, 'r') as f:
                data = json.load(f)
                products = data.get('products', [])
                print(f"✓ Loaded {len(products)} products from {self.catalog_path}")
                return products
        except FileNotFoundError:
            print(f"✗ Error: Catalog file not found at {self.catalog_path}")
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"✗ Error: Invalid JSON in catalog file: {e}")
            sys.exit(1)

    def create_searchable_text(self, product: Dict[str, Any]) -> str:
        """Create searchable text from product fields for embedding"""
        # Combine relevant fields into searchable text
        parts = [
            product.get('name', ''),
            product.get('description', ''),
            product.get('brand', ''),
            product.get('category', '').replace('_', ' '),
            product.get('subcategory', '').replace('_', ' '),
            ' '.join(product.get('tags', [])),
            ' '.join(product.get('use_cases', [])),
            ' '.join(product.get('features', []))
        ]
        return ' '.join([p for p in parts if p])

    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text using OpenAI"""
        response = self.openai_client.embeddings.create(
            model="text-embedding-3-small",  # 1536 dimensions, faster and cheaper
            input=text
        )
        return response.data[0].embedding

    def prepare_metadata(self, product: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare product metadata for Pinecone (must be simple types)"""
        # Pinecone metadata limitations: strings, numbers, booleans, lists of strings
        metadata = {
            "product_id": product['id'],
            "name": product['name'],
            "brand": product['brand'],
            "category": product['category'],
            "subcategory": product.get('subcategory', ''),
            "price": float(product['price']),
            "description": product['description'],
            "colors": product.get('colors', []),
            "use_cases": product.get('use_cases', []),
            "tags": product.get('tags', []),
            "features": product.get('features', []),
        }

        # Add optional fields if they exist
        if 'target_gender' in product:
            metadata['target_gender'] = product['target_gender']
        if 'sizes' in product:
            metadata['sizes'] = product.get('sizes', [])
        if 'storage' in product:
            metadata['storage'] = product.get('storage', [])

        return metadata

    def index_products(self, products: List[Dict[str, Any]], batch_size: int = 100):
        """Index products into Pinecone with embeddings"""
        print(f"\n🚀 Starting product indexing to Pinecone...")
        print(f"   Index: {self.pinecone_config.INDEX_NAME}")
        print(f"   Total products: {len(products)}\n")

        vectors = []

        # Process products with progress bar
        for product in tqdm(products, desc="Generating embeddings"):
            try:
                # Create searchable text
                searchable_text = self.create_searchable_text(product)

                # Generate embedding
                embedding = self.generate_embedding(searchable_text)

                # Prepare metadata
                metadata = self.prepare_metadata(product)

                # Prepare vector for upsert
                vectors.append({
                    "id": product['id'],
                    "values": embedding,
                    "metadata": metadata
                })

                # Batch upsert when batch_size is reached
                if len(vectors) >= batch_size:
                    self.index.upsert(vectors=vectors)
                    vectors = []

            except Exception as e:
                print(f"\n✗ Error indexing product {product.get('id', 'unknown')}: {e}")
                continue

        # Upsert remaining vectors
        if vectors:
            self.index.upsert(vectors=vectors)

        print(f"\n✓ Successfully indexed {len(products)} products to Pinecone!")

    def verify_indexing(self) -> bool:
        """Verify that products were indexed correctly"""
        print("\n🔍 Verifying indexing...")
        print("   Waiting for Pinecone to complete indexing...")

        # Wait for Pinecone to index the vectors (serverless indexes have slight delay)
        time.sleep(10)

        # Get index stats
        stats = self.index.describe_index_stats()
        total_vectors = stats.get('total_vector_count', 0)

        print(f"   Total vectors in index: {total_vectors}")

        if total_vectors > 0:
            # Test query
            test_embedding = self.generate_embedding("running shoes")
            results = self.index.query(
                vector=test_embedding,
                top_k=3,
                include_metadata=True
            )

            print(f"\n✓ Test query successful!")
            print(f"   Top result: {results['matches'][0]['metadata']['name']}")
            return True
        else:
            print("✗ No vectors found in index")
            return False

    def run(self):
        """Main indexing workflow"""
        print("=" * 60)
        print("  Rufus Product Indexer - Pinecone Vector Database")
        print("=" * 60)

        # Load catalog
        products = self.load_catalog()

        # Check if index already has data
        stats = self.index.describe_index_stats()
        existing_count = stats.get('total_vector_count', 0)

        if existing_count > 0:
            response = input(
                f"\nIndex already contains {existing_count} vectors. "
                f"Do you want to re-index (this will replace existing data)? [y/N]: "
            )
            if response.lower() != 'y':
                print("Indexing cancelled.")
                sys.exit(0)

        # Index products
        self.index_products(products)

        # Verify
        success = self.verify_indexing()

        if success:
            print("\n" + "=" * 60)
            print("  ✓ Indexing completed successfully!")
            print("=" * 60)
            print("\nYou can now use VectorProductSearch for semantic search.")
            print("The catalog.json file remains as the source of truth.\n")
        else:
            print("\n✗ Indexing verification failed. Please check the logs.")
            sys.exit(1)


if __name__ == "__main__":
    indexer = ProductIndexer()
    indexer.run()
