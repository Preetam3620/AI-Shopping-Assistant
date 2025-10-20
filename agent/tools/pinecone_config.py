"""
Pinecone configuration and initialization for Rufus Commerce Agent
"""
import os
from typing import Optional
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()


class PineconeConfig:
    """Pinecone configuration and client management"""

    # Index configuration
    INDEX_NAME = "rufus-products"
    DIMENSION = 1536  # OpenAI text-embedding-3-small dimension
    METRIC = "cosine"  # Similarity metric
    CLOUD = "aws"
    REGION = "us-east-1"

    _instance = None
    _client = None

    def __new__(cls):
        """Singleton pattern to ensure single Pinecone client instance"""
        if cls._instance is None:
            cls._instance = super(PineconeConfig, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize Pinecone client"""
        if self._client is None:
            api_key = os.getenv("PINECONE_API_KEY")
            if not api_key:
                raise ValueError(
                    "PINECONE_API_KEY not found in environment variables. "
                    "Please add it to your .env file."
                )
            self._client = Pinecone(api_key=api_key)

    @property
    def client(self) -> Pinecone:
        """Get Pinecone client instance"""
        return self._client

    def get_index(self):
        """Get or create Pinecone index"""
        # Check if index exists
        existing_indexes = [index.name for index in self._client.list_indexes()]

        if self.INDEX_NAME not in existing_indexes:
            print(f"Creating new Pinecone index: {self.INDEX_NAME}")
            self._client.create_index(
                name=self.INDEX_NAME,
                dimension=self.DIMENSION,
                metric=self.METRIC,
                spec=ServerlessSpec(
                    cloud=self.CLOUD,
                    region=self.REGION
                )
            )
            print(f"Index '{self.INDEX_NAME}' created successfully")

        return self._client.Index(self.INDEX_NAME)

    def delete_index(self):
        """Delete the Pinecone index (use with caution!)"""
        existing_indexes = [index.name for index in self._client.list_indexes()]
        if self.INDEX_NAME in existing_indexes:
            self._client.delete_index(self.INDEX_NAME)
            print(f"Index '{self.INDEX_NAME}' deleted")
        else:
            print(f"Index '{self.INDEX_NAME}' does not exist")


def get_pinecone_index():
    """Helper function to get Pinecone index"""
    config = PineconeConfig()
    return config.get_index()
