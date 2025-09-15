#!/usr/bin/env python3
"""
Test suite for Rufus Commerce Agent
Run this to test all functionality without interactive chat
"""

import os
import sys
from dotenv import load_dotenv

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agent.graph import RufusCommerceAgent
from langchain_core.messages import AIMessage

load_dotenv()

def test_conversation():
    """Test general conversation capabilities"""
    print("🧪 Testing Conversation Handler...")
    agent = RufusCommerceAgent()
    
    test_cases = [
        "Hello!",
        "What's your name?", 
        "What can you do?",
        "How can you help me?"
    ]
    
    for query in test_cases:
        print(f"\n👤 User: {query}")
        result = agent.chat(query)
        
        messages = result.get("messages", [])
        for message in messages:
            if isinstance(message, AIMessage):
                print(f"🤖 Rufus: {message.content}")
    
    print("\n✅ Conversation tests completed!\n")

def test_text_search():
    """Test text-based product search"""
    print("🧪 Testing Text Search Handler...")
    agent = RufusCommerceAgent()
    
    test_cases = [
        "Recommend running shoes",
        "Find me a t-shirt for sports",
        "Show me Nike products",
        "I need headphones",
        "Find jeans under $100"
    ]
    
    for query in test_cases:
        print(f"\n👤 User: {query}")
        result = agent.chat(query)
        
        messages = result.get("messages", [])
        for message in messages:
            if isinstance(message, AIMessage):
                # print(f"🤖 Rufus: {message.content}...")  # Truncate long responses
                print(f"🤖 Rufus: {message.content[:200]}...")  # Truncate long responses
        
        search_results = result.get("search_results", [])
        print(f"📋 Found {len(search_results)} products")
        for i, product in enumerate(search_results, 1):  # Show top 2
            print(f"   {i}. {product['name']} - ${product['price']}")
    
    print("\n✅ Text search tests completed!\n")

def test_image_search():
    """Test image-based search (mock)"""
    print("🧪 Testing Image Search Handler...")
    agent = RufusCommerceAgent()
    
    # Test with non-existent image (should handle gracefully)
    print(f"\n👤 User: [uploaded image]")
    result = agent.chat("Find similar products", image_path="nonexistent.jpg")
    
    messages = result.get("messages", [])
    for message in messages:
        if isinstance(message, AIMessage):
            print(f"🤖 Rufus: {message.content}")
    
    print("\n✅ Image search tests completed!\n")

def test_catalog_operations():
    """Test catalog operations"""
    print("🧪 Testing Catalog Operations...")
    
    from utils.catalog import ProductCatalog
    catalog = ProductCatalog()
    
    # Test catalog loading
    products = catalog.get_all_products()
    print(f"📦 Loaded {len(products)} products")
    
    # Test search operations
    running_shoes = catalog.search_by_use_case("running")
    print(f"🏃 Found {len(running_shoes)} running products")
    
    nike_products = catalog.search_by_brand("Nike")
    print(f"👟 Found {len(nike_products)} Nike products")
    
    text_search = catalog.text_search("t-shirt")
    print(f"👕 Found {len(text_search)} t-shirt products")
    
    print("\n✅ Catalog tests completed!\n")

def test_intent_classification():
    """Test intent classification"""
    print("🧪 Testing Intent Classification...")
    
    from agent.tools.intent_classifier import classify_user_intent
    
    test_cases = [
        ("Hello!", "conversation"),
        ("What can you do?", "conversation"), 
        ("Find running shoes", "text_search"),
        ("Recommend a phone", "text_search"),
        ("I need help", "conversation")
    ]
    
    for query, expected in test_cases:
        result = classify_user_intent(query)
        status = "✅" if result == expected else "❌"
        print(f"{status} '{query}' -> {result} (expected: {expected})")
    
    print("\n✅ Intent classification tests completed!\n")

def main():
    """Run all tests"""
    print("🚀 Starting Rufus Commerce Agent Test Suite")
    print("=" * 60)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY not found!")
        print("Please set your OpenAI API key in .env file")
        return
    
    try:
        # Run tests
        # test_catalog_operations()
        # test_intent_classification()
        # test_conversation()
        test_text_search() 
        # test_image_search()
        
        print("🎉 All tests completed successfully!")
        print("\nTo start the interactive chat interface, run:")
        print("python rufus_commerce_agent.py")
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()