"""
Test script for Rufus Commerce Agent API

This script demonstrates how to interact with the FastAPI endpoints.
Run the API server first: python api.py
"""

import requests
import json
from pathlib import Path

# API base URL
BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test health check endpoint"""
    print("🔍 Testing Health Check...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_general_chat():
    """Test general conversation"""
    print("💬 Testing General Chat...")
    payload = {
        "message": "What can you do?",
        "session_id": "test_session_1"
    }
    response = requests.post(f"{BASE_URL}/chat", json=payload)
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Agent: {result.get('message', 'No response')}")
    print(f"Intent: {result.get('user_intent', 'Unknown')}")
    print()

def test_product_search():
    """Test product search"""
    print("🔍 Testing Product Search...")
    payload = {
        "query": "Find running shoes under $200",
        "max_results": 3,
        "session_id": "test_session_2"
    }
    response = requests.post(f"{BASE_URL}/search", json=payload)
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Agent: {result.get('message', 'No response')}")
    
    search_results = result.get('search_results', [])
    if search_results:
        print(f"\nFound {len(search_results)} products:")
        for i, product in enumerate(search_results, 1):
            print(f"  {i}. {product['name']} - ${product['price']}")
            if product.get('search_reasons'):
                print(f"     Reasons: {', '.join(product['search_reasons'])}")
    print()

def test_conversation_with_history():
    """Test conversation with history"""
    print("🗣️ Testing Conversation with History...")
    
    # First message
    payload1 = {
        "message": "Find Nike shoes",
        "session_id": "test_session_3"
    }
    response1 = requests.post(f"{BASE_URL}/chat", json=payload1)
    result1 = response1.json()
    print(f"User: Find Nike shoes")
    print(f"Agent: {result1.get('message', 'No response')}")
    
    # Follow-up message with history
    conversation_history = [
        {"role": "user", "content": "Find Nike shoes"},
        {"role": "assistant", "content": result1.get('message', '')}
    ]
    
    payload2 = {
        "message": "Tell me more about Nike Air Max.",
        "session_id": "test_session_3",
        "conversation_history": conversation_history
    }
    response2 = requests.post(f"{BASE_URL}/chat", json=payload2)
    result2 = response2.json()
    print(f"User: Tell me more about Nike Air Max.")
    print(f"Agent: {result2.get('message', 'No response')}")
    
    if result2.get('product_context'):
        product = result2['product_context']
        print(f"Product Context: {product['name']} by {product['brand']}")
    print()

def test_get_all_products():
    """Test getting all products"""
    print("📋 Testing Get All Products...")
    response = requests.get(f"{BASE_URL}/products")
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Total products: {result.get('total_count', 0)}")
    
    products = result.get('products', [])
    if products:
        print("Sample products:")
        for product in products[:3]:  # Show first 3
            print(f"  - {product['name']} by {product['brand']} - ${product['price']}")
    print()

def test_get_specific_product():
    """Test getting specific product"""
    print("🏷️ Testing Get Specific Product...")
    product_id = "prod_001"  # Nike Air Max Running Shoes
    response = requests.get(f"{BASE_URL}/products/{product_id}")
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        product = response.json()
        print(f"Product: {product['name']}")
        print(f"Brand: {product['brand']}")
        print(f"Price: ${product['price']}")
        print(f"Colors: {', '.join(product['colors'])}")
    else:
        print(f"Error: {response.json()}")
    print()

def test_sessions():
    """Test session management"""
    print("🔧 Testing Session Management...")
    
    # List sessions
    response = requests.get(f"{BASE_URL}/sessions")
    print(f"Active sessions: {response.json()}")
    
    # Clear a session
    session_to_clear = "test_session_1"
    response = requests.delete(f"{BASE_URL}/sessions/{session_to_clear}")
    print(f"Clear session response: {response.json()}")
    print()

def test_image_search():
    """Test image search (requires sample image)"""
    print("🖼️ Testing Image Search...")
    
    # Check if sample image exists
    sample_image_path = Path("data/sample_shoe.jpg")
    if not sample_image_path.exists():
        print("Sample image not found. Skipping image search test.")
        print("To test image search, place a product image at 'data/sample_shoe.jpg'")
        print()
        return
    
    with open(sample_image_path, "rb") as image_file:
        files = {"file": ("sample_shoe.jpg", image_file, "image/jpeg")}
        data = {
            "message": "Find shoes similar to this image",
            "session_id": "test_session_image"
        }
        response = requests.post(f"{BASE_URL}/search/image", files=files, data=data)
    
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Agent: {result.get('message', 'No response')}")
        
        search_results = result.get('search_results', [])
        if search_results:
            print(f"Found {len(search_results)} similar products:")
            for product in search_results:
                print(f"  - {product['name']} - ${product['price']}")
    else:
        print(f"Error: {response.json()}")
    print()

def main():
    """Run all API tests"""
    print("🚀 Starting Rufus Commerce Agent API Tests")
    print("=" * 50)
    
    try:
        test_health_check()
        # test_general_chat()
        # test_product_search()
        # test_conversation_with_history()
        # test_get_all_products()
        # test_get_specific_product()
        # test_sessions()
        # test_image_search()
        
        print("✅ All tests completed!")
        
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API server.")
        print("Please make sure the API server is running:")
        print("python api.py")
    except Exception as e:
        print(f"❌ Test error: {e}")

if __name__ == "__main__":
    main()