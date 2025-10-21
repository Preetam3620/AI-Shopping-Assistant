# Rufus Commerce Agent 🛒

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/Preetam-3620/rufus-space)
[![GitHub](https://img.shields.io/badge/📦%20Source%20Code-GitHub-blue)](https://github.com/Preetam3620/AI-Shopping-Assistant)

A sophisticated AI-powered commerce agent built with LangGraph that provides conversational product recommendations, text-based search, and image-based product discovery.

## 🚀 Try It Live
**[🌐 Live Demo ](https://huggingface.co/spaces/Preetam-3620/rufus-space)**

Experience Rufus in action! Upload product images, ask for recommendations, and explore the product catalog through natural conversation. 

## 🌟 Features

### 🗣️ **General Conversation**
- Natural dialogue with AI shopping assistant
- Capability explanations and feature discovery
- Friendly, context-aware responses

**Examples:**
```
• "Hello! What can you do?"
• "What's your name?"
• "How can you help me shop?"
```

### 🔍 **Text-Based Semantic Search Powered by Pinecone Vector Database**
- **Semantic understanding** with AI embeddings
- Natural language query processing
- Typo-tolerant search ("addidas" → finds Adidas)
- Smart product matching and ranking
- Support for brand, category, and price queries

**Examples:**
```
• "Find Nike running shoes under $200"
• "Show me women's jeans in black"
• "Recommend headphones for travel"
• "I need a waterproof jacket for hiking"
```

### 📸 **Image-Based Product Discovery**
- Upload product images to find similar items
- GPT-4o vision analysis for detailed product understanding
- Structured feature extraction (brand, color, style, type)
- Semantic vector search for visual matching

**Examples:**
```
• Upload shoe photo → Find similar footwear
• Upload clothing → Get style recommendations  
• Upload electronics → Discover comparable products
```

### 🧠 **Intelligent Context Management**
- Persistent conversation memory within sessions
- Product-specific follow-up questions
- Smart context preservation during new searches
- Session isolation for multi-user environments

**Examples:**
```
User: "Find running shoes"
Agent: [Shows 3 shoe options]
User: "Tell me about the Nike ones"
Agent: [Focuses on Nike product with details]
```

## 🏗️ Architecture

### System Design Overview

```mermaid
graph TD
    A[User Input] --> B[Intent Classification]
    B --> C{Route Decision}
    C -->|Conversation| D[Conversation Handler]
    C -->|Text Search| E[Text Search Handler]
    C -->|Image Search| F[Image Search Handler]

    E --> G[Query Embedding]
    G --> H[Pinecone Vector Search]

    F --> K[GPT-4o Vision Analysis]
    K --> L[Feature Extraction]
    L --> M[Query Embedding]
    M --> H

    H --> I[Ranking & Diversification]
    I --> J[Response Generation]

    D --> J
    J --> N[User Response]
```

### Core Components

#### **🎯 LangGraph Orchestration**
- **State Management**: Tracks conversation history and product context
- **Dynamic Routing**: Routes to conversation, search, or image handlers
- **Workflow Design**: Modular node-based processing

#### **🔍 Product Search Enhanced with Vector Database**
- **Vector Search**: Pinecone-powered semantic similarity matching
- **Embedding Generation**: OpenAI text-embedding-3-small (1536 dimensions)
- **Image Analysis**: GPT-4o vision for product feature extraction
- **Smart Ranking**: Relevance scoring with diversification
- **Metadata Filtering**: Category, brand, and price-based matching

## 🛠️ Technology Stack

### **Core Framework**
- **[LangGraph](https://github.com/langchain-ai/langgraph)** - Agent orchestration and workflow management
  - *Why chosen*: Enables complex, stateful agent workflows with dynamic routing
- **[LangChain](https://python.langchain.com/)** - LLM integration and message handling
  - *Why chosen*: Robust ecosystem for LLM applications with extensive tool support
- **[OpenAI GPT-4o](https://openai.com/gpt-4)** - Language and vision model
  - *Why chosen*: State-of-the-art performance for both text and image understanding

### **API & Web Framework**
- **[Gradio](https://gradio.app/)** - Interactive web interface
  - *Why chosen*: Rapid prototyping of chat interfaces with minimal code
- **[FastAPI](https://fastapi.tiangolo.com/)** - REST API with automatic documentation
  - *Why chosen*: High performance, automatic OpenAPI docs, type validation

### **Data & Storage**
- **[Pinecone](https://www.pinecone.io/)** - Serverless vector database for semantic search
  - *Why chosen*: Cloud-native, no infrastructure management, HuggingFace compatible
  - *What it does*: Stores product embeddings for semantic similarity search
- **JSON Catalog** - Product database (source of truth)
  - *Why chosen*: Simple, version-controllable, easily extensible for prototyping
- **OpenAI Embeddings** - text-embedding-3-small model (1536 dimensions)
  - *Why chosen*: Cost-effective, high-quality semantic representations
- **In-Memory State** - Session and context management
  - *Why chosen*: Low latency, suitable for demonstration purposes

## 🚀 Quick Start

### **1. Prerequisites**
- Python 3.8 or higher
- OpenAI API key ([Get one here](https://platform.openai.com/api-keys))
- Pinecone API key ([Sign up for free](https://www.pinecone.io/))
- Git (for cloning)

### **2. Installation**
```bash
# Clone the repository
git clone <repository-url>
cd AI-Shopping-Assistant

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### **3. Environment Configuration**
```bash
# Create environment file
echo "OPENAI_API_KEY=your_openai_api_key_here" > .env
echo "PINECONE_API_KEY=your_pinecone_api_key_here" >> .env

# Or copy from template
cp .env.example .env
# Edit .env with both API keys
```

### **4. Pinecone Vector Database Setup**

Before running the application, you need to index products into Pinecone:

```bash
# Run the one-time indexing script
python scripts/index_products_to_pinecone.py
```

**What this does:**
- Creates a Pinecone index named "rufus-products"
- Generates embeddings for all 35 products using OpenAI
- Uploads products with metadata to Pinecone
- Verifies indexing with a test query

**Expected Output:**
```
============================================================
  Rufus Product Indexer - Pinecone Vector Database
============================================================
✓ Loaded 35 products from data/catalog.json

🚀 Starting product indexing to Pinecone...
   Index: rufus-products
   Total products: 35

Generating embeddings: 100%|████████| 35/35 [00:15<00:00]

✓ Successfully indexed 35 products to Pinecone!

🔍 Verifying indexing...
   Total vectors in index: 35

✓ Test query successful!
   Top result: Nike Air Max Running Shoes
============================================================
  ✓ Indexing completed successfully!
============================================================
```

**Notes:**
- This step only needs to be run **once** (or when you update `data/catalog.json`)
- Indexing takes ~15-30 seconds depending on network speed
- Pinecone free tier supports up to 100K vectors (current usage: 35)

### **5. Verification**
```bash
# Test the agent
python test_agent.py
```

## 🎮 Usage Guide

### **💻 Command Line Interface**
```bash
# Start interactive chat
python rufus_commerce_agent.py
```

**Available Commands:**
- `help` - Show usage examples and capabilities
- `image <path>` - Search using a product image
- `quit` / `exit` / `q` - Exit the application

### **🌐 Web Interface (Gradio)**
```bash
# Launch web UI
python gradio_app.py
# Open browser to: http://localhost:7860
```

**Features:**
- Interactive chat interface
- Image upload for visual search
- Session-based conversation memory
- Example prompts for quick start

### **🔌 REST API**
```bash
# Start API server
python api.py
# API docs: http://localhost:8000/docs
```

**Key Endpoints:**
- `POST /chat` - General conversation and intelligent routing
- `POST /search` - Text-based product search
- `POST /search/image` - Image-based product discovery
- `GET /products` - Browse complete catalog
- `GET /health` - System health check

### **API Usage Examples**

#### **General Chat**
```python
import requests

response = requests.post("http://localhost:8000/chat", json={
    "message": "What can you do?",
    "session_id": "user123"
})
print(response.json()["message"])
```

#### **Product Search**
```python
response = requests.post("http://localhost:8000/search", json={
    "query": "Nike running shoes under $200",
    "max_results": 5,
    "session_id": "user123"
})

result = response.json()
print(f"Found {len(result['search_results'])} products")
for product in result['search_results']:
    print(f"- {product['name']} - ${product['price']}")
```

#### **Image Search**
```python
with open("product_image.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/search/image",
        files={"file": f},
        data={"session_id": "user123"}
    )
print(response.json()["message"])
```

## 📊 Sample Conversations

### **General Conversation**
```
👤 User: Hello! What's your name?
🤖 Rufus: Hi there! I'm Rufus, your AI shopping assistant. I can help you find products through text descriptions, analyze product images, and answer questions about our catalog. What are you looking for today?

👤 User: What can you do?
🤖 Rufus: I can help you with:
• Product recommendations based on your needs
• Text-based search across our catalog
• Image analysis to find similar products
• Detailed product information and comparisons

Just tell me what you're looking for!
```

### **Advanced Product Search**
```
👤 User: Find running shoes under $150
🤖 Rufus: I found some excellent running shoes within your budget! Here are my top recommendations:

1. **Nike Air Max Running Shoes** by Nike - $129.99
   Premium running shoes with Air Max cushioning technology
   Perfect for: running, jogging, gym, casual wear
   Why recommended: Perfect category match, Within your budget of $150, High availability

2. **Brooks Ghost 15 Running Shoes** by Brooks - $139.99
   Neutral running shoes with smooth ride and soft cushioning
   Perfect for: running, daily training, jogging, fitness
   Why recommended: Perfect for running, Within your budget of $150, Highly popular choice

🔍 Currently discussing: Nike Air Max Running Shoes by Nike - $129.99

👤 User: What colors does it come in?
🤖 Rufus: The Nike Air Max Running Shoes are available in three great color options:
• Black - Classic and versatile
• White - Clean and sporty
• Blue - Vibrant and energetic

All colors feature the same premium Air Max cushioning technology. Would you like to know more about the features or sizing?
```

### **Context-Aware Follow-ups**
```
👤 User: Tell me about the Nike ones
🤖 Rufus: The Nike Air Max Running Shoes are an excellent choice! Here are the key details:

**Price:** $129.99
**Features:**
• Air Max cushioning technology for superior comfort
• Breathable mesh upper for ventilation
• Durable outsole for long-lasting wear

**Perfect for:** Running, jogging, gym workouts, and casual wear
**Available sizes:** 7, 8, 9, 10, 11, 12

These shoes are designed for maximum comfort and performance, making them ideal for both serious runners and casual fitness enthusiasts.

👤 User: What's the return policy?
🤖 Rufus: I don't have specific return policy information in my current product database, but I'd be happy to help you with other questions about the Nike Air Max shoes, such as sizing advice, feature comparisons, or finding similar products. Would you like me to help with any of those?
```

## 📁 Project Structure

```
AI-Shopping-Assistant/
├── agent/                          # Core agent implementation
│   ├── nodes/                      # LangGraph processing nodes
│   ├── tools/                      # Specialized agent tools
│   ├── state.py                    # Agent state management
│   └── graph.py                    # LangGraph orchestration
├── data/                           # Data storage & assets
│   ├── catalog.json                # Product database
│   └── images/                     # Product images (placeholder)
├── scripts/                        # Setup scripts
│   └── index_products_to_pinecone.py  # One-time Pinecone indexing
├── utils/                          # Utility functions
│   └── catalog.py                  # Catalog data loading & product lookup
├── gradio_app.py                   # Web UI interface
├── rufus_commerce_agent.py         # CLI interface
├── api.py                          # REST API with FastAPI
├── test_agent.py                   # Test suite
├── test_api.py                     # API testing
├── requirements.txt                # Python dependencies
├── .env                            # Environment variables
└── README.md                       # This file
```

## 📦 Product Catalog

### **Comprehensive Inventory**
**35 products** across diverse categories with rich metadata, indexed in Pinecone for semantic search:

#### **Categories Available**
- **👟 Footwear** (9 products): Running shoes, casual sneakers, boots
- **👕 Clothing** (12 products): T-shirts, jeans, jackets, hoodies, activewear
- **📱 Electronics** (6 products): Smartphones, headphones, fitness trackers
- **👜 Accessories** (8 products): Water bottles, handbags, sunglasses

#### **Rich Product Data**
Each product includes:
- **Basic Info**: Name, brand, price, description
- **Categorization**: Category, subcategory, target gender
- **Attributes**: Colors, sizes, features, materials
- **Search Metadata**: Use cases, tags, keywords
- **Vector Embeddings**: 1536-dimensional semantic vectors stored in Pinecone

#### **Example Product Structure**
```json
{
  "id": "prod_001",
  "name": "Nike Air Max Running Shoes",
  "brand": "Nike",
  "price": 129.99,
  "category": "footwear",
  "subcategory": "running_shoes",
  "target_gender": "unisex",
  "colors": ["black", "white", "blue"],
  "sizes": ["7", "8", "9", "10", "11", "12"],
  "use_cases": ["running", "jogging", "gym", "casual_wear"],
  "features": ["air_cushioning", "breathable_mesh", "durable_outsole"],
  "search_reasons": ["Perfect category match", "High availability"]
}
```

## 📈 Future Enhancements

- [ ] **Personalization**: Learning user preferences and shopping history
- [ ] **Faceted Search**: Advanced filtering by multiple attributes
- [ ] **Auto-complete**: Intelligent query suggestions
- [ ] **Product Images**: Visual display of products in search results

---

*Built using LangGraph, OpenAI GPT-4o, Pinecone Vector Database, and FastAPI*