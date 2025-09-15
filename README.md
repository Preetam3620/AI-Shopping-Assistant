# Rufus Commerce Agent 🛒

A sophisticated AI-powered shopping assistant built with LangGraph that provides conversational product recommendations, text-based search, and image-based product discovery.

## 🌟 Features

### 1. General Conversation
- Natural conversation with the AI assistant
- Learn about capabilities and features
- Friendly, helpful responses to general questions

**Examples:**
- "Hello! What can you do?"
- "What's your name?"
- "How can you help me shop?"

### 2. Text-Based Product Recommendations
- Intelligent product search using natural language
- Multi-faceted search (category, brand, use case, price)
- Smart ranking and relevance scoring

**Examples:**
- "Recommend running shoes"
- "Find me a Nike t-shirt for sports"
- "Show me headphones under $200"
- "I need a water bottle for hiking"

### 3. Image-Based Product Search
- Upload product images to find similar items
- Advanced computer vision analysis
- Visual similarity matching with catalog products

**Examples:**
- Upload a shoe image → Find similar shoes
- Upload clothing → Get style recommendations
- Upload electronics → Find comparable products

## 🏗️ Architecture

### LangGraph Workflow
```
User Input → Intent Classification → Dynamic Routing:
├── General Conversation → Friendly Response
├── Text Search → Product Search → Recommendations  
└── Image Search → Visual Analysis → Similar Products
```

### Core Components

- **Agent State**: Manages conversation context, search results, and user preferences
- **Intent Classifier**: Routes user queries to appropriate handlers
- **Product Catalog**: JSON-based product database with comprehensive search
- **Conversation Handler**: Manages general chat and capability explanations
- **Text Search Handler**: Processes natural language product queries
- **Image Search Handler**: Analyzes uploaded images and finds similar products

### Technology Stack
- **LangGraph**: Agent orchestration and workflow management
- **LangChain**: LLM integration and message handling
- **OpenAI GPT-4o**: Language model with vision capabilities
- **Python**: Core implementation language

## 📦 Product Catalog

The agent includes a comprehensive product catalog with 8 sample products across multiple categories:

### Categories Available
- **Footwear**: Running shoes, casual shoes
- **Clothing**: T-shirts, jeans, jackets, activewear
- **Electronics**: Smartphones, headphones  
- **Accessories**: Water bottles, bags

### Product Data Structure
Each product includes:
- Basic info (name, brand, price, description)
- Categorization (category, subcategory)
- Attributes (colors, sizes, features)
- Use cases and tags for smart search
- Image references (placeholder structure)

## 🚀 Quick Start

### 1. Installation
```bash
# Clone the repository
cd palona-assignment

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Setup
```bash
# Copy environment template
cp .env.example .env

# Edit .env and add your OpenAI API key
OPENAI_API_KEY=your_api_key_here
```

### 3. Run Tests
```bash
# Test all functionality
python test_agent.py
```

### 4. Start Interactive Chat
```bash
# Launch the chat interface
python rufus_commerce_agent.py
```

## 🎮 Usage Examples

### Interactive Chat Commands
- `help` - Show help and examples
- `image <path>` - Search using an image file
- `quit` - Exit the application

### Sample Conversations

**General Conversation:**
```
You: Hello!
Rufus: Hi there! I'm Rufus, your AI shopping assistant. I can help you find products through text descriptions, analyze product images, and answer questions about our catalog. What are you looking for today?
```

**Product Search:**
```
You: Find running shoes
Rufus: I found some great running shoes for you! Here are my top recommendations:

1. Nike Air Max Running Shoes by Nike - $129.99
   Premium running shoes with Air Max cushioning technology for maximum comfort and performance.
   Perfect for: running, jogging, gym, casual wear
   Available colors: black, white, blue

These shoes feature excellent air cushioning and are perfect for your running needs. Would you like more details about any specific pair?
```

**Image Search:**
```
You: image product_photo.jpg
Rufus: I can see you've uploaded an image of black athletic sneakers. Based on the analysis, I found these similar products in our catalog:

1. Nike Air Max Running Shoes - $129.99
2. [Similar products...]

The Nike Air Max would be a great match for the style you showed me. Would you like to know more about the features?
```

## 📁 Project Structure

```
palona-assignment/
├── agent/                          # Core agent components
│   ├── nodes/                      # LangGraph nodes
│   │   ├── conversation_handler.py # General conversation
│   │   ├── text_search_handler.py  # Text-based search
│   │   └── image_search_handler.py # Image-based search
│   ├── tools/                      # Agent tools
│   │   ├── intent_classifier.py    # Intent classification
│   │   ├── product_search.py       # Product search logic
│   │   └── image_analysis.py       # Image analysis tools
│   ├── state.py                    # Agent state definition
│   └── graph.py                    # Main LangGraph setup
├── data/                           # Data storage
│   ├── catalog.json                # Product catalog
│   └── images/                     # Product images (placeholder)
├── utils/                          # Utilities
│   └── catalog.py                  # Catalog operations
├── rufus_commerce_agent.py         # Main application
├── test_agent.py                   # Test suite
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## 🧪 Testing

The project includes comprehensive tests:

```bash
python test_agent.py
```

Tests cover:
- ✅ Catalog operations and data loading
- ✅ Intent classification accuracy  
- ✅ Conversation handling
- ✅ Text-based product search
- ✅ Image search error handling
- ✅ End-to-end agent workflow

## 🔧 Configuration

### Environment Variables
- `OPENAI_API_KEY`: Your OpenAI API key (required)

### Customization Options
- **Product Catalog**: Edit `data/catalog.json` to add/modify products
- **Search Logic**: Modify ranking algorithms in `agent/tools/product_search.py`
- **Conversation Style**: Adjust prompts in handler nodes
- **Image Analysis**: Configure vision model parameters in `agent/tools/image_analysis.py`

## 🚀 Deployment Considerations

### For Production Use:
1. **Database**: Replace JSON catalog with proper database (PostgreSQL, MongoDB)
2. **Vector Search**: Add vector embeddings for semantic search
3. **Image Storage**: Implement cloud storage (S3, CloudFlare) for product images
4. **Caching**: Add Redis caching for frequent queries
5. **API**: Wrap in FastAPI for web/mobile integration
6. **Monitoring**: Add logging and performance monitoring

### Scalability Features:
- Modular architecture supports easy feature additions
- LangGraph enables complex workflow extensions
- Pluggable search backends
- Stateless design for horizontal scaling

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## 📄 License

This project is for educational purposes as part of the Palona assignment.

## 🎯 Future Enhancements

- [ ] Vector-based semantic search with embeddings
- [ ] User preference learning and personalization  
- [ ] Multi-language support
- [ ] Voice interface integration
- [ ] Real-time inventory management
- [ ] Price comparison and alerts
- [ ] Social shopping features
- [ ] Advanced analytics and insights

---

**Ready to start shopping with AI?** Run `python rufus_commerce_agent.py` and experience the future of e-commerce assistance! 🛍️