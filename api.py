"""
FastAPI REST API for Rufus Commerce Agent

This module provides REST API endpoints for the Rufus AI-powered commerce agent,
enabling text-based product search, image-based product discovery, and general conversation.
"""

import os
import tempfile
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

from agent.graph import RufusCommerceAgent

# Load environment variables
load_dotenv()

# Validate OpenAI API key
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY environment variable not set! Please create a .env file with your OpenAI API key.")

# Initialize FastAPI app
app = FastAPI(
    title="Rufus Commerce Agent API",
    description="AI-powered commerce agent for product recommendations, search, and conversation",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global agent instances storage (in production, use proper session management)
agent_sessions: Dict[str, RufusCommerceAgent] = {}

# Pydantic models for request/response validation
class ChatMessage(BaseModel):
    """Chat message model"""
    role: str = Field(..., description="Message role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content")

class ChatRequest(BaseModel):
    """Chat request model"""
    message: str = Field(..., description="User message")
    session_id: str = Field(default="default", description="Session identifier for conversation context")
    conversation_history: Optional[List[ChatMessage]] = Field(default=None, description="Previous conversation messages")

class ProductSearchRequest(BaseModel):
    """Product search request model"""
    query: str = Field(..., description="Search query (e.g., 'running shoes under $200')")
    max_results: int = Field(default=5, ge=1, le=20, description="Maximum number of results to return")
    session_id: str = Field(default="default", description="Session identifier")

class ImageSearchRequest(BaseModel):
    """Image search request model"""
    message: str = Field(default="Find similar products", description="Optional message to accompany image")
    session_id: str = Field(default="default", description="Session identifier")

class ProductInfo(BaseModel):
    """Product information model"""
    id: str = Field(..., description="Product ID")
    name: str = Field(..., description="Product name")
    brand: str = Field(..., description="Product brand")
    price: float = Field(..., description="Product price")
    description: str = Field(..., description="Product description")
    category: str = Field(..., description="Product category")
    colors: List[str] = Field(default=[], description="Available colors")
    use_cases: List[str] = Field(default=[], description="Product use cases")
    search_reasons: Optional[List[str]] = Field(default=None, description="Why this product was recommended")

class ChatResponse(BaseModel):
    """Chat response model"""
    message: str = Field(..., description="Agent response message")
    session_id: str = Field(..., description="Session identifier")
    user_intent: Optional[str] = Field(None, description="Detected user intent")
    search_results: Optional[List[ProductInfo]] = Field(None, description="Product search results if applicable")
    product_context: Optional[ProductInfo] = Field(None, description="Currently focused product")

class ErrorResponse(BaseModel):
    """Error response model"""
    error: str = Field(..., description="Error message")
    details: Optional[str] = Field(None, description="Additional error details")

def get_or_create_agent(session_id: str) -> RufusCommerceAgent:
    """Get or create agent for session"""
    if session_id not in agent_sessions:
        agent_sessions[session_id] = RufusCommerceAgent()
    return agent_sessions[session_id]

def convert_to_langchain_messages(conversation_history: List[ChatMessage]) -> List:
    """Convert API messages to LangChain format"""
    messages = []
    for msg in conversation_history:
        if msg.role == "user":
            messages.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            messages.append(AIMessage(content=msg.content))
    return messages

def format_product_info(product: Dict[str, Any]) -> ProductInfo:
    """Format product dictionary to ProductInfo model"""
    return ProductInfo(
        id=product.get("id", ""),
        name=product.get("name", ""),
        brand=product.get("brand", ""),
        price=product.get("price", 0.0),
        description=product.get("description", ""),
        category=product.get("category", ""),
        colors=product.get("colors", []),
        use_cases=product.get("use_cases", []),
        search_reasons=product.get("search_reasons")
    )

@app.get("/", summary="Health Check")
async def root():
    """Health check endpoint"""
    return {"message": "Rufus Commerce Agent API is running", "status": "healthy"}

@app.get("/health", summary="Detailed Health Check")
async def health_check():
    """Detailed health check with system information"""
    return {
        "status": "healthy",
        "service": "Rufus Commerce Agent API",
        "version": "1.0.0",
        "openai_configured": bool(os.getenv("OPENAI_API_KEY")),
        "active_sessions": len(agent_sessions)
    }

@app.post("/chat", response_model=ChatResponse, summary="General Chat")
async def chat(request: ChatRequest):
    """
    General chat endpoint that handles all types of user interactions:
    - General conversation ("What can you do?")
    - Product search ("Find running shoes")
    - Product questions ("What colors does it come in?")
    
    The agent automatically detects user intent and routes to appropriate handlers.
    """
    try:
        agent = get_or_create_agent(request.session_id)
        
        # Prepare conversation history
        if request.conversation_history:
            messages = convert_to_langchain_messages(request.conversation_history)
            messages.append(HumanMessage(content=request.message))
        else:
            messages = [HumanMessage(content=request.message)]
        
        # Get response from agent
        result = agent.chat_with_history(messages)
        
        # Extract response message
        ai_response = "I'm having trouble processing your request right now. Please try again."
        for message in reversed(result.get("messages", [])):
            if isinstance(message, AIMessage):
                ai_response = message.content
                break
        
        # Format search results
        search_results = None
        if result.get("search_results"):
            search_results = [format_product_info(product) for product in result["search_results"]]
        
        # Format product context
        product_context = None
        if result.get("product_context"):
            product_context = format_product_info(result["product_context"])
        
        return ChatResponse(
            message=ai_response,
            session_id=request.session_id,
            user_intent=result.get("user_intent"),
            search_results=search_results,
            product_context=product_context
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat processing error: {str(e)}")

@app.post("/search", response_model=ChatResponse, summary="Product Search")
async def search_products(request: ProductSearchRequest):
    """
    Dedicated product search endpoint for text-based queries.
    
    Examples:
    - "Nike running shoes under $200"
    - "Women's jeans"
    - "Bluetooth headphones"
    """
    try:
        agent = get_or_create_agent(request.session_id)
        
        # Create search message
        messages = [HumanMessage(content=request.query)]
        
        # Get response from agent
        result = agent.chat_with_history(messages)
        
        # Extract response message
        ai_response = "No products found for your search."
        for message in reversed(result.get("messages", [])):
            if isinstance(message, AIMessage):
                ai_response = message.content
                break
        
        # Format search results
        search_results = []
        if result.get("search_results"):
            search_results = [format_product_info(product) for product in result["search_results"][:request.max_results]]
        
        return ChatResponse(
            message=ai_response,
            session_id=request.session_id,
            user_intent=result.get("user_intent"),
            search_results=search_results,
            product_context=None
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search processing error: {str(e)}")

@app.post("/search/image", response_model=ChatResponse, summary="Image-based Product Search")
async def search_by_image(
    file: UploadFile = File(..., description="Product image file"),
    message: str = Form(default="Find similar products", description="Optional search message"),
    session_id: str = Form(default="default", description="Session identifier")
):
    """
    Image-based product search endpoint.
    
    Upload a product image to find similar items in the catalog.
    Supports common image formats: JPEG, PNG, WebP.
    """
    try:
        # Validate file type
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        agent = get_or_create_agent(session_id)
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name
        
        try:
            # Process image with agent
            messages = [HumanMessage(content=message)]
            result = agent.chat_with_history(messages, image_path=temp_file_path)
            
            # Extract response message
            ai_response = "I couldn't process the image. Please try again."
            for msg in reversed(result.get("messages", [])):
                if isinstance(msg, AIMessage):
                    ai_response = msg.content
                    break
            
            # Format search results
            search_results = []
            if result.get("search_results"):
                search_results = [format_product_info(product) for product in result["search_results"]]
            
            return ChatResponse(
                message=ai_response,
                session_id=session_id,
                user_intent=result.get("user_intent"),
                search_results=search_results,
                product_context=None
            )
            
        finally:
            # Clean up temporary file
            os.unlink(temp_file_path)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image processing error: {str(e)}")

@app.get("/products", summary="Get All Products")
async def get_products():
    """
    Get all products in the catalog.
    
    Returns the complete product catalog with details.
    """
    try:
        from utils.catalog import ProductCatalog
        catalog = ProductCatalog()
        products = catalog.get_all_products()
        
        return {
            "products": [format_product_info(product) for product in products],
            "total_count": len(products)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Catalog access error: {str(e)}")

@app.get("/products/{product_id}", response_model=ProductInfo, summary="Get Product by ID")
async def get_product(product_id: str):
    """
    Get detailed information about a specific product.
    """
    try:
        from utils.catalog import ProductCatalog
        catalog = ProductCatalog()
        products = catalog.get_all_products()
        
        product = next((p for p in products if p["id"] == product_id), None)
        if not product:
            raise HTTPException(status_code=404, detail="Product not found")
        
        return format_product_info(product)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Product retrieval error: {str(e)}")

@app.delete("/sessions/{session_id}", summary="Clear Session")
async def clear_session(session_id: str):
    """
    Clear a specific session and its conversation history.
    """
    if session_id in agent_sessions:
        del agent_sessions[session_id]
        return {"message": f"Session {session_id} cleared successfully"}
    else:
        raise HTTPException(status_code=404, detail="Session not found")

@app.get("/sessions", summary="List Active Sessions")
async def list_sessions():
    """
    List all active sessions.
    """
    return {
        "active_sessions": list(agent_sessions.keys()),
        "total_count": len(agent_sessions)
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return {"error": "Endpoint not found", "details": str(exc)}

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return {"error": "Internal server error", "details": str(exc)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000
    )