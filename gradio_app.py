import gradio as gr
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agent.graph import RufusCommerceAgent

# Load environment variables
load_dotenv()

# Check for OpenAI API key
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY environment variable not set! Please create a .env file with your OpenAI API key.")

# Session-based agent instances for better isolation
session_agents = {}

def get_session_agent(request: gr.Request):
    """Get or create agent for current session"""
    session_id = request.session_hash
    if session_id not in session_agents:
        session_agents[session_id] = RufusCommerceAgent()
    return session_agents[session_id]

def chat_with_rufus(message, history, image=None, request: gr.Request = None):
    """Main chat function for Gradio interface"""
    try:
        # Get session-specific agent
        rufus_agent = get_session_agent(request)
        
        # Handle image upload
        image_path = None
        if image is not None:
            # Gradio provides a file path when image is uploaded
            image_path = image.name if hasattr(image, 'name') else str(image)
        
        # Convert Gradio history to LangChain messages
        langchain_messages = []
        for msg in history:
            if msg["role"] == "user":
                langchain_messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                langchain_messages.append(AIMessage(content=msg["content"]))
        
        # Add current message
        langchain_messages.append(HumanMessage(content=message))
        
        # Get response from agent with full conversation history
        result = rufus_agent.chat_with_history(langchain_messages, image_path)

        # Extract the NEW AI response (should be the last AI message after our input)
        messages = result.get("messages", [])
        
        # Find the last AI message (most recent response) - same logic as rufus_commerce_agent.py
        ai_response = "I'm having trouble processing your request right now. Please try again."
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                ai_response = message.content
                break
        
        # Add product context information if available
        product_context = result.get("product_context")
        if product_context:
            ai_response += f"\n\n🔍 **Currently discussing:** {product_context['name']} by {product_context['brand']} - ${product_context['price']}\n"
        else:
            # Only show search results if no product context (i.e., new search)
            search_results = result.get("search_results", [])
            if search_results:
                # ai_response += f"\n\n📋 **Found {len(search_results)} product(s):**\n"
                for i, product in enumerate(search_results[:3], 1):  # Show top 3
                    # ai_response += f"{i}. **{product['name']}** - ${product['price']}\n"
                    pass
                
                if len(search_results) > 3:
                    pass
                    # ai_response += f"... and {len(search_results) - 3} more products\n"
        
        return ai_response
        
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        print(f"Gradio chat error: {e}")
        return error_msg

def get_examples():
    """Return example prompts for users"""
    return [
        "Hi, What's your name?",
        "What can you do?",
        "Recommend running shoes",
        "Show me Nike products", 
        "I need a t-shirt for sports",
        "Find me some jeans"
    ]

# Custom CSS for better styling
custom_css = """
.gradio-container {
    max-width: 800px !important;
    margin: auto !important;
}
.chat-message {
    padding: 10px !important;
}
"""

# Create the Gradio interface
def create_interface():
    with gr.Blocks(css=custom_css, title="Rufus - AI Shopping Assistant") as demo:
        
        gr.HTML("""
        <div style="text-align: center; margin-bottom: 20px;">
            <h1>🛒 Rufus - AI Shopping Assistant</h1>
            <p>Your intelligent shopping companion for product recommendations and search</p>
        </div>
        """)
        
        with gr.Column():
            with gr.Row():
                chatbot = gr.Chatbot(
                    height=500,
                    label="Chat with Rufus",
                    show_label=True,
                    type='messages',
                    scale=3
                )
                
                with gr.Column(scale=1):
                    image_upload = gr.File(
                        label="Upload Product Image",
                        file_types=["image"],
                        type="filepath"
                    )
                    
                    gr.Textbox(
                        value="""• Chat: Ask for product recommendations
• Search: "Find Nike shoes" or "Show headphones"
• Image: Upload a product photo to find similar items
• Price: "Find jeans under $200"
• Brand: "Show me Nike products"
• Category: "I need running gear" """,
                        label="How to use",
                        interactive=False,
                        lines=9,
                        max_lines=9,
                        elem_classes="left-align-text"
                    )
            
            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Ask me about products, or upload an image to search...",
                    label="Message",
                    scale=5,
                    lines=2
                )
                send_btn = gr.Button("Send", scale=1, variant="primary")

        # Example prompts
        with gr.Row():
            gr.Examples(
                examples=get_examples(),
                inputs=msg,
                label="Try these examples:"
            )
        
        # Chat functionality
        def respond(message, chat_history, image, request: gr.Request):
            if not message.strip() and not image:
                return chat_history, ""
            
            # Get bot response with session-specific agent
            bot_response = chat_with_rufus(message, chat_history, image, request)
            
            # Update chat history using OpenAI messages format
            chat_history.append({"role": "user", "content": message})
            chat_history.append({"role": "assistant", "content": bot_response})
            
            return chat_history, ""
        
        # Event handlers
        msg.submit(
            respond, 
            [msg, chatbot, image_upload], 
            [chatbot, msg], 
            queue=False
        ).then(
            lambda: None, None, image_upload, queue=False  # Clear image after sending
        )
        
        send_btn.click(
            respond, 
            [msg, chatbot, image_upload], 
            [chatbot, msg], 
            queue=False
        ).then(
            lambda: None, None, image_upload, queue=False  # Clear image after sending
        )
        
        # Clear chat functionality
        clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")
        clear_btn.click(lambda: ([], None), outputs=[chatbot, image_upload])
    
    return demo

def main():
    """Main function to launch the Gradio app"""
    print("🚀 Starting Rufus Gradio Interface...")
    print("📋 Checking environment...")
    
    # Verify agent can be initialized
    try:
        # Test session agent creation
        test_agent = RufusCommerceAgent()
        print("✅ Rufus agent initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize agent: {e}")
        return
    
    # Create and launch interface
    demo = create_interface()
    
    print("🌐 Launching Gradio interface...")
    demo.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7860,
        share=False,  # Set to True to create public link
        show_error=True,
        quiet=False
    )

if __name__ == "__main__":
    main()