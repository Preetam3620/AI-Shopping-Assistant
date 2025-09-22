import os
import sys
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from agent.graph import RufusCommerceAgent

# Load environment variables
load_dotenv()

# Ensure OpenAI API key is set
if not os.getenv("OPENAI_API_KEY"):
    print("Error: OPENAI_API_KEY environment variable not set!")
    print("Please create a .env file with your OpenAI API key:")
    print("OPENAI_API_KEY=your_api_key_here")
    sys.exit(1)


class RufusChat:
    """Interactive chat interface for Rufus Commerce Agent"""
    
    def __init__(self):
        self.agent = RufusCommerceAgent()
        self.conversation_history = []  # Store LangChain messages for conversation memory
    
    def print_welcome(self):
        """Print welcome message"""
        print("=" * 60)
        print("🛒 Welcome to Rufus - Your AI Shopping Assistant!")
        print("=" * 60)
        print("\nI can help you with:")
        print("• General conversation and questions about my capabilities")
        print("• Text-based product recommendations (e.g., 'Find running shoes')")
        print("• Image-based product search (upload product images)")
        print("\nAvailable commands:")
        print("• 'quit', 'exit', 'q' - Exit the chat")
        print("• 'image <path>' - Search using an image file")
        print("• 'help' - Show this help message")
        print("\nType your message and press Enter to start!\n")
    
    def print_help(self):
        """Print help message"""
        print("\n" + "=" * 50)
        print("🔍 Rufus Help")
        print("=" * 50)
        print("\nHow to use me:")
        print("\n1. General Conversation:")
        print("   • 'Hello!' - Say hi and learn about my features")
        print("   • 'What can you do?' - Learn about my capabilities")
        print("\n2. Text-Based Product Search:")
        print("   • 'Recommend running shoes'")
        print("   • 'Find a Nike t-shirt for sports'")
        print("   • 'Show me headphones under $200'")
        print("   • 'I need a water bottle for hiking'")
        print("\n3. Image-Based Product Search:")
        print("   • 'image path/to/product.jpg' - Search using image")
        print("   • Upload any product image to find similar items")
        print("\n4. Workflow Visualization:")
        print("   • 'workflow' - Generate and view the LangGraph workflow diagram")
        print("\n5. Sample Product Categories:")
        print("   • Footwear: Running shoes, casual shoes")
        print("   • Clothing: T-shirts, jeans, jackets, activewear")
        print("   • Electronics: Smartphones, headphones")
        print("   • Accessories: Water bottles, bags")
        print("\nJust type naturally - I'll understand what you're looking for!")
        print("=" * 50 + "\n")
    
    def process_message(self, user_input: str):
        """Process user message and get response"""
        try:
            # Check for workflow visualization command
            if user_input.lower() == "workflow":
                self.visualize_workflow()
                return

            # Check for image command
            image_path = None
            if user_input.startswith("image "):
                image_path = user_input[6:].strip()
                if not os.path.exists(image_path):
                    print(f"❌ Image not found: {image_path}")
                    return
                user_input = "Please analyze this product image and find similar items."
                  
            # Add current user message to conversation history
            self.conversation_history.append(HumanMessage(content=user_input))
            
            # Get response from agent with conversation history
            result = self.agent.chat_with_history(self.conversation_history, image_path)
                        
            # Extract the NEW AI response (should be the last AI message after our input)
            messages = result.get("messages", [])
            
            # Find the last AI message (most recent response)
            ai_response = None
            for message in reversed(messages):
                if isinstance(message, AIMessage):
                    ai_response = message.content
                    print(f"\n🤖 Rufus: {message.content}\n")
                    break
            
            # Add AI response to conversation history for future context
            if ai_response:
                self.conversation_history.append(AIMessage(content=ai_response))

            # Show search results if available
            search_results = result.get("search_results")
            if search_results:
                print("📋 Quick Product Summary:")
                for i, product in enumerate(search_results[:3], 1):  # Show top 3
                    print(f"   {i}. {product['name']} - ${product['price']}")
                if len(search_results) > 3:
                    print(f"   ... and {len(search_results) - 3} more")
                print()
                
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Please try again or type 'help' for assistance.\n")

    def visualize_workflow(self):
        """Generate and display the LangGraph workflow visualization"""
        print("\n🎨 Generating Rufus Commerce Agent workflow visualization...")

        try:
            # Generate mermaid diagram from the already compiled graph
            graph_image = self.agent.graph.get_graph(xray=True).draw_mermaid_png()

            # Save the image
            output_path = "rufus_workflow_diagram.png"
            with open(output_path, "wb") as f:
                f.write(graph_image)

            print(f"✅ Workflow diagram saved as: {output_path}")

            # Try to display using PIL
            try:
                from PIL import Image
                import io
                img = Image.open(io.BytesIO(graph_image))
                img.show()
                print("🖼️ Diagram opened in default image viewer")
            except ImportError:
                print("💡 Install PIL to auto-display: pip install pillow")
            except Exception as e:
                print(f"💡 Image saved successfully. Open '{output_path}' to view the workflow diagram")

            # Print ASCII workflow
            self.print_ascii_workflow()

        except Exception as e:
            print(f"❌ Error generating workflow diagram: {e}")
            print("💡 Falling back to ASCII representation...")
            self.print_ascii_workflow()

    def print_ascii_workflow(self):
        """Print ASCII representation of the workflow"""
        print("\n📋 LangGraph Workflow Structure:")
        print("┌─────────────────────────────────────────────┐")
        print("│          RUFUS COMMERCE AGENT WORKFLOW      │")
        print("├─────────────────────────────────────────────┤")
        print("│ START                                       │")
        print("│   ↓                                         │")
        print("│ Intent Classifier (GPT-4o)                 │")
        print("│   ├── conversation → Conversation Handler   │")
        print("│   ├── text_search → Text Search Handler     │")
        print("│   ├── image_search → Image Search Handler   │")
        print("│   └── product_info → Text Search Handler    │")
        print("│                                             │")
        print("│ All handlers → END                          │")
        print("└─────────────────────────────────────────────┘")
        print("\n🔍 Node Details:")
        print("• Intent Classifier: Routes user input to appropriate handler")
        print("• Conversation Handler: General chat and capability explanations")
        print("• Text Search Handler: Product search with advanced scoring")
        print("• Image Search Handler: Visual analysis and similarity matching")
        print("• State Management: Tracks context across entire conversation\n")

    def run(self):
        """Run the interactive chat loop"""
        self.print_welcome()
        
        while True:
            try:
                user_input = input("💬 You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Thank you for using Rufus! Happy shopping!")
                    break
                
                if user_input.lower() == 'help':
                    self.print_help()
                    continue
                
                # Process the message
                self.process_message(user_input)
                
            except KeyboardInterrupt:
                print("\n\n👋 Thank you for using Rufus! Happy shopping!")
                break
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
                print("Please try again.\n")


def main():
    """Main function"""
    chat = RufusChat()
    chat.run()


if __name__ == "__main__":
    main()