#!/usr/bin/env python3
"""
Simple launcher for Rufus Gradio UI
"""
import subprocess
import sys
import os

def check_gradio_installed():
    """Check if Gradio is installed"""
    try:
        import gradio
        return True
    except ImportError:
        return False

def main():
    print("🛒 Rufus UI Launcher")
    print("=" * 40)
    
    # Check if we're in the right directory
    if not os.path.exists("gradio_app.py"):
        print("❌ Error: Please run this from the rufus-backend directory")
        print("Expected to find: gradio_app.py")
        sys.exit(1)
    
    # Check if Gradio is installed
    if not check_gradio_installed():
        print("📦 Gradio not found. Installing dependencies...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("✅ Dependencies installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install dependencies: {e}")
            sys.exit(1)
    
    # Launch the Gradio app
    print("🚀 Launching Rufus UI...")
    print("🌐 The interface will open in your browser automatically")
    print("💡 Press Ctrl+C to stop the server")
    print()
    
    try:
        subprocess.run([sys.executable, "gradio_app.py"])
    except KeyboardInterrupt:
        print("\n👋 Rufus UI stopped. Goodbye!")
    except Exception as e:
        print(f"❌ Error running UI: {e}")

if __name__ == "__main__":
    main()