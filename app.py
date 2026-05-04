"""
Hugging Face Spaces deployment file for Rufus Commerce Agent
"""

import os
import sys
import gradio as gr

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import your existing Gradio app
from gradio_app import create_interface

# Create the interface
demo = create_interface()

from gradio_app import custom_css

# Launch the app - Hugging Face Spaces will handle the server configuration
demo.launch(theme=gr.themes.Default(), css=custom_css)