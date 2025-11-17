#!/usr/bin/env python3
"""
Transcription Server Startup Script
Initializes Whisper models and starts the Flask API server
"""

import sys
import os
import subprocess

def check_dependencies():
    """Check if required packages are installed"""
    try:
        import torch
        import transformers
        import librosa
        import flask
        import pyannote.audio
        print("✓ All dependencies are installed")
        return True
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        print("Please install dependencies with: pip install -r server_requirements.txt")
        return False

def check_gpu():
    """Check GPU availability"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            print(f"✓ GPU available: {gpu_count} device(s)")
            for i in range(gpu_count):
                gpu_name = torch.cuda.get_device_name(i)
                print(f"  Device {i}: {gpu_name}")
        else:
            print("⚠ No GPU available, will use CPU (slower)")
    except Exception as e:
        print(f"⚠ Could not check GPU: {e}")

def main():
    print("🎤 Transcription Server Startup")
    print("=" * 40)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check GPU
    check_gpu()
    
    print("\n🚀 Starting server...")
    print("Frontend: Open transcription_editor.html in your browser")
    print("Backend API: http://localhost:5000")
    print("Health check: http://localhost:5000/api/health")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 40)
    
    # Import and run the server
    try:
        from server import app, initialize_models
        
        # Initialize models
        print("Loading AI models (this may take a few minutes)...")
        initialize_models()
        
        # Start Flask server
        app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
        
    except KeyboardInterrupt:
        print("\n👋 Server stopped")
    except Exception as e:
        print(f"❌ Server error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 