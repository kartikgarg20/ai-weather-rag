#!/usr/bin/env python3
"""
Diagnostic script to test LangSmith configuration.
Run this before starting the Streamlit app to verify everything is set up correctly.

Usage:
    python scripts/test_langsmith.py
"""
import sys
from pathlib import Path
import logging

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.cfg.setting import get_settings
from src.app.tools.langsmith_client import get_langsmith_client

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def test_langsmith_configuration():
    """Test LangSmith configuration."""
    print("\n" + "="*60)
    print("LANGSMITH CONFIGURATION TEST")
    print("="*60 + "\n")
    
    # Load settings
    print("📋 Loading configuration...")
    settings = get_settings()
    
    print(f"  ✓ Settings loaded")
    print(f"    - LLM Model: {settings.LLM_MODEL}")
    print(f"    - Embedding Model: {settings.EMBEDDING_MODEL}")
    print(f"    - Qdrant Host: {settings.QDRANT_HOST}:{settings.QDRANT_PORT}")
    
    # Test LangSmith configuration
    print("\n🔍 Checking LangSmith configuration...")
    
    if settings.LANGSMITH_API_KEY:
        print(f"  ✓ LANGSMITH_API_KEY is set")
        print(f"    Key (masked): {settings.LANGSMITH_API_KEY[:10]}...{settings.LANGSMITH_API_KEY[-5:]}")
    else:
        print(f"  ✗ LANGSMITH_API_KEY is NOT set")
        print(f"    Set it in .env file or as environment variable")
    
    print(f"  Project Name: {settings.LANGSMITH_PROJECT}")
    print(f"  Endpoint: {settings.LANGSMITH_ENDPOINT}")
    print(f"  Tracing Enabled: {settings.LANGSMITH_TRACING_ENABLED}")
    
    # Validate LangSmith configuration
    print("\n✅ Validating configuration...")
    is_valid, message = settings.validate_langsmith()
    if is_valid:
        print(f"  ✓ {message}")
    else:
        print(f"  ✗ {message}")
    
    # Initialize client manager
    print("\n🚀 Initializing LangSmith client...")
    manager = get_langsmith_client()
    
    if manager.is_enabled():
        print(f"  ✓ LangSmith client initialized successfully")
        print(f"    Project: {settings.LANGSMITH_PROJECT}")
    else:
        error_msg = manager.get_error_message()
        print(f"  ✗ Failed to initialize LangSmith client")
        print(f"    Error: {error_msg}")
    
    # Test dataset creation
    if manager.is_enabled():
        print("\n📊 Testing dataset creation...")
        try:
            dataset_id = manager.create_evaluation_dataset(
                dataset_name="test_dataset",
                description="Test dataset for verification",
                examples=[
                    {
                        "inputs": {"query": "What is the weather?"},
                        "outputs": {"response": "Testing LangSmith integration"}
                    }
                ]
            )
            if dataset_id:
                print(f"  ✓ Successfully created test dataset")
                print(f"    Dataset ID: {dataset_id}")
            else:
                print(f"  ⚠️  Dataset creation returned None")
        except Exception as e:
            print(f"  ✗ Failed to create dataset: {e}")
    
    print("\n" + "="*60)
    print("TEST COMPLETE")
    print("="*60 + "\n")
    
    if manager.is_enabled():
        print("✅ LangSmith is properly configured!")
        print("   You can now run: streamlit run src/ui/streamlit_app.py")
        return 0
    else:
        print("❌ LangSmith configuration has issues.")
        print("   Please check your .env file and ensure LANGSMITH_API_KEY is set correctly.")
        return 1


if __name__ == "__main__":
    try:
        exit_code = test_langsmith_configuration()
        sys.exit(exit_code)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
