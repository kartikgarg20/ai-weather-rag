"""
Quick troubleshooting script for LangSmith integration.
Use this to quickly diagnose common issues.
"""
import sys
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def print_section(title):
    """Print a section header."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def check_env_file():
    """Check if .env file exists and is readable."""
    print_section("1. Checking .env File")
    
    env_path = PROJECT_ROOT / ".env"
    
    if env_path.exists():
        print(f"✓ .env file found at: {env_path}")
        try:
            with open(env_path, 'r') as f:
                lines = f.readlines()
            print(f"✓ .env file is readable ({len(lines)} lines)")
            
            # Check for LANGSMITH_API_KEY
            has_key = any('LANGSMITH_API_KEY' in line for line in lines)
            if has_key:
                print("✓ LANGSMITH_API_KEY is present in .env")
            else:
                print("✗ LANGSMITH_API_KEY is missing from .env")
            
            # Show content (masked)
            print("\n  .env content:")
            for line in lines:
                if 'LANGSMITH' in line:
                    key, value = line.split('=', 1)
                    masked_value = f"{value[:10]}...{value[-5:]}" if len(value) > 15 else value
                    print(f"    {key}={masked_value}")
        
        except Exception as e:
            print(f"✗ Error reading .env file: {e}")
    else:
        print(f"✗ .env file not found at: {env_path}")
        print(f"  Create it from .env.example:")
        print(f"  cp .env.example .env")


def check_environment_variables():
    """Check environment variables."""
    print_section("2. Checking Environment Variables")
    
    api_key = os.getenv("LANGSMITH_API_KEY")
    project = os.getenv("LANGSMITH_PROJECT")
    endpoint = os.getenv("LANGSMITH_ENDPOINT")
    
    if api_key:
        masked = f"{api_key[:10]}...{api_key[-5:]}"
        print(f"✓ LANGSMITH_API_KEY: {masked}")
    else:
        print(f"✗ LANGSMITH_API_KEY: NOT SET")
    
    if project:
        print(f"✓ LANGSMITH_PROJECT: {project}")
    else:
        print(f"⚠ LANGSMITH_PROJECT: not set (using default)")
    
    if endpoint:
        print(f"✓ LANGSMITH_ENDPOINT: {endpoint}")
    else:
        print(f"⚠ LANGSMITH_ENDPOINT: not set (using default)")


def check_packages():
    """Check if required packages are installed."""
    print_section("3. Checking Required Packages")
    
    packages = ['langsmith', 'langchain', 'langgraph', 'streamlit']
    
    for package in packages:
        try:
            mod = __import__(package)
            version = getattr(mod, '__version__', 'unknown')
            print(f"✓ {package}: {version}")
        except ImportError:
            print(f"✗ {package}: NOT INSTALLED")
            print(f"  Install with: pip install {package}")


def check_imports():
    """Check if project imports work."""
    print_section("4. Checking Project Imports")
    
    try:
        from src.cfg.setting import get_settings
        print(f"✓ src.cfg.setting: OK")
        
        from src.app.tools.langsmith_client import get_langsmith_client
        print(f"✓ src.app.tools.langsmith_client: OK")
        
        from src.app.graph import PipelineExecutor
        print(f"✓ src.app.graph: OK")
        
        from src.ui.streamlit_app import main
        print(f"✓ src.ui.streamlit_app: OK")
    
    except ImportError as e:
        print(f"✗ Import error: {e}")


def check_langsmith_client():
    """Check LangSmith client initialization."""
    print_section("5. Checking LangSmith Client")
    
    try:
        from src.app.tools.langsmith_client import get_langsmith_client
        
        manager = get_langsmith_client()
        
        if manager.is_enabled():
            print("✓ LangSmith client is ENABLED")
            client = manager.get_client()
            if client:
                print(f"✓ LangSmith client instance created: {type(client)}")
        else:
            print("✗ LangSmith client is DISABLED")
            error = manager.get_error_message()
            if error:
                print(f"  Error: {error}")
    
    except Exception as e:
        print(f"✗ Error checking LangSmith client: {e}")


def check_network():
    """Check network connectivity to LangSmith."""
    print_section("6. Checking Network Connectivity")
    
    try:
        import socket
        
        # Check DNS
        try:
            ip = socket.gethostbyname('smith.langchain.com')
            print(f"✓ DNS resolution: smith.langchain.com -> {ip}")
        except socket.gaierror:
            print(f"✗ DNS resolution failed for smith.langchain.com")
            return
        
        # Check port 443
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(5)
            result = sock.connect_ex(('smith.langchain.com', 443))
            sock.close()
            
            if result == 0:
                print(f"✓ Port 443 (HTTPS): Open and reachable")
            else:
                print(f"✗ Port 443 (HTTPS): Connection refused")
        except Exception as e:
            print(f"⚠ Port check error: {e}")
    
    except Exception as e:
        print(f"✗ Network check failed: {e}")


def run_all_checks():
    """Run all diagnostic checks."""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*58 + "║")
    print("║" + "  LANGSMITH INTEGRATION TROUBLESHOOTING".center(58) + "║")
    print("║" + " "*58 + "║")
    print("╚" + "="*58 + "╝")
    
    check_env_file()
    check_environment_variables()
    check_packages()
    check_imports()
    check_langsmith_client()
    check_network()
    
    print_section("✓ Troubleshooting Complete")
    print("\nIf all checks pass, you're ready to go!")
    print("Start the app with: streamlit run src/ui/streamlit_app.py\n")


if __name__ == "__main__":
    try:
        run_all_checks()
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
