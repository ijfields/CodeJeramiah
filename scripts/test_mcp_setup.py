#!/usr/bin/env python3
"""
Test MCP Setup Script

This script tests the Polygon MCP integration setup without requiring
the actual MCP server to be running. It validates:

1. UV installation and accessibility
2. Configuration file format
3. Environment variables
4. Hybrid client initialization
5. Graceful fallback behavior
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from typing import Dict, Any

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

def test_uv_installation():
    """Test if UV is properly installed and accessible"""
    print("Testing UV installation...")
    
    try:
        # Test UV via Python module
        result = subprocess.run([sys.executable, "-m", "uv", "--version"], 
                              capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            print(f"✅ UV is installed: {result.stdout.strip()}")
            return True
        else:
            print(f"❌ UV installation issue: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ UV test failed: {e}")
        return False

def test_mcp_configuration():
    """Test MCP configuration files"""
    print("\nTesting MCP configuration...")
    
    config_files = [
        project_root / ".cursor" / "mcp.json",
        project_root / ".windsurf" / "mcp.json"
    ]
    
    success = True
    
    for config_file in config_files:
        try:
            if config_file.exists():
                with open(config_file, 'r') as f:
                    config = json.load(f)
                
                # Check for polygon-io server
                if "polygon-io" in config.get("mcpServers", {}):
                    polygon_config = config["mcpServers"]["polygon-io"]
                    
                    if polygon_config.get("command") == "python":
                        print(f"✅ {config_file.name}: Polygon MCP server configured correctly")
                    else:
                        print(f"⚠️  {config_file.name}: Unexpected command: {polygon_config.get('command')}")
                        success = False
                else:
                    print(f"⚠️  {config_file.name}: No polygon-io server found")
                    success = False
            else:
                print(f"⚠️  {config_file}: File not found")
                success = False
                
        except Exception as e:
            print(f"❌ {config_file}: Error reading config: {e}")
            success = False
    
    return success

def test_environment_variables():
    """Test environment variables setup"""
    print("\nTesting environment variables...")
    
    from dotenv import load_dotenv
    load_dotenv()
    
    # Test Polygon API key
    api_key = os.getenv("POLYGON_API_KEY")
    if api_key and len(api_key) > 10:
        print(f"✅ POLYGON_API_KEY is set (length: {len(api_key)})")
        api_key_valid = True
    else:
        print("⚠️  POLYGON_API_KEY not set or too short")
        api_key_valid = False
    
    # Test MCP preference
    use_mcp = os.getenv("POLYGON_USE_MCP_SERVER", "false").lower() == "true"
    print(f"ℹ️  POLYGON_USE_MCP_SERVER: {use_mcp}")
    
    return api_key_valid

def test_hybrid_client():
    """Test hybrid client initialization"""
    print("\nTesting hybrid client...")
    
    try:
        sys.path.append(str(project_root / "libs" / "data_sources"))
        from polygon_hybrid_client import PolygonHybridClient
        
        # Test with MCP disabled (should always work)
        client = PolygonHybridClient(prefer_mcp=False)
        print(f"✅ Hybrid client initialized successfully")
        print(f"   - API Key available: {client.has_api_key}")
        print(f"   - MCP Server detected: {client.has_mcp_server}")
        print(f"   - Flat file directory: {client.flat_file_dir.exists()}")
        
        return True
        
    except Exception as e:
        print(f"❌ Hybrid client initialization failed: {e}")
        return False

def test_polygon_mcp_command():
    """Test if the Polygon MCP command can be executed"""
    print("\nTesting Polygon MCP server command...")
    
    try:
        # Test the exact command from MCP config
        cmd = [
            sys.executable, "-m", "uv", "tool", "run", 
            "--from", "git+https://github.com/polygon-io/mcp_polygon@v0.4.0", 
            "mcp_polygon", "--help"
        ]
        
        print(f"Running command: {' '.join(cmd[:8])}... (truncated)")
        print("This may take a few moments on first run...")
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0:
            print("✅ Polygon MCP server command executed successfully")
            if "usage:" in result.stdout.lower() or "help" in result.stdout.lower():
                print("   Command produced expected help output")
            return True
        else:
            print(f"⚠️  Command returned non-zero exit code: {result.returncode}")
            if result.stderr:
                print(f"   Error: {result.stderr[:200]}...")
            return False
            
    except subprocess.TimeoutExpired:
        print("⚠️  Command timed out (this is common on first run)")
        print("   The MCP server is likely downloading dependencies")
        return False
    except Exception as e:
        print(f"❌ Command test failed: {e}")
        return False

def test_integration_workflow():
    """Test a complete integration workflow"""
    print("\nTesting integration workflow...")
    
    try:
        # Import strategy mixin
        sys.path.append(str(project_root / "libs" / "lumibot_helpers"))
        from polygon_mcp_integration import LumibotMCPIntegration
        
        # Test initialization with MCP disabled
        integration = LumibotMCPIntegration(enable_mcp=False)
        print("✅ MCP integration helper initialized")
        
        # Test market status (should fallback gracefully)
        is_open = integration.is_market_open()
        print(f"   Market status check: {'OPEN' if is_open else 'CLOSED/UNKNOWN'}")
        
        # Test news sentiment (should handle gracefully)
        sentiment = integration.get_news_sentiment_score("AAPL")
        print(f"   News sentiment test: {sentiment:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Integration workflow test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("Polygon MCP Integration Setup Test")
    print("=" * 50)
    
    results = []
    
    # Run all tests
    results.append(("UV Installation", test_uv_installation()))
    results.append(("MCP Configuration", test_mcp_configuration()))
    results.append(("Environment Variables", test_environment_variables()))
    results.append(("Hybrid Client", test_hybrid_client()))
    results.append(("MCP Command", test_polygon_mcp_command()))
    results.append(("Integration Workflow", test_integration_workflow()))
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, success in results:
        status = "PASS" if success else "FAIL"
        icon = "✅" if success else "❌"
        print(f"{icon} {test_name:<25} {status}")
        if success:
            passed += 1
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 All tests passed! MCP integration is ready to use.")
        print("\nNext steps:")
        print("1. Set your POLYGON_API_KEY in .env file")
        print("2. Set POLYGON_USE_MCP_SERVER=true to enable MCP")
        print("3. Restart your Claude client")
        print("4. Try the MCP-enhanced strategies")
    else:
        print(f"\n⚠️  {total - passed} tests failed. Please address the issues above.")
        print("\nCommon fixes:")
        print("- Ensure your POLYGON_API_KEY is set")
        print("- Wait for UV to download dependencies on first run")
        print("- Check internet connection for GitHub access")

if __name__ == "__main__":
    main()