#!/usr/bin/env python3
"""
Direct Polygon MCP Installation Script

Alternative approach that doesn't rely on UV but uses pip to install
the Polygon MCP server directly from GitHub.
"""

import os
import sys
import subprocess
import tempfile
import shutil
from pathlib import Path

def install_polygon_mcp_direct():
    """Install Polygon MCP server directly using pip"""
    print("Installing Polygon MCP server directly from GitHub...")
    
    try:
        # Install directly from GitHub using pip
        cmd = [
            sys.executable, "-m", "pip", "install", 
            "git+https://github.com/polygon-io/mcp_polygon.git@v0.4.0"
        ]
        
        print(f"Running: {' '.join(cmd)}")
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print("✅ Successfully installed Polygon MCP server")
            return True
        else:
            print(f"❌ Installation failed:")
            print(f"   stdout: {result.stdout}")
            print(f"   stderr: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ Installation timed out")
        return False
    except Exception as e:
        print(f"❌ Installation error: {e}")
        return False

def create_direct_mcp_config():
    """Create MCP configuration that uses Python directly"""
    project_root = Path(__file__).parent.parent
    
    # Configuration that uses Python directly instead of uvx
    config = {
        "mcpServers": {
            "task-master-ai": {
                "command": "npx",
                "args": ["-y", "--package=task-master-ai", "task-master-ai"],
                "env": {
                    "ANTHROPIC_API_KEY": "YOUR_ANTHROPIC_API_KEY_HERE",
                    "PERPLEXITY_API_KEY": "YOUR_PERPLEXITY_API_KEY_HERE",
                    "OPENAI_API_KEY": "YOUR_OPENAI_KEY_HERE",
                    "GOOGLE_API_KEY": "YOUR_GOOGLE_KEY_HERE",
                    "XAI_API_KEY": "YOUR_XAI_KEY_HERE",
                    "OPENROUTER_API_KEY": "YOUR_OPENROUTER_KEY_HERE",
                    "MISTRAL_API_KEY": "YOUR_MISTRAL_KEY_HERE",
                    "AZURE_OPENAI_API_KEY": "YOUR_AZURE_KEY_HERE",
                    "OLLAMA_API_KEY": "YOUR_OLLAMA_API_KEY_HERE"
                }
            },
            "polygon-io": {
                "command": "python",
                "args": ["-m", "mcp_polygon"],
                "env": {
                    "POLYGON_API_KEY": "YOUR_POLYGON_API_KEY_HERE"
                }
            }
        }
    }
    
    import json
    
    # Update configuration files
    config_files = [
        project_root / ".cursor" / "mcp.json",
        project_root / ".windsurf" / "mcp.json"
    ]
    
    for config_file in config_files:
        try:
            config_file.parent.mkdir(exist_ok=True)
            
            with open(config_file, 'w') as f:
                json.dump(config, f, indent=2)
            
            print(f"✅ Updated {config_file}")
            
        except Exception as e:
            print(f"❌ Failed to update {config_file}: {e}")

def test_installation():
    """Test if the installation worked"""
    print("\nTesting installation...")
    
    try:
        # Try to import the module
        result = subprocess.run([
            sys.executable, "-c", "import mcp_polygon; print('Import successful')"
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            print("✅ Module can be imported successfully")
            return True
        else:
            print(f"❌ Import failed: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def main():
    print("Polygon MCP Direct Installation")
    print("=" * 40)
    print("This script will install the Polygon MCP server directly using pip")
    print("instead of relying on UV, which seems to have issues on your system.")
    print()
    
    # Step 1: Install
    if install_polygon_mcp_direct():
        print()
        
        # Step 2: Update configuration
        print("Updating MCP configuration files...")
        create_direct_mcp_config()
        print()
        
        # Step 3: Test
        if test_installation():
            print("\n🎉 Installation completed successfully!")
            print("\nNext steps:")
            print("1. Set your POLYGON_API_KEY in your .env file")
            print("2. Set POLYGON_USE_MCP_SERVER=true")
            print("3. Restart your Claude client")
            print("4. The MCP server should now be available as 'polygon-io'")
        else:
            print("\n⚠️  Installation completed but tests failed")
            print("The MCP server might still work - try restarting Claude")
    else:
        print("\n❌ Installation failed")
        print("Please check the error messages above")

if __name__ == "__main__":
    main()