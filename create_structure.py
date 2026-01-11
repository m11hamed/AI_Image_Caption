"""
Create project directory structure
Run this script: python create_structure.py
"""
import os
import sys

def create_directory(path):
    """Create a directory if it doesn't exist"""
    try:
        os.makedirs(path, exist_ok=True)
        print(f"  ✓ Created: {path}")
        return True
    except Exception as e:
        print(f"  ✗ Failed to create {path}: {e}")
        return False

def create_file(path, content=""):
    """Create a file with content"""
    try:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"  ✓ Created: {path}")
        return True
    except Exception as e:
        print(f"  ✗ Failed to create {path}: {e}")
        return False

def main():
    print("="*80)
    print("Setting up AI Image Caption project structure...")
    print("="*80)

    # Create directories
    print("\n[1/3] Creating directories...")
    directories = [
        "data/flickr8k",
        "src/data",
        "src/models",
        "src/train",
        "src/train/configs",
        "src/eval",
        "reports",
        "checkpoints"
    ]

    success_count = 0
    for directory in directories:
        if create_directory(directory):
            success_count += 1

    print(f"\n  Created {success_count}/{len(directories)} directories")

    # Create __init__.py files
    print("\n[2/3] Creating Python package files...")
    init_files = [
        "src/__init__.py",
        "src/data/__init__.py",
        "src/models/__init__.py",
        "src/train/__init__.py",
        "src/eval/__init__.py"
    ]

    success_count = 0
    for init_file in init_files:
        if create_file(init_file, "# Auto-generated package file\n"):
            success_count += 1

    print(f"\n  Created {success_count}/{len(init_files)} package files")

    # Create .gitkeep files
    print("\n[3/3] Creating .gitkeep files...")
    gitkeep_files = [
        "data/flickr8k/.gitkeep",
        "checkpoints/.gitkeep"
    ]

    success_count = 0
    for gitkeep_file in gitkeep_files:
        if create_file(gitkeep_file, ""):
            success_count += 1

    print(f"\n  Created {success_count}/{len(gitkeep_files)} .gitkeep files")

    print("\n" + "="*80)
    print("✓ Setup complete!")
    print("="*80)
    print("\nNext steps:")
    print("  1. Run: python generate_project_files.py (to create all code files)")
    print("  2. Run: pip install -r requirements.txt (after requirements.txt is created)")
    print("  3. Download Flickr8k dataset (see data/README.md when created)")
    print("="*80)

if __name__ == "__main__":
    main()
