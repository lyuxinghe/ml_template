#!/usr/bin/env python3
"""
Setup script to customize the project name for a new project.

Usage:
    python setup_project.py <project_name>

Example:
    python setup_project.py my_awesome_project
"""

import os
import sys
import re
import shutil
from pathlib import Path


def is_valid_package_name(name):
    """Check if the name is a valid Python package name."""
    if not re.match(r'^[a-z][a-z0-9_]*$', name):
        return False
    if name in ['test', 'tests', 'setup', 'src', 'build', 'dist']:
        return False
    return True


def replace_in_file(file_path, old_name, new_name):
    """Replace old package name with new name in a file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Replace imports and package references
        content = content.replace(f'from {old_name}.', f'from {new_name}.')
        content = content.replace(f'import {old_name}', f'import {new_name}')
        content = content.replace(f'name="{old_name}"', f'name="{new_name}"')
        content = content.replace(f'name = "{old_name}"', f'name = "{new_name}"')
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return True
    except Exception as e:
        print(f"Warning: Could not update {file_path}: {e}")
        return False


def setup_project(new_name):
    """Setup the project with a new name."""
    old_name = "ml_template"
    project_root = Path(__file__).parent
    
    print(f"Setting up project: {new_name}")
    print("=" * 60)
    
    # 1. Rename the package directory
    old_pkg_path = project_root / "src" / old_name
    new_pkg_path = project_root / "src" / new_name
    
    if not old_pkg_path.exists():
        print(f"Error: Package directory not found: {old_pkg_path}")
        sys.exit(1)
    
    if new_pkg_path.exists():
        print(f"Error: Target directory already exists: {new_pkg_path}")
        sys.exit(1)
    
    print(f"1. Renaming package: {old_pkg_path.name} -> {new_pkg_path.name}")
    shutil.move(str(old_pkg_path), str(new_pkg_path))
    
    # 2. Update all Python files
    print("2. Updating imports in Python files...")
    python_files = []
    
    # Scripts
    for f in (project_root / "scripts").glob("*.py"):
        python_files.append(f)
    
    # Package files
    for f in new_pkg_path.rglob("*.py"):
        python_files.append(f)
    
    updated_count = 0
    for py_file in python_files:
        if replace_in_file(py_file, old_name, new_name):
            updated_count += 1
    
    print(f"   Updated {updated_count} Python files")
    
    # 3. Update setup.py
    print("3. Updating setup.py...")
    setup_file = project_root / "setup.py"
    if setup_file.exists():
        replace_in_file(setup_file, old_name, new_name)
    
    # 4. Update pyproject.toml
    print("4. Updating pyproject.toml...")
    pyproject_file = project_root / "pyproject.toml"
    if pyproject_file.exists():
        replace_in_file(pyproject_file, old_name, new_name)
    
    print()
    print("=" * 60)
    print("Note: Documentation files (*.md) are not modified.")
    print("      Update them manually if needed.")
    print("=" * 60)
    print(f"✓ Project setup complete!")
    print()
    print("Next steps:")
    print(f"  1. Install the package: pip install -e .")
    print(f"  2. Verify: python -c \"import {new_name}; print({new_name}.__version__)\"")
    print(f"  3. Start training: ./scripts/train.sh mnist_basic_experiment")
    print()
    print(f"Your package is now named: {new_name}")
    print("=" * 60)


def main():
    if len(sys.argv) != 2:
        print("Usage: python setup_project.py <project_name>")
        print()
        print("Example: python setup_project.py my_awesome_project")
        print()
        print("Project name requirements:")
        print("  - Must start with a letter")
        print("  - Can only contain lowercase letters, numbers, and underscores")
        print("  - Must be a valid Python package name")
        sys.exit(1)
    
    new_name = sys.argv[1].lower().strip()
    
    # Validate package name
    if not is_valid_package_name(new_name):
        print(f"Error: '{new_name}' is not a valid Python package name")
        print()
        print("Requirements:")
        print("  - Must start with a letter")
        print("  - Can only contain lowercase letters, numbers, and underscores")
        print("  - Cannot be a reserved name (test, setup, src, etc.)")
        sys.exit(1)
    
    # Confirm
    print(f"This will rename 'ml_template' to '{new_name}' throughout the project.")
    response = input("Continue? [y/N]: ").strip().lower()
    
    if response not in ['y', 'yes']:
        print("Aborted.")
        sys.exit(0)
    
    setup_project(new_name)


if __name__ == "__main__":
    main()
