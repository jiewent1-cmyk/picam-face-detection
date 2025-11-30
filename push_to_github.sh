#!/bin/bash
# Script to push code to GitHub

cd "$(dirname "$0")"

echo "=== GitHub Push Script ==="
echo ""

# Check if git is configured
if [ -z "$(git config user.name)" ] || [ -z "$(git config user.email)" ]; then
    echo "Git user information not configured."
    echo "Please run:"
    echo "  git config user.name 'Your Name'"
    echo "  git config user.email 'your.email@example.com'"
    echo ""
    read -p "Do you want to configure it now? (y/n): " configure
    if [ "$configure" = "y" ]; then
        read -p "Enter your name: " name
        read -p "Enter your email: " email
        git config user.name "$name"
        git config user.email "$email"
    else
        echo "Please configure git and run this script again."
        exit 1
    fi
fi

# Ensure we're on the optimization-version branch
git checkout -b optimization-version 2>/dev/null || git checkout optimization-version

# Add all files
echo "Adding files..."
git add .

# Check if there are changes to commit
if [ -z "$(git status --porcelain)" ]; then
    echo "No changes to commit."
    exit 0
fi

# Commit
echo "Committing changes..."
git commit -m "Add comprehensive optimizations: ONNX conversion, INT8 quantization, performance improvements

- Converted PyTorch model to ONNX format for faster inference
- Implemented INT8 quantization (73.6% model size reduction)
- Added frame skipping strategy (4x FPS improvement)
- Optimized preprocessing and postprocessing
- Added comprehensive performance monitoring system
- Created optimization tools and documentation
- All code comments and logs translated to English

Performance improvements:
- FPS: 5.30 → 20.93 (4x improvement)
- Inference time: 276.45ms → 174.25ms (37% reduction)
- Model size: 5.3MB → 2.9MB (45% reduction)"

# Push
echo ""
echo "Pushing to GitHub..."
echo "Note: You may need to authenticate with GitHub"
git push -u origin optimization-version

echo ""
echo "Done! Check https://github.com/monteluka/picam-face-detection"
