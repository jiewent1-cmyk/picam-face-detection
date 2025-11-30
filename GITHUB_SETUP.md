# GitHub Setup and Push Guide

## Prerequisites

1. **GitHub Account:** Make sure you have access to https://github.com/monteluka/picam-face-detection
2. **Git Installed:** Should already be installed on Raspberry Pi

## Step-by-Step Instructions

### Step 1: Configure Git User Information

First, set your Git identity (replace with your GitHub username and email):

```bash
cd /home/jackytan/ECPS216/Final-proj/picam-face-detection-YOLOmodel

# Set your name and email (use your GitHub credentials)
git config user.name "Your Name"
git config user.email "your.email@example.com"

# Or set globally for all repositories
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### Step 2: Initialize Repository (Already Done)

The repository has been initialized. If you need to redo it:

```bash
git init
```

### Step 3: Add Remote Repository

```bash
# Add remote (if not already added)
git remote add origin https://github.com/monteluka/picam-face-detection.git

# Or update existing remote
git remote set-url origin https://github.com/monteluka/picam-face-detection.git

# Verify remote
git remote -v
```

### Step 4: Create and Switch to New Branch

```bash
# Create a new branch called 'optimization-version'
git checkout -b optimization-version

# Verify you're on the new branch
git branch
```

### Step 5: Add All Files

```bash
# Add all files to staging
git add .

# Check what will be committed
git status
```

### Step 6: Commit Changes

```bash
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
```

### Step 7: Push to GitHub

#### Option A: Push New Branch (Recommended)

```bash
# Push the new branch to GitHub (first time)
git push -u origin optimization-version
```

#### Option B: Push to Main Branch

If you want to push to the main branch:

```bash
# Switch to main branch
git checkout main

# Merge your changes
git merge optimization-version

# Push to main
git push origin main
```

### Step 8: Authentication

When you push, GitHub will ask for authentication. You have two options:

#### Option A: Personal Access Token (Recommended)

1. Go to GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
2. Generate new token with `repo` permissions
3. Copy the token
4. When prompted for password, paste the token

#### Option B: SSH Key

1. Generate SSH key:
   ```bash
   ssh-keygen -t ed25519 -C "your.email@example.com"
   ```

2. Add SSH key to GitHub:
   - Copy public key: `cat ~/.ssh/id_ed25519.pub`
   - Go to GitHub → Settings → SSH and GPG keys → New SSH key
   - Paste the key

3. Change remote URL to SSH:
   ```bash
   git remote set-url origin git@github.com:monteluka/picam-face-detection.git
   ```

## Complete Command Sequence

Here's the complete sequence (after setting git config):

```bash
cd /home/jackytan/ECPS216/Final-proj/picam-face-detection-YOLOmodel

# Configure git (one time only)
git config user.name "Your Name"
git config user.email "your.email@example.com"

# Setup remote
git remote add origin https://github.com/monteluka/picam-face-detection.git

# Create branch
git checkout -b optimization-version

# Add and commit
git add .
git commit -m "Add comprehensive optimizations"

# Push to GitHub
git push -u origin optimization-version
```

## Troubleshooting

### Issue: "Permission denied"
- Make sure you have write access to the repository
- Check your authentication (token or SSH key)

### Issue: "Large files"
- Model files might be too large for GitHub (100MB limit)
- Consider using Git LFS: `git lfs install` then `git lfs track "*.onnx"`

### Issue: "Branch already exists on remote"
```bash
# Pull first, then push
git pull origin optimization-version --allow-unrelated-histories
git push origin optimization-version
```

### Issue: "Authentication failed"
- Use Personal Access Token instead of password
- Or set up SSH keys

## After Pushing

1. Go to https://github.com/monteluka/picam-face-detection
2. You should see your new branch `optimization-version`
3. You can create a Pull Request to merge into `main` if desired

