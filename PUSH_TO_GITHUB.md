# How to Push Code to GitHub

## Step-by-Step Guide

### 1. Initialize Git Repository (if not already done)
```bash
cd /home/jackytan/ECPS216/Final-proj/picam-face-detection-YOLOmodel
git init
```

### 2. Add Remote Repository
```bash
git remote add origin https://github.com/monteluka/picam-face-detection.git
# Or if remote already exists:
git remote set-url origin https://github.com/monteluka/picam-face-detection.git
```

### 3. Create a New Branch
```bash
# Create and switch to a new branch
git checkout -b optimization-version

# Or create branch without switching
git branch optimization-version
git checkout optimization-version
```

### 4. Add Files to Staging
```bash
# Add all files
git add .

# Or add specific files
git add main.py
git add *.py
git add *.md
```

### 5. Commit Changes
```bash
git commit -m "Your commit message here"
```

### 6. Push to GitHub

#### First Time Push (Create Branch on Remote)
```bash
git push -u origin optimization-version
```

#### Subsequent Pushes
```bash
git push origin optimization-version
```

### 7. Alternative: Push to Main Branch
If you want to push to the main branch instead:
```bash
git checkout main
git merge optimization-version
git push origin main
```

## Quick Command Summary

```bash
# Complete workflow
cd /home/jackytan/ECPS216/Final-proj/picam-face-detection-YOLOmodel
git init
git remote add origin https://github.com/monteluka/picam-face-detection.git
git checkout -b optimization-version
git add .
git commit -m "Add optimizations"
git push -u origin optimization-version
```

## Authentication

If you encounter authentication issues:

1. **Use Personal Access Token:**
   - Go to GitHub Settings → Developer settings → Personal access tokens
   - Create a token with `repo` permissions
   - Use token as password when pushing

2. **Or use SSH:**
   ```bash
   git remote set-url origin git@github.com:monteluka/picam-face-detection.git
   ```

## Notes

- Make sure you have write access to the repository
- Large files (like model files) may need Git LFS
- Check `.gitignore` to ensure sensitive files are not committed

