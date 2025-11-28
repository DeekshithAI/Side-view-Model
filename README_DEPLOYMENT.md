# Coconut Disease Predictor - Hugging Face Spaces Deployment

## Quick Start (Hugging Face Spaces)

### Step 1: Prepare Your Repository

1. Make sure all files are committed to GitHub:
   ```bash
   git add .
   git commit -m "Prepare for Hugging Face deployment"
   git push origin main
   ```

### Step 2: Create Hugging Face Space

1. Go to [huggingface.co](https://huggingface.co)
2. Sign in or create account
3. Click on profile → "New Space"
4. Fill in details:
   - **Space name:** `coconut-disease-predictor`
   - **License:** `openrail`
   - **Space SDK:** `Gradio`
   - **Visibility:** `Public`
5. Click "Create Space"

### Step 3: Connect GitHub Repository

1. In your new Space, go to **Settings** → **Linked Repositories**
2. Link your GitHub repository: `Deekshith135/Vaayu_drishti_Version`
3. The space auto-deploys on every push!

### Step 4: Upload Model File (Important!)

The model file needs to be tracked with Git LFS since it's large:

**Option A: Using Git LFS (Recommended)**

```bash
git lfs install
git lfs track "checkpoints/*.h5"
git add .gitattributes checkpoints/phase2_best.h5
git commit -m "Add model file with Git LFS"
git push origin main
```

**Option B: Upload via HF Web Interface**

1. In your Space, click "Files" tab
2. Create folder `checkpoints/`
3. Upload `phase2_best.h5` directly

### Step 5: Update requirements.txt

Already created with necessary dependencies:

- tensorflow
- fastapi
- gradio
- pillow
- numpy

### Step 6: Done! 🎉

Your app will be live at: `https://huggingface.co/spaces/YOUR_USERNAME/coconut-disease-predictor`

---

## File Structure for Deployment

```
repo/
├── app.py                  # Main Gradio app (HF uses this)
├── fastapi_app.py          # Optional: FastAPI version
├── predict.py              # Model predictor
├── config.py               # Configuration
├── ood_detection.py        # Out-of-distribution detector
├── class_mappings.json     # Class labels
├── checkpoints/
│   └── phase2_best.h5      # Model (track with Git LFS)
├── requirements.txt        # Python dependencies
└── README_DEPLOYMENT.md    # This file
```

---

## Troubleshooting

### Model file too large?

- Enable Git LFS: `git lfs install`
- Track model: `git lfs track "checkpoints/*.h5"`

### Out of memory on HF?

- Reduce model size or compress
- Use quantization (TensorFlow Lite)

### App not starting?

Check the **Logs** tab in your Space for error details.

---

## Access Your App

- **Public URL:** `https://huggingface.co/spaces/YOUR_USERNAME/coconut-disease-predictor`
- **Direct link:** Share this URL with anyone
- **Embedded:** Add to website with embed code

---

## Advanced: Add Custom Domain

In Space Settings → Domain, add your own domain (if you have one)

---

**Need help?** Check [Hugging Face Spaces Docs](https://huggingface.co/docs/hub/spaces)
