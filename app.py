import gradio as gr
import os
import tempfile
import shutil
from predict import MultiTaskPredictor
import config

# Load model once
predictor = None

def load_model():
    global predictor
    if not os.path.exists(config.MODEL_SAVE_PATH):
        raise FileNotFoundError("Model file not found")
    predictor = MultiTaskPredictor(config.MODEL_SAVE_PATH)
    print("Model loaded successfully!")

def predict_image(image):
    """
    Input: PIL Image
    Output: Dictionary with predictions
    """
    if predictor is None:
        load_model()
    
    # Save image temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)
        tmp_path = tmp.name
    
    try:
        result = predictor.predict(tmp_path)
        
        # Format output for display
        if "error" in result:
            output_text = f"❌ Error: {result['error']}\n\nReason: {result.get('reason', 'Unknown')}"
        else:
            output_text = f"""
✅ **Prediction Result**

🌴 **Plant Part:** {result['part']['prediction']}
   Confidence: {result['part']['confidence']}

🔍 **Health Status:** {result['status']['prediction']}
   Confidence: {result['status']['confidence']}

📋 **Recommendations:**
{chr(10).join(['• ' + r for r in result['recommendations']])}

🧪 **Suggested Fertilizers:**
{chr(10).join(['• ' + f for f in result['fertilizers']])}
            """
        
        return output_text
        
    except Exception as e:
        return f"❌ Error during prediction: {str(e)}"
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# Load model on startup
load_model()

# Create Gradio interface
demo = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil", label="Upload Coconut Tree Image"),
    outputs=gr.Textbox(label="Prediction Result", lines=10),
    title="🥥 Coconut Disease Predictor",
    description="Upload an image of a coconut tree to get health predictions, recommendations, and fertilizer suggestions.",
    examples=[],
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch()
