"""
Quick Test — Run in Colab

Copy-paste each cell into Colab and run.
"""

# ============================================
# CELL 1: Setup
# ============================================
"""
# Clone repo and install
!git clone https://github.com/sumitx99/flora.git
%cd flora

!pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu121
!pip install -q diffusers transformers accelerate safetensors huggingface-hub Pillow numpy opencv-python peft

# Download test image
!mkdir -p assets
!wget -q -O assets/test_room.jpg "https://images.unsplash.com/photo-1586023492125-27b2c045efd7?w=800"
"""

# ============================================
# CELL 2: Load Pipeline (one time)
# ============================================
"""
%cd /content/flora
import sys
sys.path.insert(0, '/content/flora')

from pipeline import InteriorPipeline
from PIL import Image
from IPython.display import display

# Load (takes ~2 min first time)
pipeline = InteriorPipeline()
pipeline.load()

image = Image.open("assets/test_room.jpg").convert("RGB")
print(f"Test image: {image.size}")
display(image)
"""

# ============================================
# CELL 3: Test All Styles
# ============================================
"""
from configs.config import DESIGN_STYLES

styles_to_test = ["industrial", "japanese", "luxury", "bohemian", "scandinavian"]

for style in styles_to_test:
    result = pipeline.generate(
        image=image,
        style=style,
        room_type="living_room",
        color_theme="neutral",
        lighting="natural",
        seed=42,
    )
    print(f"\\n{'='*40}")
    print(f"{DESIGN_STYLES[style]['icon']} {DESIGN_STYLES[style]['label']}")
    print(f"{'='*40}")
    display(result.final_image)
    result.final_image.save(f"outputs/{style}_test.png")
"""

# ============================================
# CELL 4: Test Color Themes (same style, different colors)
# ============================================
"""
colors_to_test = ["ocean_blue", "earth_tones", "midnight", "blush_pink"]

for color in colors_to_test:
    from configs.config import COLOR_THEMES
    result = pipeline.generate(
        image=image,
        style="modern",
        room_type="living_room",
        color_theme=color,
        lighting="natural",
        seed=42,
    )
    print(f"\\n{COLOR_THEMES[color]['icon']} {COLOR_THEMES[color]['label']}")
    display(result.final_image)
"""

# ============================================
# CELL 5: Test Lighting Moods
# ============================================
"""
lightings = ["natural", "warm", "dramatic", "evening"]

for light in lightings:
    from configs.config import LIGHTING_MOODS
    result = pipeline.generate(
        image=image,
        style="luxury",
        room_type="living_room",
        color_theme="black_gold",
        lighting=light,
        seed=42,
    )
    print(f"\\n{LIGHTING_MOODS[light]['icon']} {LIGHTING_MOODS[light]['label']}")
    display(result.final_image)
"""

# ============================================
# CELL 6: Generate Variations
# ============================================
"""
results = pipeline.generate_variations(
    image=image,
    style="japanese",
    room_type="living_room",
    color_theme="sage",
    lighting="soft",
    num_variations=3,
    seed_start=42,
)

for i, r in enumerate(results):
    print(f"\\nVariation {i+1} (seed={r.params['seed']})")
    display(r.final_image)
"""

# ============================================
# CELL 7: Launch Streamlit (with ngrok)
# ============================================
"""
!pip install -q pyngrok

# Get ngrok auth token from https://dashboard.ngrok.com/get-started/your-authtoken
from pyngrok import ngrok
ngrok.set_auth_token("YOUR_NGROK_TOKEN_HERE")

# Start Streamlit in background
import subprocess
proc = subprocess.Popen([
    "streamlit", "run", "app.py",
    "--server.port", "8501",
    "--server.headless", "true",
])

# Create public URL
public_url = ngrok.connect(8501)
print(f"\\n🌐 App is live at: {public_url}")
print("Share this URL with anyone!")
"""
