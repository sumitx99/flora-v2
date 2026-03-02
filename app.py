"""
AI Interior Design App — V4 (Apple Home AI Level)

Features:
    🎨 12 Design Styles with visual gallery
    🏠 10 Room Types
    🎨 15 Color Themes with preview
    💡 5 Lighting Moods
    🔧 Advanced controls (strength, steps, seed)
    📊 Before/After comparison
    🔄 Multiple variations
    📥 Download results
"""

import streamlit as st
import torch
from PIL import Image
from pathlib import Path
import time
import sys

sys.path.insert(0, str(Path(__file__).parent))
from configs.config import (
    DESIGN_STYLES, ROOM_TYPES, COLOR_THEMES, LIGHTING_MOODS,
    get_style_params,
)
from pipeline import InteriorPipeline

# ============================================
# PAGE CONFIG
# ============================================
st.set_page_config(
    page_title="AI Interior Designer",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================
# CSS
# ============================================
st.markdown("""
<style>
    .stApp { max-width: 1400px; margin: 0 auto; }
    .style-card {
        border: 2px solid #333; border-radius: 12px; padding: 12px;
        text-align: center; cursor: pointer; transition: all 0.3s;
        background: #1a1a1a;
    }
    .style-card:hover { border-color: #4CAF50; transform: translateY(-2px); }
    .style-card.selected { border-color: #4CAF50; background: #1a3a1a; }
    .color-dot {
        width: 24px; height: 24px; border-radius: 50%;
        display: inline-block; margin: 2px; border: 2px solid #555;
    }
    .section-header {
        font-size: 1.3em; font-weight: 600; margin: 20px 0 10px 0;
        border-bottom: 2px solid #333; padding-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# SESSION STATE
# ============================================
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "results" not in st.session_state:
    st.session_state.results = []
if "original_image" not in st.session_state:
    st.session_state.original_image = None

# ============================================
# HEADER
# ============================================
st.title("🏠 AI Interior Designer")
st.caption("Transform any room with AI — 12 styles, 15 color themes, 5 lighting moods")

# ============================================
# SIDEBAR — All Controls
# ============================================
with st.sidebar:
    st.header("⚙️ Design Controls")

    # --- Image Upload ---
    st.markdown("### 📷 Room Photo")
    uploaded = st.file_uploader(
        "Upload a room photo",
        type=["jpg", "jpeg", "png", "webp"],
        help="Best results with well-lit, clear photos"
    )

    if uploaded:
        st.session_state.original_image = Image.open(uploaded).convert("RGB")
        st.image(st.session_state.original_image, caption="Your Room", use_container_width=True)

    st.divider()

    # --- Design Style ---
    st.markdown("### 🎨 Design Style")
    style_options = {k: f"{v['icon']} {v['label']}" for k, v in DESIGN_STYLES.items()}
    selected_style = st.selectbox(
        "Choose style",
        options=list(style_options.keys()),
        format_func=lambda x: style_options[x],
        help=DESIGN_STYLES.get("modern", {}).get("description", ""),
    )
    # Show description
    st.caption(DESIGN_STYLES[selected_style]["description"])

    st.divider()

    # --- Room Type ---
    st.markdown("### 🏠 Room Type")
    room_options = {k: f"{v['icon']} {v['label']}" for k, v in ROOM_TYPES.items()}
    selected_room = st.selectbox(
        "What type of room?",
        options=list(room_options.keys()),
        format_func=lambda x: room_options[x],
    )

    st.divider()

    # --- Color Theme ---
    st.markdown("### 🎨 Color Theme")
    color_options = {k: f"{v['icon']} {v['label']}" for k, v in COLOR_THEMES.items()}
    selected_color = st.selectbox(
        "Color palette",
        options=list(color_options.keys()),
        format_func=lambda x: color_options[x],
    )
    if selected_color != "custom":
        st.caption(f"Colors: {COLOR_THEMES[selected_color]['colors']}")
    else:
        custom_colors = st.text_input(
            "Describe your colors",
            placeholder="e.g., teal, gold, and cream"
        )

    st.divider()

    # --- Lighting ---
    st.markdown("### 💡 Lighting Mood")
    light_options = {k: f"{v['icon']} {v['label']}" for k, v in LIGHTING_MOODS.items()}
    selected_lighting = st.selectbox(
        "Lighting mood",
        options=list(light_options.keys()),
        format_func=lambda x: light_options[x],
    )

    st.divider()

    # --- Custom Instructions ---
    st.markdown("### ✍️ Custom Instructions")
    custom_prompt = st.text_area(
        "Additional details (optional)",
        placeholder="e.g., add a large bookshelf, use marble countertops, keep the plants",
        height=80,
    )

    st.divider()

    # --- Advanced Settings ---
    with st.expander("🔧 Advanced Settings"):
        strength = st.slider(
            "Transformation Strength",
            min_value=0.40, max_value=0.90, value=None,
            step=0.05,
            help="Higher = more change. Lower = closer to original."
        )
        steps = st.slider(
            "Quality Steps",
            min_value=15, max_value=50, value=30,
            help="More steps = better quality but slower"
        )
        guidance = st.slider(
            "Style Adherence",
            min_value=5.0, max_value=15.0, value=9.0, step=0.5,
            help="Higher = follows style more strictly"
        )
        seed = st.number_input("Seed", value=42, min_value=0, max_value=999999)
        blend_strength = st.slider(
            "Blend Strength",
            min_value=0.50, max_value=1.0, value=0.85, step=0.05,
            help="How much of generated image to use"
        )
        num_variations = st.selectbox(
            "Variations", options=[1, 2, 3], index=0,
            help="Generate multiple options"
        )

# ============================================
# MAIN AREA
# ============================================

# --- Style Gallery (Visual) ---
st.markdown('<div class="section-header">🎨 Style Preview</div>', unsafe_allow_html=True)
cols = st.columns(6)
for i, (key, style) in enumerate(DESIGN_STYLES.items()):
    with cols[i % 6]:
        is_selected = key == selected_style
        border = "#4CAF50" if is_selected else "#333"
        bg = "#1a3a1a" if is_selected else "#1a1a1a"
        st.markdown(f"""
        <div style="border: 2px solid {border}; border-radius: 10px;
             padding: 8px; text-align: center; background: {bg};
             margin-bottom: 8px;">
            <div style="font-size: 24px;">{style['icon']}</div>
            <div style="font-size: 12px; font-weight: 600;">{style['label']}</div>
        </div>
        """, unsafe_allow_html=True)

st.divider()

# --- Generate Button ---
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    generate_btn = st.button(
        "🎨 Generate Design",
        use_container_width=True,
        type="primary",
        disabled=st.session_state.original_image is None,
    )

if st.session_state.original_image is None:
    st.info("👆 Upload a room photo in the sidebar to get started!")

# ============================================
# GENERATION
# ============================================
if generate_btn and st.session_state.original_image is not None:
    # Load pipeline (cached)
    if st.session_state.pipeline is None:
        with st.spinner("🔄 Loading AI models (first time only, ~2 min)..."):
            st.session_state.pipeline = InteriorPipeline()
            st.session_state.pipeline.load()

    pipeline = st.session_state.pipeline

    # Generate
    with st.spinner(f"🎨 Generating {DESIGN_STYLES[selected_style]['label']} design..."):
        kwargs = dict(
            image=st.session_state.original_image,
            style=selected_style,
            room_type=selected_room,
            color_theme=selected_color,
            lighting=selected_lighting,
            custom_prompt=custom_prompt,
            custom_colors=custom_colors if selected_color == "custom" else "",
            steps=steps,
            guidance=guidance,
            seed=seed,
            blend_strength=blend_strength,
        )
        if strength is not None:
            kwargs["strength"] = strength

        if num_variations > 1:
            results = pipeline.generate_variations(
                num_variations=num_variations,
                seed_start=seed,
                **kwargs,
            )
        else:
            results = [pipeline.generate(**kwargs)]

        st.session_state.results = results

# ============================================
# RESULTS DISPLAY
# ============================================
if st.session_state.results:
    results = st.session_state.results

    st.markdown('<div class="section-header">✨ Results</div>', unsafe_allow_html=True)

    # Before / After comparison
    if len(results) == 1:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**📷 Original**")
            st.image(st.session_state.original_image, use_container_width=True)
        with col2:
            st.markdown(f"**🎨 {DESIGN_STYLES[results[0].params['style']]['label']}**")
            st.image(results[0].final_image, use_container_width=True)
    else:
        # Multiple variations
        st.markdown("**📷 Original**")
        st.image(st.session_state.original_image, width=400)

        st.markdown("**🎨 Variations**")
        cols = st.columns(len(results))
        for i, result in enumerate(results):
            with cols[i]:
                st.image(result.final_image, caption=f"Seed: {result.params['seed']}", use_container_width=True)

    # Details
    with st.expander("📊 Generation Details"):
        r = results[0]
        st.json({
            "Style": DESIGN_STYLES[r.params["style"]]["label"],
            "Room": ROOM_TYPES[r.params["room_type"]]["label"],
            "Color": COLOR_THEMES[r.params["color_theme"]]["label"],
            "Lighting": LIGHTING_MOODS[r.params["lighting"]]["label"],
            "Strength": r.params["strength"],
            "Steps": r.params["steps"],
            "Seed": r.params["seed"],
            "Time": f"{r.timings.get('total', 0):.1f}s",
            "Prompt": r.prompt_used,
        })

    # Intermediate images
    with st.expander("🔍 Pipeline Intermediates"):
        cols = st.columns(3)
        with cols[0]:
            st.image(results[0].depth_map, caption="Depth Map")
        with cols[1]:
            st.image(results[0].canny_edges, caption="Edge Detection")
        with cols[2]:
            st.image(results[0].raw_generated, caption="Raw (before blending)")

    # Download
    import io
    for i, result in enumerate(results):
        buf = io.BytesIO()
        result.final_image.save(buf, format="PNG")
        st.download_button(
            f"📥 Download {'Variation ' + str(i+1) if len(results) > 1 else 'Result'}",
            data=buf.getvalue(),
            file_name=f"interior_{result.params['style']}_{result.params['seed']}.png",
            mime="image/png",
        )

# ============================================
# FOOTER
# ============================================
st.divider()
st.caption("🏠 AI Interior Designer v4 | Powered by RealVisXL V5.0 + ControlNet XL | Built with ❤️")
