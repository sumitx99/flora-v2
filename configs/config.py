"""
V4 Configuration — Apple Home AI Level Customization

FEATURES:
    - 12 Design Styles (with sub-styles)
    - 10 Room Types
    - 15 Color Themes
    - Material Preferences
    - Lighting Mood
    - Budget Level (affects furniture quality in prompt)
    - Multiple Variations per generation
"""

import os
import torch
from pathlib import Path

# ============================================
# PATHS
# ============================================
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models_cache"
OUTPUTS_DIR = BASE_DIR / "outputs"

for d in [MODELS_DIR, OUTPUTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================
# DEVICE
# ============================================
def get_available_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1024**3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================
# MODEL — RealVisXL V5.0 (Photorealistic SDXL)
# ============================================
MODELS = {
    "base": "SG161222/RealVisXL_V5.0",
    "controlnet_depth": "diffusers/controlnet-depth-sdxl-1.0-small",
    "controlnet_canny": "diffusers/controlnet-canny-sdxl-1.0",
    "depth_anything": "depth-anything/Depth-Anything-V2-Small-hf",
}

# ============================================
# GENERATION DEFAULTS
# ============================================
GENERATION = {
    "num_inference_steps": 30,
    "guidance_scale": 9.0,
    "strength": 0.75,
    "width": 1024,
    "height": 1024,
    "controlnet_depth_scale": 0.50,
    "controlnet_canny_scale": 0.40,
}

# ============================================
# 12 DESIGN STYLES
# ============================================
DESIGN_STYLES = {
    "modern": {
        "label": "Modern",
        "icon": "🏢",
        "description": "Clean lines, neutral palette, minimalist furniture",
        "prompt_keywords": "modern minimalist interior, clean geometric lines, neutral color palette, natural light, sleek low-profile furniture, open layout, recessed lighting",
        "negative_extra": "cluttered, ornate, vintage, rustic",
        "strength": 0.73,
        "cn_depth": 0.50,
        "cn_canny": 0.40,
    },
    "industrial": {
        "label": "Industrial",
        "icon": "🏭",
        "description": "Exposed brick, metal pipes, raw textures",
        "prompt_keywords": "industrial loft interior, exposed brick walls, metal pipes and beams, concrete floors, edison bulb lights, reclaimed wood, leather and metal furniture, raw urban textures",
        "negative_extra": "delicate, pastel, floral, suburban",
        "strength": 0.77,
        "cn_depth": 0.48,
        "cn_canny": 0.38,
    },
    "scandinavian": {
        "label": "Scandinavian",
        "icon": "🇸🇪",
        "description": "Light wood, white tones, cozy textiles",
        "prompt_keywords": "scandinavian interior, light oak wood furniture, white and warm gray palette, cozy wool textiles, hygge atmosphere, natural materials, pale birch flooring, soft ambient lighting",
        "negative_extra": "dark, heavy, ornate, bold colors",
        "strength": 0.72,
        "cn_depth": 0.52,
        "cn_canny": 0.42,
    },
    "japanese": {
        "label": "Japanese Zen",
        "icon": "🏯",
        "description": "Tatami, shoji screens, natural wood, minimalist",
        "prompt_keywords": "japanese zen interior, tatami mat flooring, shoji paper screens, natural wood bamboo, wabi-sabi aesthetic, low platform furniture, paper lantern lighting, earth tones, serene minimalist",
        "negative_extra": "western, heavy furniture, bright neon, plastic",
        "strength": 0.75,
        "cn_depth": 0.50,
        "cn_canny": 0.40,
    },
    "bohemian": {
        "label": "Bohemian",
        "icon": "🌺",
        "description": "Rich colors, layered textiles, eclectic mix",
        "prompt_keywords": "bohemian eclectic interior, rich jewel tone colors, layered patterned textiles, moroccan rugs, macrame wall hangings, indoor tropical plants, rattan furniture, brass lanterns, warm amber lighting",
        "negative_extra": "sterile, corporate, plain, uniform",
        "strength": 0.78,
        "cn_depth": 0.45,
        "cn_canny": 0.35,
    },
    "mid_century": {
        "label": "Mid-Century Modern",
        "icon": "🪑",
        "description": "1960s furniture, organic curves, warm wood",
        "prompt_keywords": "mid century modern interior, iconic 1960s furniture, organic curved shapes, warm teak walnut wood, bold mustard teal accents, tapered wooden legs, starburst clock, large windows",
        "negative_extra": "ultra modern, rustic farmhouse",
        "strength": 0.74,
        "cn_depth": 0.50,
        "cn_canny": 0.40,
    },
    "luxury": {
        "label": "Luxury",
        "icon": "👑",
        "description": "Marble, gold accents, crystal, designer furniture",
        "prompt_keywords": "luxury high-end interior, italian marble surfaces, brushed gold hardware, crystal chandelier, velvet upholstery, designer furniture, dramatic statement lighting, five star hotel quality",
        "negative_extra": "cheap, plastic, basic, budget",
        "strength": 0.76,
        "cn_depth": 0.48,
        "cn_canny": 0.38,
    },
    "coastal": {
        "label": "Coastal",
        "icon": "🏖️",
        "description": "Beach vibes, white and blue, natural light",
        "prompt_keywords": "coastal beach house interior, white and ocean blue palette, natural light, whitewashed wood, wicker rattan accents, linen slipcovers, coral driftwood decorations, nautical details",
        "negative_extra": "dark, heavy, urban, industrial",
        "strength": 0.73,
        "cn_depth": 0.50,
        "cn_canny": 0.40,
    },
    "farmhouse": {
        "label": "Farmhouse",
        "icon": "🏡",
        "description": "Shiplap walls, barn wood, rustic charm",
        "prompt_keywords": "modern farmhouse interior, white shiplap walls, reclaimed barn wood beams, cream palette, vintage enamelware, farmhouse sink, linen slipcovered sofas, wrought iron fixtures, wide plank floors",
        "negative_extra": "ultra modern, sleek, metallic, cold",
        "strength": 0.74,
        "cn_depth": 0.50,
        "cn_canny": 0.40,
    },
    "art_deco": {
        "label": "Art Deco",
        "icon": "🎭",
        "description": "Geometric patterns, bold colors, glamour",
        "prompt_keywords": "art deco interior, geometric patterns, bold rich colors, gold and black accents, mirrored surfaces, velvet furniture, sunburst motifs, marble floors, glamorous 1920s aesthetic",
        "negative_extra": "rustic, minimalist, plain, casual",
        "strength": 0.76,
        "cn_depth": 0.48,
        "cn_canny": 0.38,
    },
    "tropical": {
        "label": "Tropical",
        "icon": "🌴",
        "description": "Lush plants, natural materials, vibrant colors",
        "prompt_keywords": "tropical interior, lush indoor plants, palm leaf patterns, rattan bamboo furniture, natural fiber rugs, bright green accents, large windows, airy open space, resort style living",
        "negative_extra": "cold, industrial, dark, minimal",
        "strength": 0.75,
        "cn_depth": 0.48,
        "cn_canny": 0.38,
    },
    "rustic": {
        "label": "Rustic",
        "icon": "🪵",
        "description": "Natural stone, heavy wood, cabin warmth",
        "prompt_keywords": "rustic cabin interior, natural stone fireplace, heavy timber beams, rough hewn wood furniture, wool plaid textiles, antler chandelier, warm earth tones, cozy cabin atmosphere",
        "negative_extra": "modern, sleek, minimalist, urban",
        "strength": 0.76,
        "cn_depth": 0.48,
        "cn_canny": 0.38,
    },
}

# ============================================
# 10 ROOM TYPES
# ============================================
ROOM_TYPES = {
    "living_room": {
        "label": "Living Room",
        "icon": "🛋️",
        "prompt_keywords": "spacious living room, sofa, coffee table, entertainment area",
    },
    "bedroom": {
        "label": "Bedroom",
        "icon": "🛏️",
        "prompt_keywords": "cozy bedroom, comfortable bed, nightstands, soft lighting, wardrobe",
    },
    "kitchen": {
        "label": "Kitchen",
        "icon": "🍳",
        "prompt_keywords": "modern kitchen, countertops, cabinets, appliances, kitchen island",
    },
    "bathroom": {
        "label": "Bathroom",
        "icon": "🚿",
        "prompt_keywords": "elegant bathroom, vanity, mirror, shower, beautiful tiles",
    },
    "dining_room": {
        "label": "Dining Room",
        "icon": "🍽️",
        "prompt_keywords": "dining room, dining table, chairs, centerpiece, pendant light",
    },
    "home_office": {
        "label": "Home Office",
        "icon": "💻",
        "prompt_keywords": "home office, desk, ergonomic chair, bookshelves, task lighting",
    },
    "kids_room": {
        "label": "Kids Room",
        "icon": "🧸",
        "prompt_keywords": "children's room, playful colors, toy storage, child-size furniture, fun decor",
    },
    "hallway": {
        "label": "Hallway",
        "icon": "🚪",
        "prompt_keywords": "hallway, console table, wall art, runner rug, welcoming entrance",
    },
    "balcony": {
        "label": "Balcony / Patio",
        "icon": "🌿",
        "prompt_keywords": "outdoor balcony patio, outdoor furniture, plants, string lights",
    },
    "studio": {
        "label": "Studio Apartment",
        "icon": "🏠",
        "prompt_keywords": "studio apartment, multifunctional space, room dividers, compact furniture, efficient layout",
    },
}

# ============================================
# 15 COLOR THEMES
# ============================================
COLOR_THEMES = {
    "neutral": {
        "label": "Neutral & Warm",
        "icon": "⬜",
        "colors": "white, beige, cream, warm gray, soft taupe",
        "prompt_keywords": "neutral warm color palette, white beige cream tones",
    },
    "monochrome": {
        "label": "Monochrome",
        "icon": "⬛",
        "colors": "black, white, gray tones",
        "prompt_keywords": "monochrome black white gray color scheme, high contrast",
    },
    "earth_tones": {
        "label": "Earth Tones",
        "icon": "🟤",
        "colors": "terracotta, olive, sand, brown, burnt sienna",
        "prompt_keywords": "earth tone palette, terracotta olive sand brown warm natural colors",
    },
    "ocean_blue": {
        "label": "Ocean Blue",
        "icon": "🔵",
        "colors": "navy, sky blue, teal, white, sandy beige",
        "prompt_keywords": "ocean blue color palette, navy teal sky blue with white accents",
    },
    "forest_green": {
        "label": "Forest Green",
        "icon": "🟢",
        "colors": "emerald, sage, olive, dark green, cream",
        "prompt_keywords": "forest green color palette, emerald sage olive deep green tones with cream",
    },
    "blush_pink": {
        "label": "Blush Pink",
        "icon": "🩷",
        "colors": "dusty rose, blush, mauve, gold, cream",
        "prompt_keywords": "blush pink color palette, dusty rose mauve soft pink with gold accents",
    },
    "midnight": {
        "label": "Midnight Dark",
        "icon": "🌙",
        "colors": "navy, charcoal, deep purple, gold accents",
        "prompt_keywords": "dark moody color palette, navy charcoal deep purple with gold accents, dramatic dark interior",
    },
    "sunset": {
        "label": "Sunset Warm",
        "icon": "🌅",
        "colors": "coral, peach, amber, gold, warm white",
        "prompt_keywords": "warm sunset color palette, coral peach amber golden warm tones",
    },
    "lavender": {
        "label": "Lavender & Lilac",
        "icon": "💜",
        "colors": "lavender, lilac, soft purple, silver, white",
        "prompt_keywords": "lavender lilac color palette, soft purple tones with silver white accents",
    },
    "jewel_tones": {
        "label": "Jewel Tones",
        "icon": "💎",
        "colors": "emerald, sapphire, ruby, amethyst, gold",
        "prompt_keywords": "rich jewel tone color palette, emerald sapphire ruby amethyst with gold accents",
    },
    "terracotta": {
        "label": "Terracotta & Clay",
        "icon": "🧱",
        "colors": "terracotta, burnt orange, clay, rust, cream",
        "prompt_keywords": "terracotta clay color palette, burnt orange rust warm earthy tones",
    },
    "sage": {
        "label": "Sage & Natural",
        "icon": "🌿",
        "colors": "sage green, linen, natural wood, oatmeal",
        "prompt_keywords": "sage green natural color palette, soft green linen oatmeal organic tones",
    },
    "black_gold": {
        "label": "Black & Gold",
        "icon": "✨",
        "colors": "black, gold, brass, cream accents",
        "prompt_keywords": "black and gold color scheme, luxurious black with gold brass accents",
    },
    "pastel": {
        "label": "Soft Pastels",
        "icon": "🌸",
        "colors": "pastel pink, baby blue, mint, soft yellow, lavender",
        "prompt_keywords": "soft pastel color palette, gentle pink blue mint yellow lavender tones",
    },
    "custom": {
        "label": "Custom Colors",
        "icon": "🎨",
        "colors": "",
        "prompt_keywords": "",  # User provides custom colors
    },
}

# ============================================
# LIGHTING MOODS
# ============================================
LIGHTING_MOODS = {
    "natural": {
        "label": "Natural Daylight",
        "icon": "☀️",
        "prompt_keywords": "bright natural daylight, large windows, sun rays, airy atmosphere",
    },
    "warm": {
        "label": "Warm & Cozy",
        "icon": "🕯️",
        "prompt_keywords": "warm cozy lighting, golden hour light, soft warm ambient glow, table lamps",
    },
    "dramatic": {
        "label": "Dramatic",
        "icon": "🌗",
        "prompt_keywords": "dramatic directional lighting, strong shadows, moody atmosphere, accent lights",
    },
    "soft": {
        "label": "Soft & Diffused",
        "icon": "💡",
        "prompt_keywords": "soft diffused lighting, even illumination, no harsh shadows, gentle ambience",
    },
    "evening": {
        "label": "Evening / Night",
        "icon": "🌃",
        "prompt_keywords": "evening interior lighting, warm lamp light, cozy night atmosphere, city view through windows",
    },
}

# ============================================
# PROMPT BUILDER
# ============================================
def build_prompt(
    style: str,
    room_type: str,
    color_theme: str = "neutral",
    lighting: str = "natural",
    custom_prompt: str = "",
    custom_colors: str = "",
) -> tuple[str, str]:
    """
    Build optimized prompt from all user selections.
    Keeps under 77 tokens by prioritizing most important keywords.
    """
    style_cfg = DESIGN_STYLES.get(style, DESIGN_STYLES["modern"])
    room_cfg = ROOM_TYPES.get(room_type, ROOM_TYPES["living_room"])
    color_cfg = COLOR_THEMES.get(color_theme, COLOR_THEMES["neutral"])
    light_cfg = LIGHTING_MOODS.get(lighting, LIGHTING_MOODS["natural"])

    # Build positive prompt (order matters — most important first)
    parts = []

    # 1. Room type (most important)
    parts.append(room_cfg["prompt_keywords"])

    # 2. Style (second most important)
    # Take first 5 keywords from style to stay under token limit
    style_words = style_cfg["prompt_keywords"].split(", ")[:5]
    parts.append(", ".join(style_words))

    # 3. Color theme
    if color_theme == "custom" and custom_colors:
        parts.append(f"{custom_colors} color scheme")
    elif color_cfg["prompt_keywords"]:
        # Take first part of color prompt
        color_short = ", ".join(color_cfg["prompt_keywords"].split(", ")[:2])
        parts.append(color_short)

    # 4. Lighting
    light_short = ", ".join(light_cfg["prompt_keywords"].split(", ")[:2])
    parts.append(light_short)

    # 5. Custom user prompt
    if custom_prompt:
        parts.append(custom_prompt)

    # 6. Quality keywords
    parts.append("photorealistic interior photography, 8k uhd")

    positive = ", ".join(parts)

    # Negative prompt
    neg_parts = [
        "(worst quality, low quality, illustration, 3d, 2d, painting, cartoons, sketch)",
        "blurry, distorted walls, wrong perspective, floating objects, bad proportions",
    ]
    if style_cfg.get("negative_extra"):
        neg_parts.append(style_cfg["negative_extra"])

    negative = ", ".join(neg_parts)

    return positive, negative


def get_style_params(style: str) -> dict:
    """Get recommended generation params for a style."""
    cfg = DESIGN_STYLES.get(style, DESIGN_STYLES["modern"])
    return {
        "strength": cfg.get("strength", GENERATION["strength"]),
        "cn_depth": cfg.get("cn_depth", GENERATION["controlnet_depth_scale"]),
        "cn_canny": cfg.get("cn_canny", GENERATION["controlnet_canny_scale"]),
        "steps": GENERATION["num_inference_steps"],
        "guidance": GENERATION["guidance_scale"],
    }


# ============================================
# PRINT ON IMPORT
# ============================================
print(f"🏠 Interior Design V4 | Model: RealVisXL V5.0 | "
      f"Styles: {len(DESIGN_STYLES)} | Rooms: {len(ROOM_TYPES)} | "
      f"Colors: {len(COLOR_THEMES)} | VRAM: {get_available_vram_gb():.1f}GB")
