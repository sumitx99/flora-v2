"""
Interior Design Pipeline V4 — RealVisXL V5.0

Single clean pipeline file. No unnecessary abstractions.

Pipeline:
    Image → Depth Anything V2 → Canny Edges
         → RealVisXL V5.0 + Dual ControlNet XL
         → Edge-Aware Blending
         → Final Image

Supports: 12 styles, 10 room types, 15 color themes, 5 lighting moods
"""

import time
import torch
import numpy as np
import cv2
from PIL import Image, ImageFilter
from pathlib import Path
from dataclasses import dataclass, field

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.config import (
    MODELS, GENERATION, DEVICE,
    build_prompt, get_style_params,
    DESIGN_STYLES, ROOM_TYPES, COLOR_THEMES, LIGHTING_MOODS,
)


@dataclass
class GenerationResult:
    """All outputs from a generation."""
    final_image: Image.Image
    raw_generated: Image.Image
    depth_map: Image.Image
    canny_edges: Image.Image
    prompt_used: str
    negative_used: str
    params: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


class InteriorPipeline:
    """
    Complete interior design pipeline using RealVisXL V5.0.
    
    Usage:
        pipeline = InteriorPipeline()
        pipeline.load()
        result = pipeline.generate(image, style="industrial", room_type="living_room")
    """

    def __init__(self):
        self.pipe = None
        self.depth_processor = None
        self.depth_model = None
        self._loaded = False

    def load(self):
        """Load all models. Call once, reuse for multiple generations."""
        if self._loaded:
            return self

        print("🔄 Loading models...")

        # 1. Depth Anything V2
        print("  📐 Depth Anything V2...")
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.depth_processor = AutoImageProcessor.from_pretrained(
            MODELS["depth_anything"], use_fast=True
        )
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(
            MODELS["depth_anything"], torch_dtype=torch.float16
        ).to(DEVICE)
        self.depth_model.eval()

        # 2. ControlNet XL (Depth + Canny)
        print("  🎛️ ControlNet XL (Depth + Canny)...")
        from diffusers import ControlNetModel
        cn_depth = ControlNetModel.from_pretrained(
            MODELS["controlnet_depth"],
            torch_dtype=torch.float16, variant="fp16"
        )
        cn_canny = ControlNetModel.from_pretrained(
            MODELS["controlnet_canny"],
            torch_dtype=torch.float16, variant="fp16"
        )

        # 3. RealVisXL V5.0 + ControlNet
        print("  🎨 RealVisXL V5.0 (this may take a minute)...")
        from diffusers import (
            StableDiffusionXLControlNetImg2ImgPipeline,
            DPMSolverMultistepScheduler,
        )
        self.pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            MODELS["base"],
            controlnet=[cn_depth, cn_canny],
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )
        self.pipe.enable_model_cpu_offload()
        self.pipe.enable_vae_slicing()
        self.pipe.enable_vae_tiling()

        self._loaded = True
        print("✅ All models loaded! Ready to generate.")
        return self

    def unload(self):
        """Free GPU memory."""
        if self.depth_model:
            del self.depth_model
            self.depth_model = None
        if self.pipe:
            del self.pipe
            self.pipe = None
        self._loaded = False
        torch.cuda.empty_cache()

    # ==========================================
    # DEPTH ESTIMATION
    # ==========================================
    def _estimate_depth(self, image: Image.Image) -> Image.Image:
        """Generate depth map using Depth Anything V2."""
        inputs = self.depth_processor(images=image, return_tensors="pt").to(
            DEVICE, torch.float16
        )
        with torch.no_grad():
            outputs = self.depth_model(**inputs)
            depth = outputs.predicted_depth

        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1),
            size=image.size[::-1],
            mode="bicubic", align_corners=False,
        )[0, 0]

        depth_np = depth.cpu().numpy()
        depth_np = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)
        depth_np = (depth_np * 255).astype(np.uint8)

        depth_pil = Image.fromarray(depth_np).convert("RGB")
        return depth_pil

    # ==========================================
    # EDGE DETECTION
    # ==========================================
    def _detect_edges(self, image: Image.Image, low=50, high=150) -> Image.Image:
        """Canny + structural line detection for ControlNet."""
        img_np = np.array(image)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        # Bilateral filter to preserve edges while smoothing
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)

        # Canny edges
        edges = cv2.Canny(filtered, low, high)

        # Add structural lines (Hough)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50,
                                 minLineLength=30, maxLineGap=10)
        if lines is not None:
            line_img = np.zeros_like(edges)
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(line_img, (x1, y1), (x2, y2), 255, 2)
            edges = cv2.bitwise_or(edges, line_img)

        edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(edges_rgb)

    # ==========================================
    # BLENDING
    # ==========================================
    def _blend(
        self,
        original: Image.Image,
        generated: Image.Image,
        strength: float = 0.85,
        feather: int = 15,
        preserve_structure: float = 0.25,
    ) -> Image.Image:
        """Edge-aware blending with color matching."""
        if original.size != generated.size:
            generated = generated.resize(original.size, Image.LANCZOS)

        orig_np = np.array(original).astype(np.float32)
        gen_np = np.array(generated).astype(np.float32)

        # Color matching (transfer mean/std from original)
        for c in range(3):
            orig_mean, orig_std = orig_np[:,:,c].mean(), orig_np[:,:,c].std() + 1e-6
            gen_mean, gen_std = gen_np[:,:,c].mean(), gen_np[:,:,c].std() + 1e-6
            gen_np[:,:,c] = (gen_np[:,:,c] - gen_mean) * (orig_std / gen_std) * 0.4
            gen_np[:,:,c] += gen_mean * 0.4 + orig_mean * 0.6

        # Structure preservation (blend edges from original)
        if preserve_structure > 0:
            orig_gray = cv2.cvtColor(orig_np.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(orig_gray, 100, 200)
            edge_mask = cv2.GaussianBlur(edges.astype(np.float32), (15, 15), 0)
            edge_mask = edge_mask / (edge_mask.max() + 1e-6)
            for c in range(3):
                gen_np[:,:,c] = gen_np[:,:,c] * (1 - edge_mask * preserve_structure) + \
                                orig_np[:,:,c] * edge_mask * preserve_structure

        # Final blend
        result = orig_np * (1 - strength) + gen_np * strength
        result = np.clip(result, 0, 255).astype(np.uint8)

        return Image.fromarray(result)

    # ==========================================
    # MAIN GENERATE
    # ==========================================
    def generate(
        self,
        image: Image.Image,
        style: str = "modern",
        room_type: str = "living_room",
        color_theme: str = "neutral",
        lighting: str = "natural",
        custom_prompt: str = "",
        custom_colors: str = "",
        # Overrides
        strength: float = None,
        cn_depth_scale: float = None,
        cn_canny_scale: float = None,
        steps: int = None,
        guidance: float = None,
        seed: int = 42,
        blend_strength: float = 0.85,
    ) -> GenerationResult:
        """
        Generate redesigned room.

        Args:
            image: Input room photo
            style: Design style key (from DESIGN_STYLES)
            room_type: Room type key (from ROOM_TYPES)
            color_theme: Color theme key (from COLOR_THEMES)
            lighting: Lighting mood key (from LIGHTING_MOODS)
            custom_prompt: Additional user instructions
            custom_colors: Custom color description (when color_theme="custom")
            strength: Override generation strength
            seed: Random seed for reproducibility
        """
        if not self._loaded:
            self.load()

        timings = {}
        total_start = time.time()

        # Get style-specific params
        style_params = get_style_params(style)
        _strength = strength if strength is not None else style_params["strength"]
        _cn_depth = cn_depth_scale if cn_depth_scale is not None else style_params["cn_depth"]
        _cn_canny = cn_canny_scale if cn_canny_scale is not None else style_params["cn_canny"]
        _steps = steps or style_params["steps"]
        _guidance = guidance or style_params["guidance"]

        # Build prompt
        positive, negative = build_prompt(
            style=style, room_type=room_type,
            color_theme=color_theme, lighting=lighting,
            custom_prompt=custom_prompt, custom_colors=custom_colors,
        )

        print(f"\n{'='*50}")
        print(f"🏠 Generating: {DESIGN_STYLES[style]['label']} {ROOM_TYPES[room_type]['label']}")
        print(f"   Colors: {COLOR_THEMES[color_theme]['label']} | Light: {LIGHTING_MOODS[lighting]['label']}")
        print(f"   Strength: {_strength} | Steps: {_steps} | Seed: {seed}")
        print(f"{'='*50}")

        # Step 1: Depth
        t = time.time()
        depth_map = self._estimate_depth(image)
        timings["depth"] = time.time() - t
        print(f"  📐 Depth: {timings['depth']:.1f}s")

        # Step 2: Edges
        t = time.time()
        canny_edges = self._detect_edges(image)
        timings["edges"] = time.time() - t
        print(f"  🔲 Edges: {timings['edges']:.2f}s")

        # Step 3: Resize for SDXL 1024x1024
        img_1024 = image.resize((1024, 1024), Image.LANCZOS)
        depth_1024 = depth_map.resize((1024, 1024), Image.LANCZOS)
        canny_1024 = canny_edges.resize((1024, 1024), Image.LANCZOS)

        # Step 4: Generate
        t = time.time()
        generator = torch.Generator(device="cpu").manual_seed(seed)

        result_img = self.pipe(
            prompt=positive,
            negative_prompt=negative,
            image=img_1024,
            control_image=[depth_1024, canny_1024],
            num_inference_steps=_steps,
            guidance_scale=_guidance,
            strength=_strength,
            controlnet_conditioning_scale=[_cn_depth, _cn_canny],
            generator=generator,
        ).images[0]

        timings["generation"] = time.time() - t
        print(f"  🎨 Generation: {timings['generation']:.1f}s")

        # Step 5: Blend
        t = time.time()
        result_full = result_img.resize(image.size, Image.LANCZOS)
        final = self._blend(
            original=image, generated=result_full,
            strength=blend_strength,
        )
        timings["blending"] = time.time() - t

        timings["total"] = time.time() - total_start
        print(f"  ✅ Total: {timings['total']:.1f}s")

        return GenerationResult(
            final_image=final,
            raw_generated=result_img,
            depth_map=depth_map,
            canny_edges=canny_edges,
            prompt_used=positive,
            negative_used=negative,
            params={
                "style": style, "room_type": room_type,
                "color_theme": color_theme, "lighting": lighting,
                "strength": _strength, "cn_depth": _cn_depth,
                "cn_canny": _cn_canny, "steps": _steps,
                "guidance": _guidance, "seed": seed,
            },
            timings=timings,
        )

    def generate_variations(
        self,
        image: Image.Image,
        num_variations: int = 3,
        seed_start: int = 42,
        **kwargs,
    ) -> list[GenerationResult]:
        """Generate multiple variations with different seeds."""
        results = []
        for i in range(num_variations):
            seed = seed_start + i * 1111
            result = self.generate(image=image, seed=seed, **kwargs)
            results.append(result)
            print(f"  ✅ Variation {i+1}/{num_variations}")
        return results
