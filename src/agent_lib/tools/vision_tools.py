"""
Vision & Viewport Inspection Tools for AI Agent

Provides visual inspection tools allowing the agent to visually see and analyze
rendered images and multi-angle scene snapshots via multimodal vision.

Usage:
    from agent_lib.tools.vision_tools import vision_tools
    agent.tools.include(vision_tools)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from agent_lib import ToolCollection, ToolResponse


vision_tools = ToolCollection()


@vision_tools
def view_image(path: str) -> ToolResponse:
    """
    Load an image file and visually inspect it with your multimodal vision.
    
    Use this to visually examine rendered snapshots, texture previews, or scene renders
    to check for floating objects, alignment, lighting, and material quality.
    
    Args:
        path: Path to the image file (e.g. 'preview_perspective.png', 'preview_topdown.png', 'preview_ground.png').
    """
    file_path = Path(path).resolve()
    
    if not file_path.exists():
        # Also check relative to current working directory
        cwd_path = (Path.cwd() / path).resolve()
        if cwd_path.exists():
            file_path = cwd_path
        else:
            return ToolResponse(
                output=f"Error: Image file not found at '{path}'. Make sure your script rendered the snapshot image first.",
                files=[]
            )
            
    suffix = file_path.suffix.lower()
    if suffix not in ('.png', '.jpg', '.jpeg', '.webp', '.bmp'):
        return ToolResponse(
            output=f"Error: '{path}' is not a supported image file format ({suffix}).",
            files=[]
        )
        
    return ToolResponse(
        output=f"Successfully loaded '{file_path.name}' ({file_path.stat().st_size} bytes). Visually inspect this image in your context.",
        files=[str(file_path)]
    )
