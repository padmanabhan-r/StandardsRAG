"""
Opik configuration and tracer initialization.
Following FretCoach patterns with graceful degradation.
"""

import os
from typing import Optional, Dict, Any, List
from loguru import logger

# Try importing Opik - graceful degradation if not available
try:
    from opik import configure, track, opik_context, Opik

    OPIK_AVAILABLE = True
    logger.info("Opik integration enabled")
except ImportError:
    OPIK_AVAILABLE = False
    logger.warning("Opik not installed - tracing disabled. Install with: pip install opik")

    # No-op decorator fallback
    def track(*args, **kwargs):
        def decorator(func):
            return func
        return decorator if not args else decorator(args[0])

    Opik = None
    opik_context = None


def configure_opik() -> bool:
    """
    Configure Opik with environment variables.

    Environment variables:
        OPIK_API_KEY: Opik API key
        OPIK_WORKSPACE: Workspace name
        OPIK_PROJECT_NAME: Project name (default: StandardsRAG)
        OPIK_URL_OVERRIDE: Custom Opik URL

    Returns:
        True if configured successfully, False otherwise
    """
    if not OPIK_AVAILABLE:
        logger.warning("Opik not available - skipping configuration")
        return False

    try:
        # Check for API key
        api_key = os.getenv("OPIK_API_KEY")
        if not api_key:
            logger.warning("OPIK_API_KEY not set - tracing will be disabled")
            return False

        # Configure Opik
        configure()

        project_name = os.getenv("OPIK_PROJECT_NAME", "StandardsRAG")
        workspace = os.getenv("OPIK_WORKSPACE", "default")

        logger.info(f"Opik configured successfully (project: {project_name}, workspace: {workspace})")
        return True

    except Exception as e:
        logger.error(f"Failed to configure Opik: {e}")
        return False


def get_opik_client() -> Optional[Opik]:
    """
    Get Opik client instance for manual tracing.

    Returns:
        Opik client or None if unavailable
    """
    if not OPIK_AVAILABLE or Opik is None:
        return None

    try:
        client = Opik()
        logger.debug("Created Opik client")
        return client
    except Exception as e:
        logger.warning(f"Failed to create Opik client: {e}")
        return None


def update_current_trace(
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Update the current trace with additional context.

    Args:
        tags: Tags to add
        metadata: Metadata to add

    Returns:
        True if updated successfully, False otherwise
    """
    if not OPIK_AVAILABLE or opik_context is None:
        return False

    try:
        update_kwargs = {}

        if tags:
            update_kwargs["tags"] = tags
        if metadata:
            update_kwargs["metadata"] = metadata

        opik_context.update_current_trace(**update_kwargs)
        logger.debug(f"Updated current trace: {update_kwargs}")
        return True

    except Exception as e:
        logger.warning(f"Failed to update current trace: {e}")
        return False


def track_anthropic_call():
    """
    Wrapper for Anthropic SDK integration with Opik.

    Usage (Phase 5):
        from anthropic import Anthropic

        client = track_anthropic_call()(Anthropic(api_key=...))
        response = client.messages.create(...)

    Returns:
        Decorator function or no-op if Opik unavailable
    """
    if not OPIK_AVAILABLE:
        # Return identity function if Opik not available
        return lambda x: x

    try:
        from opik.integrations.anthropic import track_anthropic
        return track_anthropic
    except ImportError:
        logger.warning("Opik Anthropic integration not available")
        return lambda x: x
