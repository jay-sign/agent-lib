"""
Memory System for AI Agent

Provides persistent memory across sessions with:
- Key-value storage
- Fuzzy search across memories
- TTL (time-to-live) support
- Categories for organization

Usage:
    from agent_lib.tools.memory_tools import memory_tools
    agent.tools.include(memory_tools)
    
    # Or standalone
    from agent_lib.tools.memory_tools import MemoryManager
    memory = MemoryManager()
    memory.store("project_context", "This is a Django app...")
    memory.recall("project_context")
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from agent_lib import ToolCollection


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class MemoryConfig:
    """Configuration for memory system."""
    storage_dir: str = ".memory"         # Directory for memory files
    default_ttl_days: int | None = None  # Default TTL (None = forever)
    max_memories: int = 1000             # Max number of memories
    auto_save: bool = True               # Auto-save after changes


DEFAULT_CONFIG = MemoryConfig()


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class Memory:
    """A single memory entry."""
    key: str
    value: str
    category: str = "general"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    expires_at: float | None = None      # Unix timestamp, None = never
    access_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def is_expired(self) -> bool:
        """Check if memory has expired."""
        if self.expires_at is None:
            return False
        return time.time() > self.expires_at
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "category": self.category,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "expires_at": self.expires_at,
            "access_count": self.access_count,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Memory:
        return cls(**data)


# =============================================================================
# Memory Manager
# =============================================================================

class MemoryManager:
    """
    Persistent memory manager for AI agent.
    
    Features:
    - Store/recall key-value pairs
    - Fuzzy search across all memories
    - Categories for organization
    - TTL support for expiring memories
    - Persistence to disk
    """
    
    def __init__(self, config: MemoryConfig | None = None, storage_path: str | None = None):
        self.config = config or DEFAULT_CONFIG
        self._storage_path = storage_path or os.path.join(
            os.getcwd(), self.config.storage_dir, "memories.json"
        )
        self._memories: dict[str, Memory] = {}
        self._lock = threading.Lock()
        self._load()
    
    # -------------------------------------------------------------------------
    # Core Operations
    # -------------------------------------------------------------------------
    
    def store(
        self,
        key: str,
        value: str,
        category: str = "general",
        ttl_days: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Store a memory.
        
        Args:
            key: Unique key for this memory
            value: Content to store
            category: Category for organization
            ttl_days: Days until expiry (None = use default or forever)
            metadata: Additional metadata
            
        Returns:
            Dict with success status
        """
        with self._lock:
            # Calculate expiry
            expires_at = None
            ttl = ttl_days or self.config.default_ttl_days
            if ttl:
                expires_at = time.time() + (ttl * 24 * 60 * 60)
            
            # Check if updating existing
            if key in self._memories:
                existing = self._memories[key]
                existing.value = value
                existing.updated_at = time.time()
                existing.category = category
                existing.expires_at = expires_at
                if metadata:
                    existing.metadata.update(metadata)
                action = "updated"
            else:
                # Enforce max memories limit
                if len(self._memories) >= self.config.max_memories:
                    self._evict_oldest()
                
                self._memories[key] = Memory(
                    key=key,
                    value=value,
                    category=category,
                    expires_at=expires_at,
                    metadata=metadata or {},
                )
                action = "created"
            
            if self.config.auto_save:
                self._save()
            
            return {
                "success": True,
                "action": action,
                "key": key,
                "category": category,
            }
    
    def recall(self, key: str) -> dict[str, Any]:
        """
        Recall a memory by key.
        
        Args:
            key: Memory key
            
        Returns:
            Dict with value and metadata, or error if not found
        """
        with self._lock:
            if key not in self._memories:
                return {
                    "success": False,
                    "error": f"Memory not found: {key}",
                }
            
            memory = self._memories[key]
            
            # Check expiry
            if memory.is_expired():
                del self._memories[key]
                if self.config.auto_save:
                    self._save()
                return {
                    "success": False,
                    "error": f"Memory expired: {key}",
                }
            
            # Update access count
            memory.access_count += 1
            
            return {
                "success": True,
                "key": key,
                "value": memory.value,
                "category": memory.category,
                "created_at": datetime.fromtimestamp(memory.created_at).isoformat(),
                "access_count": memory.access_count,
                "metadata": memory.metadata,
            }
    
    def search(
        self,
        query: str,
        category: str | None = None,
        limit: int = 10,
        min_score: float = 0.3,
    ) -> list[dict[str, Any]]:
        """
        Search memories by content or key.
        
        Args:
            query: Search query
            category: Filter by category (None = all)
            limit: Max results
            min_score: Minimum similarity score (0-1)
            
        Returns:
            List of matching memories with scores
        """
        with self._lock:
            results = []
            query_lower = query.lower()
            
            for key, memory in self._memories.items():
                # Skip expired
                if memory.is_expired():
                    continue
                
                # Filter by category
                if category and memory.category != category:
                    continue
                
                # Calculate similarity scores
                key_score = self._similarity(query_lower, key.lower())
                value_score = self._similarity(query_lower, memory.value.lower())
                
                # Also check for substring match
                if query_lower in key.lower():
                    key_score = max(key_score, 0.8)
                if query_lower in memory.value.lower():
                    value_score = max(value_score, 0.7)
                
                score = max(key_score, value_score)
                
                if score >= min_score:
                    results.append({
                        "key": key,
                        "value": memory.value[:200] + ("..." if len(memory.value) > 200 else ""),
                        "category": memory.category,
                        "score": round(score, 3),
                    })
            
            # Sort by score descending
            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:limit]
    
    def list_memories(
        self,
        category: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """
        List all memories.
        
        Args:
            category: Filter by category (None = all)
            limit: Max results
        """
        with self._lock:
            results = []
            
            for key, memory in self._memories.items():
                if memory.is_expired():
                    continue
                
                if category and memory.category != category:
                    continue
                
                results.append({
                    "key": key,
                    "category": memory.category,
                    "preview": memory.value[:100] + ("..." if len(memory.value) > 100 else ""),
                    "created_at": datetime.fromtimestamp(memory.created_at).isoformat(),
                    "access_count": memory.access_count,
                })
            
            # Sort by most recently created
            results.sort(key=lambda x: x["created_at"], reverse=True)
            return results[:limit]
    
    def delete(self, key: str) -> dict[str, Any]:
        """Delete a memory by key."""
        with self._lock:
            if key not in self._memories:
                return {"success": False, "error": f"Memory not found: {key}"}
            
            del self._memories[key]
            
            if self.config.auto_save:
                self._save()
            
            return {"success": True, "deleted": key}
    
    def clear(self, category: str | None = None) -> dict[str, Any]:
        """
        Clear memories.
        
        Args:
            category: Clear only this category (None = clear all)
        """
        with self._lock:
            if category:
                keys = [k for k, m in self._memories.items() if m.category == category]
                for key in keys:
                    del self._memories[key]
                count = len(keys)
            else:
                count = len(self._memories)
                self._memories.clear()
            
            if self.config.auto_save:
                self._save()
            
            return {"success": True, "cleared": count}
    
    def get_categories(self) -> list[str]:
        """Get all unique categories."""
        with self._lock:
            return list(set(m.category for m in self._memories.values() if not m.is_expired()))
    
    def get_stats(self) -> dict[str, Any]:
        """Get memory statistics."""
        with self._lock:
            categories = {}
            total_size = 0
            
            for memory in self._memories.values():
                if memory.is_expired():
                    continue
                cat = memory.category
                categories[cat] = categories.get(cat, 0) + 1
                total_size += len(memory.value)
            
            return {
                "total_memories": len(self._memories),
                "categories": categories,
                "total_size_bytes": total_size,
                "storage_path": self._storage_path,
            }
    
    # -------------------------------------------------------------------------
    # Persistence
    # -------------------------------------------------------------------------
    
    def _load(self):
        """Load memories from disk."""
        if not os.path.exists(self._storage_path):
            return
        
        try:
            with open(self._storage_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            for item in data:
                memory = Memory.from_dict(item)
                if not memory.is_expired():
                    self._memories[memory.key] = memory
        except Exception:
            pass  # Start fresh if corrupted
    
    def _save(self):
        """Save memories to disk."""
        os.makedirs(os.path.dirname(self._storage_path) or '.', exist_ok=True)
        
        # Filter expired before saving
        valid = [m.to_dict() for m in self._memories.values() if not m.is_expired()]
        
        with open(self._storage_path, 'w', encoding='utf-8') as f:
            json.dump(valid, f, indent=2)
    
    def _evict_oldest(self):
        """Remove oldest memory when at capacity."""
        if not self._memories:
            return
        
        # Find oldest by created_at
        oldest_key = min(self._memories.keys(), key=lambda k: self._memories[k].created_at)
        del self._memories[oldest_key]
    
    def _similarity(self, a: str, b: str) -> float:
        """Calculate string similarity ratio."""
        return SequenceMatcher(None, a, b).ratio()


# =============================================================================
# Global Instance
# =============================================================================

_memory_manager = MemoryManager()


# =============================================================================
# ToolCollection Integration
# =============================================================================

memory_tools = ToolCollection()

@memory_tools
def store_memory(
    key: str,
    value: str,
    category: str = "general",
    ttl_days: int = None,
) -> dict:
    """
    Store a memory for later recall.

    Use this to remember important context, decisions, or information
    that should persist across sessions.

    Args:
        key: Unique key for this memory (e.g., "project_goal", "user_preference")
        value: Content to remember
        category: Category for organization (e.g., "context", "decision", "fact")
        ttl_days: Days until this memory expires (None = forever)

    Returns:
        Result with success status
    """
    return _memory_manager.store(key, value, category, ttl_days)

@memory_tools
def recall_memory(key: str) -> dict:
    """
    Recall a stored memory by its key.

    Args:
        key: The key used when storing the memory

    Returns:
        The memory value and metadata, or error if not found
    """
    return _memory_manager.recall(key)

@memory_tools
def search_memory(
    query: str,
    category: str = None,
    limit: int = 10,
) -> list:
    """
    Search across all memories by content or key.

    Args:
        query: Search text
        category: Filter by category (None = search all)
        limit: Maximum results to return

    Returns:
        List of matching memories with relevance scores
    """
    return _memory_manager.search(query, category, limit)

@memory_tools
def list_memories(category: str = None, limit: int = 50) -> list:
    """
    List all stored memories.

    Args:
        category: Filter by category (None = all)
        limit: Maximum memories to list

    Returns:
        List of memory previews
    """
    return _memory_manager.list_memories(category, limit)

@memory_tools
def delete_memory(key: str) -> dict:
    """
    Delete a specific memory.

    Args:
        key: Memory key to delete
    """
    return _memory_manager.delete(key)

@memory_tools
def clear_memories(category: str = None) -> dict:
    """
    Clear memories.

    Args:
        category: Clear only this category (None = clear ALL memories)
    """
    return _memory_manager.clear(category)

@memory_tools
def memory_stats() -> dict:
    """
    Get memory system statistics.

    Returns:
        Stats including total memories, categories, and storage size
    """
    return _memory_manager.get_stats()


