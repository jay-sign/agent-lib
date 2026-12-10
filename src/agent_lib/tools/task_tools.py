"""
Task Planner for AI Agent

Provides structured task management with:
- Task decomposition into subtasks
- Progress tracking
- Status updates
- Priority management

Usage:
    from agent_lib.tools.task_tools import task_tools
    agent.tools.include(task_tools)
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from agent_lib import ToolCollection


# =============================================================================
# Data Models
# =============================================================================

class TaskStatus(Enum):
    """Task status values."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


class TaskPriority(Enum):
    """Task priority levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Task:
    """A task or subtask."""
    id: str
    title: str
    description: str = ""
    status: TaskStatus = TaskStatus.PENDING
    priority: TaskPriority = TaskPriority.MEDIUM
    parent_id: str | None = None
    subtask_ids: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    notes: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "status": self.status.value,
            "priority": self.priority.value,
            "parent_id": self.parent_id,
            "subtask_ids": self.subtask_ids,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
            "notes": self.notes,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Task:
        data["status"] = TaskStatus(data["status"])
        data["priority"] = TaskPriority(data["priority"])
        return cls(**data)


# =============================================================================
# Task Planner
# =============================================================================

class TaskPlanner:
    """
    Task planning and tracking system.
    
    Features:
    - Create tasks with subtasks
    - Track progress
    - Priority management
    - Persistence
    """
    
    def __init__(self, storage_path: str | None = None):
        self._storage_path = storage_path or os.path.join(
            os.getcwd(), ".memory", "tasks.json"
        )
        self._tasks: dict[str, Task] = {}
        self._active_task_id: str | None = None
        self._lock = threading.Lock()
        self._load()
    
    # -------------------------------------------------------------------------
    # Task Creation
    # -------------------------------------------------------------------------
    
    def create_task(
        self,
        title: str,
        description: str = "",
        subtasks: list[str] | None = None,
        priority: str = "medium",
        set_active: bool = True,
    ) -> dict[str, Any]:
        """
        Create a new task with optional subtasks.
        
        Args:
            title: Task title
            description: Detailed description
            subtasks: List of subtask titles
            priority: low, medium, high, critical
            set_active: Set as the active task
            
        Returns:
            Created task info
        """
        with self._lock:
            task_id = str(uuid4())[:8]
            
            task = Task(
                id=task_id,
                title=title,
                description=description,
                priority=TaskPriority(priority),
            )
            
            # Create subtasks
            if subtasks:
                for subtask_title in subtasks:
                    subtask_id = str(uuid4())[:8]
                    subtask = Task(
                        id=subtask_id,
                        title=subtask_title,
                        parent_id=task_id,
                    )
                    self._tasks[subtask_id] = subtask
                    task.subtask_ids.append(subtask_id)
            
            self._tasks[task_id] = task
            
            if set_active:
                self._active_task_id = task_id
            
            self._save()
            
            return {
                "success": True,
                "task_id": task_id,
                "title": title,
                "subtasks": len(task.subtask_ids),
                "is_active": set_active,
            }
    
    def add_subtask(
        self,
        parent_id: str,
        title: str,
        description: str = "",
    ) -> dict[str, Any]:
        """Add a subtask to an existing task."""
        with self._lock:
            if parent_id not in self._tasks:
                return {"success": False, "error": f"Task not found: {parent_id}"}
            
            parent = self._tasks[parent_id]
            
            subtask_id = str(uuid4())[:8]
            subtask = Task(
                id=subtask_id,
                title=title,
                description=description,
                parent_id=parent_id,
            )
            
            self._tasks[subtask_id] = subtask
            parent.subtask_ids.append(subtask_id)
            parent.updated_at = time.time()
            
            self._save()
            
            return {
                "success": True,
                "subtask_id": subtask_id,
                "title": title,
                "parent_id": parent_id,
            }
    
    # -------------------------------------------------------------------------
    # Task Updates
    # -------------------------------------------------------------------------
    
    def update_status(
        self,
        task_id: str,
        status: str,
        note: str | None = None,
    ) -> dict[str, Any]:
        """
        Update task status.
        
        Args:
            task_id: Task ID
            status: pending, in_progress, completed, blocked, cancelled
            note: Optional status note
        """
        with self._lock:
            if task_id not in self._tasks:
                return {"success": False, "error": f"Task not found: {task_id}"}
            
            task = self._tasks[task_id]
            old_status = task.status.value
            task.status = TaskStatus(status)
            task.updated_at = time.time()
            
            if status == "completed":
                task.completed_at = time.time()
            
            if note:
                task.notes.append(f"[{status}] {note}")
            
            # Auto-update parent if all subtasks completed
            if task.parent_id and status == "completed":
                self._check_parent_completion(task.parent_id)
            
            self._save()
            
            return {
                "success": True,
                "task_id": task_id,
                "old_status": old_status,
                "new_status": status,
            }
    
    def add_note(self, task_id: str, note: str) -> dict[str, Any]:
        """Add a note to a task."""
        with self._lock:
            if task_id not in self._tasks:
                return {"success": False, "error": f"Task not found: {task_id}"}
            
            task = self._tasks[task_id]
            timestamp = datetime.now().strftime("%H:%M")
            task.notes.append(f"[{timestamp}] {note}")
            task.updated_at = time.time()
            
            self._save()
            
            return {"success": True, "task_id": task_id}
    
    def _check_parent_completion(self, parent_id: str):
        """Check if all subtasks are completed and update parent."""
        parent = self._tasks.get(parent_id)
        if not parent:
            return
        
        all_completed = all(
            self._tasks[sid].status == TaskStatus.COMPLETED
            for sid in parent.subtask_ids
            if sid in self._tasks
        )
        
        if all_completed and parent.subtask_ids:
            parent.status = TaskStatus.COMPLETED
            parent.completed_at = time.time()
    
    # -------------------------------------------------------------------------
    # Task Retrieval
    # -------------------------------------------------------------------------
    
    def get_task(self, task_id: str) -> dict[str, Any] | None:
        """Get task details."""
        with self._lock:
            if task_id not in self._tasks:
                return None
            
            task = self._tasks[task_id]
            result = task.to_dict()
            
            # Add subtask details
            if task.subtask_ids:
                result["subtasks"] = [
                    {
                        "id": sid,
                        "title": self._tasks[sid].title,
                        "status": self._tasks[sid].status.value,
                    }
                    for sid in task.subtask_ids
                    if sid in self._tasks
                ]
            
            return result
    
    def get_active_task(self) -> dict[str, Any] | None:
        """Get the currently active task."""
        if not self._active_task_id:
            return None
        return self.get_task(self._active_task_id)
    
    def set_active_task(self, task_id: str) -> dict[str, Any]:
        """Set the active task."""
        with self._lock:
            if task_id not in self._tasks:
                return {"success": False, "error": f"Task not found: {task_id}"}
            
            self._active_task_id = task_id
            self._save()
            
            return {
                "success": True,
                "active_task": self._tasks[task_id].title,
            }
    
    def get_progress(self, task_id: str | None = None) -> dict[str, Any]:
        """
        Get task progress.
        
        Args:
            task_id: Task ID (None = active task)
        """
        task_id = task_id or self._active_task_id
        
        with self._lock:
            if not task_id or task_id not in self._tasks:
                return {"error": "No active task"}
            
            task = self._tasks[task_id]
            
            if not task.subtask_ids:
                return {
                    "task": task.title,
                    "status": task.status.value,
                    "progress": 100 if task.status == TaskStatus.COMPLETED else 0,
                }
            
            completed = sum(
                1 for sid in task.subtask_ids
                if sid in self._tasks and self._tasks[sid].status == TaskStatus.COMPLETED
            )
            total = len(task.subtask_ids)
            
            return {
                "task": task.title,
                "status": task.status.value,
                "completed": completed,
                "total": total,
                "progress": round(completed / total * 100) if total > 0 else 0,
            }
    
    def list_tasks(
        self,
        status: str | None = None,
        include_subtasks: bool = False,
    ) -> list[dict[str, Any]]:
        """
        List all tasks.
        
        Args:
            status: Filter by status
            include_subtasks: Include subtask-level items
        """
        with self._lock:
            results = []
            
            for task in self._tasks.values():
                # Skip subtasks if not requested
                if task.parent_id and not include_subtasks:
                    continue
                
                # Filter by status
                if status and task.status.value != status:
                    continue
                
                results.append({
                    "id": task.id,
                    "title": task.title,
                    "status": task.status.value,
                    "priority": task.priority.value,
                    "subtasks": len(task.subtask_ids),
                    "is_active": task.id == self._active_task_id,
                })
            
            # Sort by created_at descending
            results.sort(key=lambda x: self._tasks[x["id"]].created_at, reverse=True)
            return results
    
    def delete_task(self, task_id: str) -> dict[str, Any]:
        """Delete a task and its subtasks."""
        with self._lock:
            if task_id not in self._tasks:
                return {"success": False, "error": f"Task not found: {task_id}"}
            
            task = self._tasks[task_id]
            
            # Delete subtasks
            for sid in task.subtask_ids:
                if sid in self._tasks:
                    del self._tasks[sid]
            
            # Remove from parent
            if task.parent_id and task.parent_id in self._tasks:
                parent = self._tasks[task.parent_id]
                parent.subtask_ids.remove(task_id)
            
            del self._tasks[task_id]
            
            if self._active_task_id == task_id:
                self._active_task_id = None
            
            self._save()
            
            return {"success": True, "deleted": task_id}
    
    # -------------------------------------------------------------------------
    # Persistence
    # -------------------------------------------------------------------------
    
    def _load(self):
        """Load tasks from disk."""
        if not os.path.exists(self._storage_path):
            return
        
        try:
            with open(self._storage_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self._tasks = {
                t["id"]: Task.from_dict(t) for t in data.get("tasks", [])
            }
            self._active_task_id = data.get("active_task_id")
        except Exception:
            pass
    
    def _save(self):
        """Save tasks to disk."""
        os.makedirs(os.path.dirname(self._storage_path) or '.', exist_ok=True)
        
        data = {
            "tasks": [t.to_dict() for t in self._tasks.values()],
            "active_task_id": self._active_task_id,
        }
        
        with open(self._storage_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)


# =============================================================================
# Global Instance
# =============================================================================

_planner = TaskPlanner()


# =============================================================================
# ToolCollection Integration
# =============================================================================

task_tools = ToolCollection()

@task_tools
def create_task(
    title: str,
    description: str = "",
    subtasks_csv: str = "",
    priority: Literal["low", "medium", "high", "critical"] = "medium",
) -> dict:
    """
    Create a new task with optional subtasks.

    Use this to plan work by breaking it into smaller steps.

    Args:
        title: Main task title (short, descriptive name)
        description: Detailed description of what needs to be done
        subtasks_csv: Comma-separated list of subtask titles (e.g., "Step 1, Step 2, Step 3")
        priority: Task priority level - low, medium, high, or critical

    Returns:
        Created task info with ID
    """
    subtasks = [s.strip() for s in subtasks_csv.split(",") if s.strip()] if subtasks_csv else None
    return _planner.create_task(title, description, subtasks, priority)

@task_tools
def add_subtask(parent_id: str, title: str, description: str = "") -> dict:
    """
    Add a subtask to an existing task.

    Args:
    parent_id: Parent task ID
    title: Subtask title
    description: Subtask description
    """
    return _planner.add_subtask(parent_id, title, description)

@task_tools
def update_task_status(
    task_id: str,
    status: Literal["pending", "in_progress", "completed", "blocked", "cancelled"],
    note: str = None,
) -> dict:
    """
    Update a task's status.

    Args:
        task_id: Task ID to update
        status: New status - pending, in_progress, completed, blocked, or cancelled
        note: Optional note explaining the status change
    """
    return _planner.update_status(task_id, status, note)

@task_tools
def get_current_task() -> dict:
    """
    Get the currently active task and its progress.

    Returns:
    Active task details with subtasks and progress
    """
    task = _planner.get_active_task()
    if task:
        progress = _planner.get_progress()
        task["progress"] = progress
    return task or {"error": "No active task"}

@task_tools
def get_task_progress(task_id: str = None) -> dict:
    """
    Get progress on a task.

    Args:
    task_id: Task ID (None = active task)

    Returns:
    Progress percentage and completion stats
    """
    return _planner.get_progress(task_id)

@task_tools
def list_tasks(
    status: Literal["pending", "in_progress", "completed", "blocked", "cancelled"] = None,
) -> list:
    """
    List all tasks.

    Args:
        status: Filter by status (None = show all tasks)

    Returns:
        List of tasks with status and progress
    """
    return _planner.list_tasks(status)

@task_tools
def set_active_task(task_id: str) -> dict:
    """
    Set a task as the active/current task.

    Args:
    task_id: Task ID to make active
    """
    return _planner.set_active_task(task_id)

@task_tools
def add_task_note(task_id: str, note: str) -> dict:
    """
    Add a note to a task.

    Args:
    task_id: Task ID
    note: Note content
    """
    return _planner.add_note(task_id, note)

