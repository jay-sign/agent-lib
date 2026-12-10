"""
File System Tools for AI Agent

Provides comprehensive file system operations:
- Directory listing and creation
- File copying, moving, deleting
- File information and searching
- Path utilities

Usage:
    from agent_lib.tools.file_tools import file_tools
    agent.tools.include(file_tools)
"""

from __future__ import annotations

import fnmatch
import os
import shutil
import stat
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_lib import ToolCollection


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class FileConfig:
    """Configuration for file system operations."""
    max_list_items: int = 500            # Max items in directory listing
    max_file_size_mb: int = 100          # Max file size for operations
    max_search_results: int = 200        # Max search results
    follow_symlinks: bool = False        # Follow symbolic links
    default_exclude_dirs: list[str] = field(default_factory=lambda: [
        ".git", "node_modules", "__pycache__", ".venv", "venv",
        ".tox", "dist", "build", ".eggs", "*.egg-info"
    ])


DEFAULT_CONFIG = FileConfig()


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class FileInfo:
    """Information about a file or directory."""
    path: str
    name: str
    is_dir: bool
    is_file: bool
    size: int = 0
    created_at: float | None = None
    modified_at: float | None = None
    accessed_at: float | None = None
    permissions: str = ""
    is_symlink: bool = False
    extension: str = ""
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "name": self.name,
            "is_dir": self.is_dir,
            "is_file": self.is_file,
            "size": self.size,
            "size_human": self._human_size(),
            "created_at": datetime.fromtimestamp(self.created_at).isoformat() if self.created_at else None,
            "modified_at": datetime.fromtimestamp(self.modified_at).isoformat() if self.modified_at else None,
            "permissions": self.permissions,
            "is_symlink": self.is_symlink,
            "extension": self.extension,
        }
    
    def _human_size(self) -> str:
        """Convert size to human readable format."""
        sz = float(self.size)
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if sz < 1024:
                return f"{sz:.1f} {unit}"
            sz /= 1024
        return f"{sz:.1f} PB"



# =============================================================================
# File System Manager
# =============================================================================

class FileSystemManager:
    """
    Comprehensive file system operations.
    
    Features:
    - Safe file operations with validation
    - Recursive operations
    - Pattern matching
    - Detailed file information
    """
    
    def __init__(self, config: FileConfig | None = None):
        self.config = config or DEFAULT_CONFIG
    
    # -------------------------------------------------------------------------
    # Directory Operations
    # -------------------------------------------------------------------------
    
    def list_directory(
        self,
        path: str = ".",
        recursive: bool = False,
        pattern: str | None = None,
        include_hidden: bool = False,
        max_depth: int | None = None,
    ) -> dict[str, Any]:
        """
        List contents of a directory.
        
        Args:
            path: Directory path
            recursive: List recursively
            pattern: Glob pattern to filter (e.g., "*.py")
            include_hidden: Include hidden files/directories
            max_depth: Maximum recursion depth (None = unlimited)
            
        Returns:
            Dict with items list and metadata
        """
        abs_path = os.path.abspath(path)
        
        if not os.path.exists(abs_path):
            return {"success": False, "error": f"Path not found: {path}"}
        
        if not os.path.isdir(abs_path):
            return {"success": False, "error": f"Not a directory: {path}"}
        
        items = []
        total_size = 0
        dir_count = 0
        file_count = 0
        
        try:
            if recursive:
                for root, dirs, files in os.walk(abs_path, followlinks=self.config.follow_symlinks):
                    # Check depth
                    if max_depth is not None:
                        depth = root[len(abs_path):].count(os.sep)
                        if depth >= max_depth:
                            dirs.clear()  # Don't go deeper
                            continue
                    
                    # Filter hidden
                    if not include_hidden:
                        dirs[:] = [d for d in dirs if not d.startswith('.')]
                        files = [f for f in files if not f.startswith('.')]
                    
                    # Exclude patterns
                    dirs[:] = [d for d in dirs if not self._should_exclude(d)]
                    
                    # Process files
                    for name in files:
                        if len(items) >= self.config.max_list_items:
                            break
                        
                        full_path = os.path.join(root, name)
                        rel_path = os.path.relpath(full_path, abs_path)
                        
                        if pattern and not fnmatch.fnmatch(name, pattern):
                            continue
                        
                        info = self._get_file_info(full_path)
                        if info:
                            info.path = rel_path
                            items.append(info.to_dict())
                            total_size += info.size
                            file_count += 1
                    
                    # Process directories
                    for name in dirs:
                        if len(items) >= self.config.max_list_items:
                            break
                        
                        full_path = os.path.join(root, name)
                        rel_path = os.path.relpath(full_path, abs_path)
                        
                        info = self._get_file_info(full_path)
                        if info:
                            info.path = rel_path
                            items.append(info.to_dict())
                            dir_count += 1
            else:
                # Non-recursive listing
                for name in os.listdir(abs_path):
                    if len(items) >= self.config.max_list_items:
                        break
                    
                    if not include_hidden and name.startswith('.'):
                        continue
                    
                    if pattern and not fnmatch.fnmatch(name, pattern):
                        continue
                    
                    full_path = os.path.join(abs_path, name)
                    info = self._get_file_info(full_path)
                    
                    if info:
                        items.append(info.to_dict())
                        if info.is_dir:
                            dir_count += 1
                        else:
                            file_count += 1
                            total_size += info.size
            
            # Sort: directories first, then by name
            items.sort(key=lambda x: (not x['is_dir'], x['name'].lower()))
            
            return {
                "success": True,
                "path": abs_path,
                "items": items,
                "total_items": len(items),
                "directories": dir_count,
                "files": file_count,
                "total_size": total_size,
                "truncated": len(items) >= self.config.max_list_items,
            }
            
        except PermissionError:
            return {"success": False, "error": f"Permission denied: {path}"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def create_directory(
        self,
        path: str,
        parents: bool = True,
        exist_ok: bool = True,
    ) -> dict[str, Any]:
        """
        Create a directory.
        
        Args:
            path: Directory path to create
            parents: Create parent directories as needed
            exist_ok: Don't error if directory exists
            
        Returns:
            Result with created path
        """
        abs_path = os.path.abspath(path)
        
        try:
            if parents:
                os.makedirs(abs_path, exist_ok=exist_ok)
            else:
                if exist_ok and os.path.exists(abs_path):
                    return {"success": True, "path": abs_path, "created": False}
                os.mkdir(abs_path)
            
            return {
                "success": True,
                "path": abs_path,
                "created": True,
            }
            
        except FileExistsError:
            return {"success": False, "error": f"Directory already exists: {path}"}
        except PermissionError:
            return {"success": False, "error": f"Permission denied: {path}"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def delete_directory(
        self,
        path: str,
        recursive: bool = False,
    ) -> dict[str, Any]:
        """
        Delete a directory.
        
        Args:
            path: Directory to delete
            recursive: Delete contents recursively (required for non-empty dirs)
            
        Returns:
            Result with deletion status
        """
        abs_path = os.path.abspath(path)
        
        if not os.path.exists(abs_path):
            return {"success": False, "error": f"Directory not found: {path}"}
        
        if not os.path.isdir(abs_path):
            return {"success": False, "error": f"Not a directory: {path}"}
        
        try:
            if recursive:
                shutil.rmtree(abs_path)
            else:
                os.rmdir(abs_path)
            
            return {
                "success": True,
                "deleted": abs_path,
            }
            
        except OSError as e:
            if not recursive and "not empty" in str(e).lower():
                return {"success": False, "error": f"Directory not empty. Use recursive=True to delete: {path}"}
            return {"success": False, "error": str(e)}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    # -------------------------------------------------------------------------
    # File Operations
    # -------------------------------------------------------------------------
    
    def get_file_info(self, path: str) -> dict[str, Any]:
        """
        Get detailed information about a file or directory.
        
        Args:
            path: File or directory path
            
        Returns:
            Detailed file information
        """
        abs_path = os.path.abspath(path)
        
        if not os.path.exists(abs_path):
            return {"success": False, "error": f"Path not found: {path}"}
        
        info = self._get_file_info(abs_path)
        if info:
            result = info.to_dict()
            result["success"] = True
            
            # Add extra details
            result["absolute_path"] = abs_path
            result["parent"] = os.path.dirname(abs_path)
            
            if info.is_dir:
                # Count contents
                try:
                    contents = os.listdir(abs_path)
                    result["child_count"] = len(contents)
                except PermissionError:
                    result["child_count"] = None
            
            return result
        
        return {"success": False, "error": f"Could not get info for: {path}"}
    
    def copy_file(
        self,
        src: str,
        dst: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """
        Copy a file.
        
        Args:
            src: Source file path
            dst: Destination path (file or directory)
            overwrite: Overwrite if destination exists
            
        Returns:
            Result with destination path
        """
        src_abs = os.path.abspath(src)
        dst_abs = os.path.abspath(dst)
        
        if not os.path.exists(src_abs):
            return {"success": False, "error": f"Source not found: {src}"}
        
        if not os.path.isfile(src_abs):
            return {"success": False, "error": f"Source is not a file: {src}"}
        
        # Check file size
        size = os.path.getsize(src_abs)
        if size > self.config.max_file_size_mb * 1024 * 1024:
            return {"success": False, "error": f"File too large: {size / 1024 / 1024:.1f} MB (max {self.config.max_file_size_mb} MB)"}
        
        # If dst is a directory, append source filename
        if os.path.isdir(dst_abs):
            dst_abs = os.path.join(dst_abs, os.path.basename(src_abs))
        
        if os.path.exists(dst_abs) and not overwrite:
            return {"success": False, "error": f"Destination exists: {dst_abs}. Use overwrite=True"}
        
        try:
            # Create parent directory if needed
            os.makedirs(os.path.dirname(dst_abs) or '.', exist_ok=True)
            
            shutil.copy2(src_abs, dst_abs)  # copy2 preserves metadata
            
            return {
                "success": True,
                "source": src_abs,
                "destination": dst_abs,
                "size": size,
            }
            
        except PermissionError:
            return {"success": False, "error": f"Permission denied"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def copy_directory(
        self,
        src: str,
        dst: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """
        Copy a directory recursively.
        
        Args:
            src: Source directory path
            dst: Destination directory path
            overwrite: Overwrite if destination exists
            
        Returns:
            Result with destination path and file count
        """
        src_abs = os.path.abspath(src)
        dst_abs = os.path.abspath(dst)
        
        if not os.path.exists(src_abs):
            return {"success": False, "error": f"Source not found: {src}"}
        
        if not os.path.isdir(src_abs):
            return {"success": False, "error": f"Source is not a directory: {src}"}
        
        if os.path.exists(dst_abs):
            if not overwrite:
                return {"success": False, "error": f"Destination exists: {dst_abs}. Use overwrite=True"}
            shutil.rmtree(dst_abs)
        
        try:
            shutil.copytree(src_abs, dst_abs)
            
            # Count copied items
            file_count = sum(len(files) for _, _, files in os.walk(dst_abs))
            dir_count = sum(len(dirs) for _, dirs, _ in os.walk(dst_abs))
            
            return {
                "success": True,
                "source": src_abs,
                "destination": dst_abs,
                "files_copied": file_count,
                "directories_copied": dir_count,
            }
            
        except PermissionError:
            return {"success": False, "error": "Permission denied"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def move(
        self,
        src: str,
        dst: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """
        Move a file or directory.
        
        Args:
            src: Source path
            dst: Destination path
            overwrite: Overwrite if destination exists
            
        Returns:
            Result with new path
        """
        src_abs = os.path.abspath(src)
        dst_abs = os.path.abspath(dst)
        
        if not os.path.exists(src_abs):
            return {"success": False, "error": f"Source not found: {src}"}
        
        # If dst is a directory, append source name
        if os.path.isdir(dst_abs):
            dst_abs = os.path.join(dst_abs, os.path.basename(src_abs))
        
        if os.path.exists(dst_abs) and not overwrite:
            return {"success": False, "error": f"Destination exists: {dst_abs}. Use overwrite=True"}
        
        if os.path.exists(dst_abs) and overwrite:
            if os.path.isdir(dst_abs):
                shutil.rmtree(dst_abs)
            else:
                os.remove(dst_abs)
        
        try:
            # Create parent directory if needed
            os.makedirs(os.path.dirname(dst_abs) or '.', exist_ok=True)
            
            shutil.move(src_abs, dst_abs)
            
            return {
                "success": True,
                "source": src_abs,
                "destination": dst_abs,
            }
            
        except PermissionError:
            return {"success": False, "error": "Permission denied"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def delete_file(
        self,
        path: str,
        missing_ok: bool = False,
    ) -> dict[str, Any]:
        """
        Delete a file.
        
        Args:
            path: File path to delete
            missing_ok: Don't error if file doesn't exist
            
        Returns:
            Result with deletion status
        """
        abs_path = os.path.abspath(path)
        
        if not os.path.exists(abs_path):
            if missing_ok:
                return {"success": True, "deleted": False, "message": "File did not exist"}
            return {"success": False, "error": f"File not found: {path}"}
        
        if os.path.isdir(abs_path):
            return {"success": False, "error": f"Path is a directory. Use delete_directory(): {path}"}
        
        try:
            os.remove(abs_path)
            return {
                "success": True,
                "deleted": True,
                "path": abs_path,
            }
            
        except PermissionError:
            return {"success": False, "error": f"Permission denied: {path}"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def rename(
        self,
        path: str,
        new_name: str,
    ) -> dict[str, Any]:
        """
        Rename a file or directory.
        
        Args:
            path: Current path
            new_name: New name (just the name, not full path)
            
        Returns:
            Result with new path
        """
        abs_path = os.path.abspath(path)
        
        if not os.path.exists(abs_path):
            return {"success": False, "error": f"Path not found: {path}"}
        
        if os.sep in new_name or (os.altsep and os.altsep in new_name):
            return {"success": False, "error": f"new_name should be just the name, not a path: {new_name}"}
        
        parent = os.path.dirname(abs_path)
        new_path = os.path.join(parent, new_name)
        
        if os.path.exists(new_path):
            return {"success": False, "error": f"A file with that name already exists: {new_name}"}
        
        try:
            os.rename(abs_path, new_path)
            return {
                "success": True,
                "old_path": abs_path,
                "new_path": new_path,
                "old_name": os.path.basename(abs_path),
                "new_name": new_name,
            }
            
        except PermissionError:
            return {"success": False, "error": "Permission denied"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    # -------------------------------------------------------------------------
    # Search Operations
    # -------------------------------------------------------------------------
    
    def find_files(
        self,
        pattern: str,
        path: str = ".",
        recursive: bool = True,
        include_dirs: bool = False,
        max_results: int | None = None,
    ) -> dict[str, Any]:
        """
        Find files matching a pattern.
        
        Args:
            pattern: Glob pattern (e.g., "*.py", "test_*.js")
            path: Directory to search in
            recursive: Search recursively
            include_dirs: Include directories in results
            max_results: Maximum results to return
            
        Returns:
            List of matching paths
        """
        abs_path = os.path.abspath(path)
        max_results = max_results or self.config.max_search_results
        
        if not os.path.exists(abs_path):
            return {"success": False, "error": f"Path not found: {path}"}
        
        if not os.path.isdir(abs_path):
            return {"success": False, "error": f"Not a directory: {path}"}
        
        matches = []
        
        try:
            if recursive:
                for root, dirs, files in os.walk(abs_path, followlinks=self.config.follow_symlinks):
                    # Exclude patterns
                    dirs[:] = [d for d in dirs if not self._should_exclude(d)]
                    
                    if include_dirs:
                        for name in dirs:
                            if fnmatch.fnmatch(name, pattern):
                                matches.append(os.path.relpath(os.path.join(root, name), abs_path))
                                if len(matches) >= max_results:
                                    break
                    
                    for name in files:
                        if fnmatch.fnmatch(name, pattern):
                            matches.append(os.path.relpath(os.path.join(root, name), abs_path))
                            if len(matches) >= max_results:
                                break
                    
                    if len(matches) >= max_results:
                        break
            else:
                for name in os.listdir(abs_path):
                    full_path = os.path.join(abs_path, name)
                    
                    if os.path.isfile(full_path) or (include_dirs and os.path.isdir(full_path)):
                        if fnmatch.fnmatch(name, pattern):
                            matches.append(name)
                            if len(matches) >= max_results:
                                break
            
            return {
                "success": True,
                "pattern": pattern,
                "base_path": abs_path,
                "matches": matches,
                "count": len(matches),
                "truncated": len(matches) >= max_results,
            }
            
        except PermissionError:
            return {"success": False, "error": f"Permission denied: {path}"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    # -------------------------------------------------------------------------
    # Path Utilities
    # -------------------------------------------------------------------------
    
    def exists(self, path: str) -> dict[str, Any]:
        """Check if a path exists."""
        abs_path = os.path.abspath(path)
        exists = os.path.exists(abs_path)
        
        result = {
            "exists": exists,
            "path": abs_path,
        }
        
        if exists:
            result["is_file"] = os.path.isfile(abs_path)
            result["is_dir"] = os.path.isdir(abs_path)
            result["is_symlink"] = os.path.islink(abs_path)
        
        return result
    
    def get_absolute_path(self, path: str) -> str:
        """Get absolute path."""
        return os.path.abspath(path)
    
    def join_paths(self, *paths: str) -> str:
        """Join path components."""
        return os.path.join(*paths)
    
    # -------------------------------------------------------------------------
    # Internal Helpers
    # -------------------------------------------------------------------------
    
    def _get_file_info(self, path: str) -> FileInfo | None:
        """Get FileInfo for a path."""
        try:
            stat_result = os.stat(path, follow_symlinks=self.config.follow_symlinks)
            
            return FileInfo(
                path=path,
                name=os.path.basename(path),
                is_dir=stat.S_ISDIR(stat_result.st_mode),
                is_file=stat.S_ISREG(stat_result.st_mode),
                size=stat_result.st_size if stat.S_ISREG(stat_result.st_mode) else 0,
                created_at=getattr(stat_result, 'st_birthtime', stat_result.st_ctime),
                modified_at=stat_result.st_mtime,
                accessed_at=stat_result.st_atime,
                permissions=stat.filemode(stat_result.st_mode),
                is_symlink=os.path.islink(path),
                extension=Path(path).suffix.lower(),
            )
        except (OSError, PermissionError):
            return None
    
    def _should_exclude(self, name: str) -> bool:
        """Check if name matches exclusion patterns."""
        for pattern in self.config.default_exclude_dirs:
            if fnmatch.fnmatch(name, pattern):
                return True
        return False


# =============================================================================
# Global Instance
# =============================================================================

_fs_manager = FileSystemManager()


# =============================================================================
# ToolCollection Integration
# =============================================================================

file_tools = ToolCollection()

@file_tools
def list_directory(
    path: str = ".",
    recursive: bool = False,
    pattern: str = None,
    include_hidden: bool = False,
) -> dict:
    """
    List contents of a directory.
    
    Args:
        path: Directory path (default: current directory)
        recursive: List subdirectories recursively
        pattern: Glob pattern to filter (e.g., "*.py")
        include_hidden: Include hidden files (starting with .)
        
    Returns:
        List of files and directories with details
    """
    return _fs_manager.list_directory(path, recursive, pattern, include_hidden)

@file_tools
def create_directory(path: str, parents: bool = True) -> dict:
    """
    Create a new directory.
    
    Args:
    path: Directory path to create
    parents: Create parent directories as needed (default: True)
    
    Returns:
    Result with created path
    """
    return _fs_manager.create_directory(path, parents)

@file_tools
def delete_directory(path: str, recursive: bool = False) -> dict:
    """
    Delete a directory.
    
    Args:
    path: Directory to delete
    recursive: Delete contents recursively (required for non-empty dirs)
    
    Returns:
    Deletion result
    """
    return _fs_manager.delete_directory(path, recursive)

@file_tools
def get_file_info(path: str) -> dict:
    """
    Get detailed information about a file or directory.
    
    Args:
    path: Path to file or directory
    
    Returns:
    Size, dates, permissions, and other metadata
    """
    return _fs_manager.get_file_info(path)

@file_tools
def copy_file(src: str, dst: str, overwrite: bool = False) -> dict:
    """
    Copy a file.
    
    Args:
    src: Source file path
    dst: Destination path (file or directory)
    overwrite: Overwrite if destination exists
    
    Returns:
    Result with destination path
    """
    return _fs_manager.copy_file(src, dst, overwrite)

@file_tools
def copy_directory(src: str, dst: str, overwrite: bool = False) -> dict:
    """
    Copy a directory recursively.
    
    Args:
    src: Source directory
    dst: Destination directory
    overwrite: Overwrite if destination exists
    
    Returns:
    Result with file counts
    """
    return _fs_manager.copy_directory(src, dst, overwrite)

@file_tools
def move_file(src: str, dst: str, overwrite: bool = False) -> dict:
    """
    Move a file or directory.
    
    Args:
    src: Source path
    dst: Destination path
    overwrite: Overwrite if destination exists
    
    Returns:
    Result with new path
    """
    return _fs_manager.move(src, dst, overwrite)

@file_tools
def delete_file(path: str) -> dict:
    """
    Delete a file.
    
    Args:
    path: File path to delete
    
    Returns:
    Deletion result
    """
    return _fs_manager.delete_file(path)

@file_tools
def rename_file(path: str, new_name: str) -> dict:
    """
    Rename a file or directory.
    
    Args:
    path: Current path
    new_name: New name (just the name, not full path)
    
    Returns:
    Result with old and new paths
    """
    return _fs_manager.rename(path, new_name)

@file_tools
def find_files(
    pattern: str,
    path: str = ".",
    recursive: bool = True,
) -> dict:
    """
    Find files matching a pattern.
    
    Args:
        pattern: Glob pattern (e.g., "*.py", "test_*.js", "README*")
        path: Directory to search in
        recursive: Search subdirectories
        
    Returns:
        List of matching file paths
    """
    return _fs_manager.find_files(pattern, path, recursive)

@file_tools
def path_exists(path: str) -> dict:
    """
    Check if a path exists.
    
    Args:
    path: Path to check
    
    Returns:
    Whether path exists and if it's a file or directory
    """
    return _fs_manager.exists(path)

