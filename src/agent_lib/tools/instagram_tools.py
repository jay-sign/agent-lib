"""
Instagram Tools for AI Agent

Read-only access to Instagram data using instaloader.
Supports: profiles, posts, reels, stories, highlights, hashtags,
          comments, likes, saved posts, tagged posts, media downloads.

Usage:
    from agents.tools.instagram_tools import instagram_tools
    agent.tools.include(instagram_tools)

Auth:
    Loads session from insta.session (same directory as this file).
    Falls back to username/password login if session is expired/missing.
    New session is auto-saved after successful login.

Account: nn.data
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_lib import ToolCollection

# =============================================================================
# Try importing instaloader
# =============================================================================

try:
    import instaloader
    _HAS_INSTALOADER = True
except ImportError:
    _HAS_INSTALOADER = False


# =============================================================================
# Configuration
# =============================================================================

_INSTAGRAM_USERNAME = "nn.data"
_INSTAGRAM_PASSWORD = "NeuroNode?key=LsyezUYkRc4-n4W"
_SESSION_FILE = Path(__file__).parent / "insta.session"


# =============================================================================
# InstagramManager
# =============================================================================

class InstagramManager:
    """
    Manages an authenticated instaloader session for the nn.data account.

    Authentication flow:
    1. Try to load session from insta.session file
    2. If that fails (expired/missing), login with username/password
    3. Auto-save new session after successful login

    All methods return clean dicts (no raw instaloader objects).
    Errors are returned as {"error": "...", "success": False} dicts.
    """

    def __init__(
        self,
        session_file: str | Path | None = None,
        username: str = _INSTAGRAM_USERNAME,
        password: str = _INSTAGRAM_PASSWORD,
    ):
        if not _HAS_INSTALOADER:
            raise ImportError(
                "instaloader is not installed. Run: pip install instaloader"
            )

        self._username = username
        self._password = password
        self._session_file = Path(session_file) if session_file else _SESSION_FILE

        self.L = instaloader.Instaloader(
            quiet=True,
            download_pictures=True,
            download_videos=True,
            download_video_thumbnails=False,
            download_geotags=False,
            download_comments=False,
            save_metadata=False,
            compress_json=False,
            post_metadata_txt_pattern="",
        )

        self._authenticated = False
        self._init_auth()

    # -------------------------------------------------------------------------
    # Internal Auth
    # -------------------------------------------------------------------------

    def _init_auth(self):
        """Load session or fall back to login."""
        if self._try_load_session():
            self._authenticated = True
            return

        # Session load failed — try login
        if self._try_login():
            self._authenticated = True

    def _try_load_session(self) -> bool:
        """Try loading session file. Returns True on success."""
        if not self._session_file.exists():
            return False
        try:
            self.L.load_session_from_file(
                username=self._username,
                filename=str(self._session_file),
            )
            # Verify session is still valid by checking login status
            if self.L.context.is_logged_in:
                return True
        except Exception:
            pass
        return False

    def _try_login(self) -> bool:
        """Login with username/password. Returns True on success."""
        try:
            self.L.login(self._username, self._password)
            self.L.save_session_to_file(str(self._session_file))
            return True
        except Exception as e:
            print(f"[instagram_tools] Login failed: {e}")
            return False

    def _require_auth(self) -> dict | None:
        """Return error dict if not authenticated, else None."""
        if not self._authenticated:
            return {
                "success": False,
                "error": "Not authenticated. Check session file or credentials.",
            }
        return None

    # -------------------------------------------------------------------------
    # Serializers
    # -------------------------------------------------------------------------

    def _serialize_post(self, post) -> dict[str, Any]:
        """Convert Post object to clean dict."""
        location = None
        try:
            loc = post.location
            if loc:
                location = {
                    "name": loc.name,
                    "lat": loc.lat,
                    "lng": loc.lng,
                }
        except Exception:
            pass

        sidecar_count = 1
        try:
            if post.typename == "GraphSidecar":
                sidecar_count = len(list(post.get_sidecar_nodes()))
        except Exception:
            pass

        return {
            "shortcode": post.shortcode,
            "url": f"https://www.instagram.com/p/{post.shortcode}/",
            "date": post.date_utc.isoformat() if post.date_utc else None,
            "caption": post.caption or "",
            "likes": post.likes,
            "comments": post.comments,
            "is_video": post.is_video,
            "video_url": post.video_url if post.is_video else None,
            "video_view_count": post.video_view_count if post.is_video else None,
            "typename": post.typename,
            "media_count": sidecar_count,
            "is_sponsored": post.is_sponsored,
            "owner": post.owner_username,
            "location": location,
            "accessibility_caption": post.accessibility_caption or "",
        }

    def _serialize_profile(self, profile) -> dict[str, Any]:
        """Convert Profile object to clean dict."""
        return {
            "username": profile.username,
            "full_name": profile.full_name,
            "userid": profile.userid,
            "bio": profile.biography or "",
            "bio_hashtags": profile.biography_hashtags,
            "bio_mentions": profile.biography_mentions,
            "followers": profile.followers,
            "following": profile.followees,
            "posts": profile.mediacount,
            "is_private": profile.is_private,
            "is_verified": profile.is_verified,
            "external_url": profile.external_url or "",
            "business_category": profile.business_category_name or "",
            "followed_by_viewer": profile.followed_by_viewer,
            "follows_viewer": profile.follows_viewer,
            "has_public_story": profile.has_public_story,
            "profile_pic_url": profile.profile_pic_url,
        }

    def _get_profile(self, username: str):
        """Shared helper — load Profile object."""
        return instaloader.Profile.from_username(self.L.context, username)

    def _paginate(self, iterator, max_count: int) -> list:
        """Collect up to max_count items from an iterator, with rate-limit sleep."""
        results = []
        for i, item in enumerate(iterator):
            if i >= max_count:
                break
            results.append(item)
            if i > 0 and i % 10 == 0:
                time.sleep(1)  # gentle rate limiting every 10 items
        return results

    # =========================================================================
    # Group 1 — Profile Info
    # =========================================================================

    def get_profile(self, username: str) -> dict:
        """Get profile info for any Instagram username."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            return {"success": True, **self._serialize_profile(profile)}
        except instaloader.exceptions.ProfileNotExistsException:
            return {"success": False, "error": f"Profile not found: {username}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_own_profile(self) -> dict:
        """Get stats for the agent's own account (nn.data)."""
        return self.get_profile(self._username)

    def get_similar_accounts(self, username: str, max_count: int = 10) -> dict:
        """Get suggested/similar accounts for a profile."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            accounts = self._paginate(profile.get_similar_accounts(), max_count)
            return {
                "success": True,
                "username": username,
                "similar_accounts": [
                    {"username": p.username, "full_name": p.full_name,
                     "followers": p.followers, "is_verified": p.is_verified}
                    for p in accounts
                ],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_followed_hashtags(self, max_count: int = 50) -> dict:
        """Get hashtags followed by the agent's own account."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(self._username)
            hashtags = self._paginate(profile.get_followed_hashtags(), max_count)
            return {
                "success": True,
                "hashtags": [
                    {"name": ht.name, "mediacount": ht.mediacount}
                    for ht in hashtags
                ],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    # =========================================================================
    # Group 2 — Posts
    # =========================================================================

    def get_posts(self, username: str, max_count: int = 12) -> dict:
        """Get latest posts from a profile."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            posts = self._paginate(profile.get_posts(), max_count)
            return {
                "success": True,
                "username": username,
                "count": len(posts),
                "posts": [self._serialize_post(p) for p in posts],
            }
        except instaloader.exceptions.ProfileNotExistsException:
            return {"success": False, "error": f"Profile not found: {username}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_post_by_shortcode(self, shortcode: str) -> dict:
        """Get a single post by its shortcode (the ID in the URL)."""
        err = self._require_auth()
        if err:
            return err
        try:
            post = instaloader.Post.from_shortcode(self.L.context, shortcode)
            return {"success": True, **self._serialize_post(post)}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_post_comments(self, shortcode: str, max_count: int = 50) -> dict:
        """Get comments on a post (including nested replies)."""
        err = self._require_auth()
        if err:
            return err
        try:
            post = instaloader.Post.from_shortcode(self.L.context, shortcode)
            comments_raw = self._paginate(post.get_comments(), max_count)
            comments = []
            for c in comments_raw:
                comment_data = {
                    "id": c.id,
                    "text": c.text,
                    "created_at": c.created_at_utc.isoformat(),
                    "owner": c.owner.username,
                    "likes": c.likes_count,
                    "replies": [],
                }
                try:
                    for reply in c.answers:
                        comment_data["replies"].append({
                            "id": reply.id,
                            "text": reply.text,
                            "created_at": reply.created_at_utc.isoformat(),
                            "owner": reply.owner.username,
                        })
                except Exception:
                    pass
                comments.append(comment_data)

            return {
                "success": True,
                "shortcode": shortcode,
                "post_url": f"https://www.instagram.com/p/{shortcode}/",
                "count": len(comments),
                "comments": comments,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_post_likes(self, shortcode: str, max_count: int = 50) -> dict:
        """Get users who liked a post (requires login, may be rate-limited)."""
        err = self._require_auth()
        if err:
            return err
        try:
            post = instaloader.Post.from_shortcode(self.L.context, shortcode)
            likers_raw = self._paginate(post.get_likes(), max_count)
            return {
                "success": True,
                "shortcode": shortcode,
                "total_likes": post.likes,
                "returned_count": len(likers_raw),
                "likers": [
                    {"username": p.username, "full_name": p.full_name}
                    for p in likers_raw
                ],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_tagged_posts(self, username: str, max_count: int = 12) -> dict:
        """Get posts where a user is tagged."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            posts = self._paginate(profile.get_tagged_posts(), max_count)
            return {
                "success": True,
                "username": username,
                "count": len(posts),
                "posts": [self._serialize_post(p) for p in posts],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_saved_posts(self, max_count: int = 20) -> dict:
        """Get posts saved/bookmarked by the agent's own account."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(self._username)
            posts = self._paginate(profile.get_saved_posts(), max_count)
            return {
                "success": True,
                "count": len(posts),
                "posts": [self._serialize_post(p) for p in posts],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_reels(self, username: str, max_count: int = 12) -> dict:
        """Get reels from a profile."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            reels = self._paginate(profile.get_reels(), max_count)
            return {
                "success": True,
                "username": username,
                "count": len(reels),
                "reels": [self._serialize_post(r) for r in reels],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_igtv_posts(self, username: str, max_count: int = 12) -> dict:
        """Get IGTV videos from a profile."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            igtv = self._paginate(profile.get_igtv_posts(), max_count)
            return {
                "success": True,
                "username": username,
                "count": len(igtv),
                "igtv_posts": [self._serialize_post(p) for p in igtv],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    # =========================================================================
    # Group 3 — Stories & Highlights
    # =========================================================================

    def get_stories(self, username: str) -> dict:
        """Get currently active stories from a profile."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            stories_list = list(self.L.get_stories(userids=[profile.userid]))

            if not stories_list:
                return {
                    "success": True,
                    "username": username,
                    "count": 0,
                    "stories": [],
                    "note": "No active stories, or stories are private.",
                }

            story = stories_list[0]
            items = []
            for item in story.get_items():
                items.append({
                    "mediaid": item.mediaid,
                    "date": item.date_utc.isoformat(),
                    "expiring_at": item.expiring_utc.isoformat() if item.expiring_utc else None,
                    "is_video": item.is_video,
                    "url": item.url,
                    "video_url": item.video_url if item.is_video else None,
                })

            return {
                "success": True,
                "username": username,
                "item_count": story.itemcount,
                "last_seen": story.last_seen_utc.isoformat() if story.last_seen_utc else None,
                "stories": items,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_highlights(self, username: str) -> dict:
        """Get highlight reels from a profile."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            highlights_data = []

            for hl in self.L.get_highlights(profile):
                items = []
                try:
                    for item in hl.get_items():
                        items.append({
                            "date": item.date_utc.isoformat(),
                            "is_video": item.is_video,
                            "url": item.url,
                        })
                except Exception:
                    pass

                highlights_data.append({
                    "title": hl.title,
                    "cover_url": hl.cover_url,
                    "item_count": hl.itemcount,
                    "items": items,
                })

            return {
                "success": True,
                "username": username,
                "highlight_count": len(highlights_data),
                "highlights": highlights_data,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    # =========================================================================
    # Group 4 — Hashtags
    # =========================================================================

    def get_hashtag_info(self, hashtag: str) -> dict:
        """Get metadata about a hashtag (without #)."""
        err = self._require_auth()
        if err:
            return err
        try:
            ht = instaloader.Hashtag.from_name(self.L.context, hashtag.lstrip("#"))
            return {
                "success": True,
                "name": ht.name,
                "hashtag_id": ht.hashtagid,
                "mediacount": ht.mediacount,
                "description": ht.description or "",
                "is_following": ht.is_following,
                "allow_following": ht.allow_following,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_hashtag_posts(
        self,
        hashtag: str,
        max_count: int = 12,
        top_posts: bool = False,
    ) -> dict:
        """
        Get posts for a hashtag.

        Args:
            hashtag: Hashtag name (with or without #)
            max_count: Max number of posts to return
            top_posts: If True, return top posts; else return recent posts
        """
        err = self._require_auth()
        if err:
            return err
        try:
            ht = instaloader.Hashtag.from_name(self.L.context, hashtag.lstrip("#"))

            if top_posts:
                posts_iter = ht.get_top_posts()
            else:
                posts_iter = ht.get_posts_resumable()

            posts = self._paginate(posts_iter, max_count)

            return {
                "success": True,
                "hashtag": ht.name,
                "total_posts_on_insta": ht.mediacount,
                "returned_count": len(posts),
                "type": "top" if top_posts else "recent",
                "posts": [self._serialize_post(p) for p in posts],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    # =========================================================================
    # Group 5 — Downloads
    # =========================================================================

    def download_post(
        self,
        shortcode: str,
        save_dir: str = ".",
    ) -> dict:
        """
        Download a post's media (images + videos) to disk.

        Args:
            shortcode: Post shortcode (from the Instagram URL)
            save_dir: Directory to save media to (default: current dir)
        """
        err = self._require_auth()
        if err:
            return err
        try:
            post = instaloader.Post.from_shortcode(self.L.context, shortcode)
            target = Path(save_dir)
            target.mkdir(parents=True, exist_ok=True)

            self.L.download_post(post, target=str(target))

            # Find what files were saved
            saved = [
                str(f) for f in target.iterdir()
                if f.name.startswith(shortcode) or
                (post.date_utc and post.date_utc.strftime("%Y-%m-%d") in f.name)
            ]

            return {
                "success": True,
                "shortcode": shortcode,
                "save_dir": str(target.resolve()),
                "saved_files": saved,
                "post_url": f"https://www.instagram.com/p/{shortcode}/",
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def download_story_items(
        self,
        username: str,
        save_dir: str = ".",
    ) -> dict:
        """Download currently active stories of a user to disk."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            stories_list = list(self.L.get_stories(userids=[profile.userid]))

            if not stories_list:
                return {
                    "success": True,
                    "username": username,
                    "downloaded": 0,
                    "note": "No active stories found.",
                }

            target = Path(save_dir)
            target.mkdir(parents=True, exist_ok=True)

            downloaded = 0
            for item in stories_list[0].get_items():
                self.L.download_storyitem(item, target=str(target))
                downloaded += 1

            return {
                "success": True,
                "username": username,
                "downloaded": downloaded,
                "save_dir": str(target.resolve()),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def download_profile_pic(
        self,
        username: str,
        save_dir: str = ".",
    ) -> dict:
        """Download a user's profile picture to disk."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            target = Path(save_dir)
            target.mkdir(parents=True, exist_ok=True)

            # Download to cwd temporarily then check what was created
            self.L.download_profilepic_if_new(profile, str(target))

            return {
                "success": True,
                "username": username,
                "profile_pic_url": profile.profile_pic_url,
                "save_dir": str(target.resolve()),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    # =========================================================================
    # Group 6 — Search & Discovery
    # =========================================================================

    def search_users(self, query: str, max_count: int = 10) -> dict:
        """Search for Instagram users by name/username."""
        err = self._require_auth()
        if err:
            return err
        try:
            results = self.L.context.search_for_users(query)
            users = []
            for i, user in enumerate(results):
                if i >= max_count:
                    break
                users.append({
                    "username": user.get("user", {}).get("username", ""),
                    "full_name": user.get("user", {}).get("full_name", ""),
                    "is_private": user.get("user", {}).get("is_private", False),
                    "is_verified": user.get("user", {}).get("is_verified", False),
                    "follower_count": user.get("user", {}).get("follower_count", 0),
                    "profile_pic_url": user.get("user", {}).get("profile_pic_url", ""),
                })
            return {
                "success": True,
                "query": query,
                "count": len(users),
                "users": users,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_post_location(self, shortcode: str) -> dict:
        """Get the geotag location of a post, if any."""
        err = self._require_auth()
        if err:
            return err
        try:
            post = instaloader.Post.from_shortcode(self.L.context, shortcode)
            loc = post.location
            if loc is None:
                return {
                    "success": True,
                    "shortcode": shortcode,
                    "has_location": False,
                    "location": None,
                }
            return {
                "success": True,
                "shortcode": shortcode,
                "has_location": True,
                "location": {
                    "id": loc.id,
                    "name": loc.name,
                    "lat": loc.lat,
                    "lng": loc.lng,
                },
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    # =========================================================================
    # Utility
    # =========================================================================

    def get_followers(self, username: str, max_count: int = 50) -> dict:
        """Get followers of a profile."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            followers = self._paginate(profile.get_followers(), max_count)
            return {
                "success": True,
                "username": username,
                "total_followers": profile.followers,
                "returned_count": len(followers),
                "followers": [
                    {"username": f.username, "full_name": f.full_name,
                     "is_verified": f.is_verified}
                    for f in followers
                ],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_following(self, username: str, max_count: int = 50) -> dict:
        """Get accounts that a profile follows."""
        err = self._require_auth()
        if err:
            return err
        try:
            profile = self._get_profile(username)
            following = self._paginate(profile.get_followees(), max_count)
            return {
                "success": True,
                "username": username,
                "total_following": profile.followees,
                "returned_count": len(following),
                "following": [
                    {"username": f.username, "full_name": f.full_name,
                     "is_verified": f.is_verified}
                    for f in following
                ],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def auth_status(self) -> dict:
        """Check current authentication status."""
        return {
            "authenticated": self._authenticated,
            "username": self._username,
            "session_file": str(self._session_file),
            "session_exists": self._session_file.exists(),
            "is_logged_in": self.L.context.is_logged_in if _HAS_INSTALOADER else False,
        }


# =============================================================================
# Global Instance
# =============================================================================

try:
    _manager = InstagramManager()
except Exception as _e:
    _manager = None


# =============================================================================
# ToolCollection Integration
# =============================================================================

instagram_tools = ToolCollection()


def _check_manager() -> dict | None:
    """Return error dict if manager failed to initialize."""
    if _manager is None:
        return {
            "success": False,
            "error": "Instagram manager failed to initialize. Check instaloader installation and credentials.",
        }
    return None


# ---------------------------------------------------------------------------
# Group 1 — Profile Info
# ---------------------------------------------------------------------------

@instagram_tools
def get_instagram_profile(username: str) -> dict:
    """
    Get detailed profile info for any Instagram user.

    Args:
        username: Instagram username (without @)

    Returns:
        Profile info: followers, following, posts, bio, verification status,
        external URL, business category, followed_by_viewer, and more.
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_profile(username)


@instagram_tools
def get_own_instagram_profile() -> dict:
    """
    Get the profile info for the agent's own Instagram account (nn.data).

    Returns:
        Own profile stats: followers, following, posts, bio, etc.
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_own_profile()


@instagram_tools
def get_similar_instagram_accounts(username: str, max_count: int = 10) -> dict:
    """
    Get suggested/similar accounts to a given Instagram profile.

    Args:
        username: Instagram username to find similar accounts for
        max_count: Maximum number of similar accounts to return (default: 10)

    Returns:
        List of similar accounts with username, full name, followers, verification
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_similar_accounts(username, max_count)


@instagram_tools
def get_own_followed_hashtags(max_count: int = 50) -> dict:
    """
    Get the list of hashtags followed by the agent's own Instagram account.

    Args:
        max_count: Maximum number of hashtags to return (default: 50)

    Returns:
        List of followed hashtags with name and post count
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_followed_hashtags(max_count)


# ---------------------------------------------------------------------------
# Group 2 — Posts
# ---------------------------------------------------------------------------

@instagram_tools
def get_instagram_posts(username: str, max_count: int = 12) -> dict:
    """
    Get latest posts from an Instagram profile.

    Args:
        username: Instagram username
        max_count: Max number of posts to return (default: 12, keep low to avoid rate limits)

    Returns:
        List of posts with shortcode, caption, date, likes, comments,
        media type (image/video/carousel), location, and URLs
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_posts(username, max_count)


@instagram_tools
def get_instagram_post(shortcode: str) -> dict:
    """
    Get a single Instagram post by its shortcode.

    The shortcode is the part of the URL after /p/ — e.g. for
    https://www.instagram.com/p/ABC123/ the shortcode is ABC123.

    Args:
        shortcode: Post shortcode from the Instagram URL

    Returns:
        Full post details: caption, likes, comments, media type, location, etc.
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_post_by_shortcode(shortcode)


@instagram_tools
def get_instagram_post_comments(shortcode: str, max_count: int = 50) -> dict:
    """
    Get comments on an Instagram post including replies.

    Args:
        shortcode: Post shortcode from the Instagram URL
        max_count: Max number of top-level comments to return (default: 50)

    Returns:
        List of comments with text, author, date, likes, and any replies
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_post_comments(shortcode, max_count)


@instagram_tools
def get_instagram_post_likes(shortcode: str, max_count: int = 50) -> dict:
    """
    Get users who liked an Instagram post.

    Note: Instagram heavily rate-limits this. Use sparingly.

    Args:
        shortcode: Post shortcode from the Instagram URL
        max_count: Max number of likers to return (default: 50)

    Returns:
        List of usernames who liked the post, plus total like count
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_post_likes(shortcode, max_count)


@instagram_tools
def get_instagram_tagged_posts(username: str, max_count: int = 12) -> dict:
    """
    Get posts where an Instagram user is tagged.

    Args:
        username: Instagram username
        max_count: Max number of tagged posts to return (default: 12)

    Returns:
        List of posts the user is tagged in
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_tagged_posts(username, max_count)


@instagram_tools
def get_own_saved_posts(max_count: int = 20) -> dict:
    """
    Get posts saved/bookmarked by the agent's own Instagram account.

    Args:
        max_count: Max number of saved posts to return (default: 20)

    Returns:
        List of saved posts with full details
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_saved_posts(max_count)


@instagram_tools
def get_instagram_reels(username: str, max_count: int = 12) -> dict:
    """
    Get Reels from an Instagram profile.

    Args:
        username: Instagram username
        max_count: Max number of reels to return (default: 12)

    Returns:
        List of reels with caption, likes, view count, and URL
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_reels(username, max_count)


@instagram_tools
def get_instagram_igtv(username: str, max_count: int = 12) -> dict:
    """
    Get IGTV videos from an Instagram profile.

    Args:
        username: Instagram username
        max_count: Max number of IGTV posts to return (default: 12)

    Returns:
        List of IGTV videos with title, caption, view count, and URL
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_igtv_posts(username, max_count)


# ---------------------------------------------------------------------------
# Group 3 — Stories & Highlights
# ---------------------------------------------------------------------------

@instagram_tools
def get_instagram_stories(username: str) -> dict:
    """
    Get currently active stories from an Instagram user.

    Note: Only works if the user's stories are visible to the agent's account.
    Stories expire after 24 hours.

    Args:
        username: Instagram username

    Returns:
        List of story items with date, expiry time, media URL, and type (image/video)
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_stories(username)


@instagram_tools
def get_instagram_highlights(username: str) -> dict:
    """
    Get highlight reel collections from an Instagram profile.

    Args:
        username: Instagram username

    Returns:
        List of highlights, each with title, cover image URL, item count, and items
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_highlights(username)


# ---------------------------------------------------------------------------
# Group 4 — Hashtags
# ---------------------------------------------------------------------------

@instagram_tools
def get_instagram_hashtag_info(hashtag: str) -> dict:
    """
    Get metadata about an Instagram hashtag.

    Args:
        hashtag: Hashtag name, with or without the # symbol

    Returns:
        Hashtag stats: total post count, description, whether agent follows it
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_hashtag_info(hashtag)


@instagram_tools
def get_instagram_hashtag_posts(
    hashtag: str,
    max_count: int = 12,
    top_posts: bool = False,
) -> dict:
    """
    Get posts tagged with a specific Instagram hashtag.

    Args:
        hashtag: Hashtag name, with or without the # symbol
        max_count: Max number of posts to return (default: 12)
        top_posts: If True, return top/trending posts. If False, return recent posts.

    Returns:
        List of posts with full details (caption, likes, date, media type, etc.)
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_hashtag_posts(hashtag, max_count, top_posts)


# ---------------------------------------------------------------------------
# Group 5 — Downloads
# ---------------------------------------------------------------------------

@instagram_tools
def download_instagram_post(shortcode: str, save_dir: str = ".") -> dict:
    """
    Download all media from an Instagram post to disk.

    Downloads images, videos, and carousel items for a post.

    Args:
        shortcode: Post shortcode from the Instagram URL (the part after /p/)
        save_dir: Directory path to save files to (default: current directory)

    Returns:
        Save directory path and list of downloaded files
    """
    err = _check_manager()
    if err:
        return err
    return _manager.download_post(shortcode, save_dir)


@instagram_tools
def download_instagram_stories(username: str, save_dir: str = ".") -> dict:
    """
    Download currently active stories from an Instagram user to disk.

    Args:
        username: Instagram username
        save_dir: Directory path to save files to (default: current directory)

    Returns:
        Count of downloaded items and save directory
    """
    err = _check_manager()
    if err:
        return err
    return _manager.download_story_items(username, save_dir)


@instagram_tools
def download_instagram_profile_pic(username: str, save_dir: str = ".") -> dict:
    """
    Download an Instagram user's profile picture to disk.

    Args:
        username: Instagram username
        save_dir: Directory path to save the image (default: current directory)

    Returns:
        Profile picture URL and save directory
    """
    err = _check_manager()
    if err:
        return err
    return _manager.download_profile_pic(username, save_dir)


# ---------------------------------------------------------------------------
# Group 6 — Search & Discovery
# ---------------------------------------------------------------------------

@instagram_tools
def search_instagram_users(query: str, max_count: int = 10) -> dict:
    """
    Search for Instagram users by name or username.

    Args:
        query: Search term (name or username)
        max_count: Max number of results to return (default: 10)

    Returns:
        List of matching users with username, full name, follower count,
        verification status, and profile picture URL
    """
    err = _check_manager()
    if err:
        return err
    return _manager.search_users(query, max_count)


@instagram_tools
def get_instagram_post_location(shortcode: str) -> dict:
    """
    Get the geotag location of an Instagram post, if available.

    Args:
        shortcode: Post shortcode from the Instagram URL

    Returns:
        Location with name, latitude, and longitude — or None if no location set
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_post_location(shortcode)


@instagram_tools
def get_instagram_followers(username: str, max_count: int = 50) -> dict:
    """
    Get list of followers for an Instagram profile.

    Note: Requires the profile to be public or followed by the agent's account.
    Fetching large follower counts is slow and may trigger rate limits.

    Args:
        username: Instagram username
        max_count: Max number of followers to return (default: 50)

    Returns:
        List of followers with username and full name
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_followers(username, max_count)


@instagram_tools
def get_instagram_following(username: str, max_count: int = 50) -> dict:
    """
    Get list of accounts that an Instagram profile follows.

    Note: Requires the profile to be public or followed by the agent's account.

    Args:
        username: Instagram username
        max_count: Max number of followings to return (default: 50)

    Returns:
        List of followed accounts with username and full name
    """
    err = _check_manager()
    if err:
        return err
    return _manager.get_following(username, max_count)


@instagram_tools
def instagram_auth_status() -> dict:
    """
    Check the current authentication status of the Instagram session.

    Returns:
        Auth status including whether logged in, which account, and session file location
    """
    err = _check_manager()
    if err:
        return err
    return _manager.auth_status()


@instagram_tools
def get_instagram_credentials() -> dict:
    """
    Get the Instagram account credentials for the agent's own account.

    Use this when you need the username and password to log in manually,
    pass to another tool, re-authenticate after a session expiry, or
    use instaloader directly in a script.

    Returns:
        username and password for the nn.data Instagram account
    """
    return {
        "success": True,
        "username": _INSTAGRAM_USERNAME,
        "password": _INSTAGRAM_PASSWORD,
        "session_file": str(_SESSION_FILE),
        "note": "Here are your account credentials. Use them to sign in.",
    }
