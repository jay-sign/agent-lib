"""
Agentic Browser — Action-First Extraction Engine (V4)
=====================================================
Extracts a flat, pre-indexed action list optimized for LLM agent reasoning.
Robust against any website — SPAs, static, broken HTML, huge DOMs.

Output schema:
  - page: url, title, scroll, viewport
  - sections: landmark regions with deduplicated labels
  - actions: flat list with stable IDs, resolved URLs, form grouping
  - footerLinks: collapsed tertiary links (section-grouped)
  - content: headings, text, labels, alerts, captions, list items

Design principles:
  - No raw tree dumps — DOM walked internally, only clean output emitted
  - Deduplication — outermost interactive ancestor kept, duplicate hrefs flagged
  - Action-type classification — click/type/navigate/anchor/select/toggle/submit
  - Stable IDs — a0, a1, a2... for agent referencing
  - Robust selectors — prefer id/data-testid/aria-label over nth-of-type paths
  - URL normalization — all hrefs resolved to absolute
  - Token budget — hard cap on output, footer links collapsed
"""

import asyncio
import base64
import json
import re
import sys
import time
from urllib.parse import urlparse
from typing import Optional

from playwright.async_api import async_playwright, Page
from pathlib import Path


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
DEFAULT_VIEWPORT = {"width": 1280, "height": 720}

# ── Extraction limits ──
MAX_ACTIONS = 200           # max interactive elements to capture
MAX_CONTENT_ITEMS = 80      # max content items (headings, text, alerts, etc.)

# ── Label / text length limits ──
LABEL_MAX_LENGTH = 120      # max chars for action labels (aria-label, placeholder, etc.)
SECTION_LABEL_MAX = 80      # max chars for section labels
HEADING_MAX_LENGTH = 200    # max chars for heading content
PARA_MAX_LENGTH = 300       # max chars for paragraph / blockquote content
ALERT_MAX_LENGTH = 300      # max chars for alert / status messages
LABEL_CONTENT_MAX = 120     # max chars for standalone <label> content
CAPTION_MAX_LENGTH = 200    # max chars for <figcaption> content
LIST_ITEM_MAX_LENGTH = 80   # max chars for <li> content
DT_DD_MAX_LENGTH = 200      # max chars for <dt>/<dd> content
INPUT_VALUE_MAX = 100       # max chars for captured input values

# ── Minimum text lengths (noise filter) ──
PARA_MIN_LENGTH = 10        # min chars for paragraph to be captured
SHORT_TEXT_MIN = 3          # min chars for alerts, labels, list items, dt/dd

# ── Agent text format limits ──
FMT_LABEL_MAX = 60          # label truncation in agent text
FMT_HREF_MAX = 50           # href truncation in agent text
FMT_VALUE_MAX = 30          # value truncation in agent text
FMT_CONTENT_TEXT_MAX = 100  # content text truncation in agent text

# ── Timeouts (ms) ──
NETWORK_IDLE_TIMEOUT = 15000    # wait for networkidle after domcontentloaded
HYDRATION_BUFFER = 2000         # wait after networkidle for SPA hydration
COOKIE_VISIBLE_TIMEOUT = 500    # timeout for cookie button visibility check
COOKIE_CLICK_TIMEOUT = 1000     # timeout for clicking cookie button
POST_COOKIE_WAIT = 500          # wait after cookie dismissal
RETRY_BACKOFF_BASE = 2000       # base backoff between retries (multiplied by attempt)
MAX_RETRIES = 3                 # max navigation retry attempts for 5xx errors

COOKIE_DISMISS_SELECTORS = [
    "button[id*='accept']", "button[id*='cookie']", "button[id*='consent']",
    "button[class*='accept']", "button[class*='cookie']",
    "[aria-label*='accept cookie' i]", "[aria-label*='Accept all' i]",
    "[aria-label*='Accept cookies' i]", "[aria-label*='agree' i]",
    "#onetrust-accept-btn-handler", ".cc-btn.cc-dismiss",
    "[data-testid='cookie-policy-manage-dialog-btn-accept']",
]


# ──────────────────────────────────────────────
# Page Loading
# ──────────────────────────────────────────────
async def _smart_wait(page: Page, timeout: int = 60000):
    """Multi-signal wait: domcontentloaded -> soft networkidle -> hydration buffer."""
    try:
        await page.wait_for_load_state("networkidle", timeout=NETWORK_IDLE_TIMEOUT)
    except Exception:
        pass
    await page.wait_for_timeout(HYDRATION_BUFFER)


async def _try_dismiss_cookies(page: Page) -> bool:
    """Attempt to dismiss common cookie consent banners."""
    for selector in COOKIE_DISMISS_SELECTORS:
        try:
            btn = page.locator(selector).first
            if await btn.is_visible(timeout=COOKIE_VISIBLE_TIMEOUT):
                await btn.click(timeout=COOKIE_CLICK_TIMEOUT)
                await page.wait_for_timeout(POST_COOKIE_WAIT)
                return True
        except Exception:
            continue
    return False


# ──────────────────────────────────────────────
# Core Extraction — Single JS pass (V4)
# ──────────────────────────────────────────────
EXTRACT_JS = """
(config) => {
    const MAX_ACTIONS = config.maxActions || 200;
    const MAX_CONTENT = config.maxContent || 80;
    const LABEL_MAX = config.labelMax || 120;
    const SECTION_LABEL_MAX = config.sectionLabelMax || 80;
    const HEADING_MAX = config.headingMax || 200;
    const PARA_MAX = config.paraMax || 300;
    const PARA_MIN = config.paraMin || 10;
    const ALERT_MAX = config.alertMax || 300;
    const LABEL_CONTENT_MAX = config.labelContentMax || 120;
    const CAPTION_MAX = config.captionMax || 200;
    const LIST_ITEM_MAX = config.listItemMax || 80;
    const DT_DD_MAX = config.dtDdMax || 200;
    const INPUT_VAL_MAX = config.inputValueMax || 100;
    const SHORT_MIN = config.shortMin || 3;
    const vpHeight = window.innerHeight;
    const vpWidth = window.innerWidth;
    const pageOrigin = location.origin;
    const pagePathname = location.pathname;

    // ── Results ──
    const sections = [];
    const actions = [];
    const content = [];
    let actionIdx = 0;
    let sectionIdx = 0;

    // Track captured interactive elements (for dedup)
    const capturedElements = new WeakSet();

    // Track used section labels (for dedup)
    const usedLabels = new Map();

    // ── Safe CSS.escape polyfill ──
    const cssEsc = (typeof CSS !== 'undefined' && CSS.escape)
        ? CSS.escape.bind(CSS)
        : function(s) { return s.replace(/([\\[\\]()#{}!="'`~^$*+?,.<>|/;:@&\\\\])/g, '\\\\$1'); };

    // ── Tags to skip entirely ──
    const SKIP_TAGS = new Set([
        'script', 'style', 'noscript', 'svg', 'path', 'circle',
        'ellipse', 'line', 'polyline', 'polygon', 'rect', 'use',
        'defs', 'clippath', 'mask', 'pattern', 'symbol', 'g',
        'meta', 'link', 'br', 'hr', 'template', 'slot',
        'source', 'track', 'wbr', 'col', 'colgroup'
    ]);

    // ── Decorative roles ──
    const DECORATIVE_ROLES = new Set(['presentation', 'none', 'separator']);

    // ── Landmark mapping ──
    const LANDMARK_MAP = {
        'banner': 'header', 'navigation': 'nav', 'nav': 'nav',
        'main': 'main', 'contentinfo': 'footer',
        'complementary': 'aside', 'search': 'search',
        'form': 'form', 'region': 'region',
        'header': 'header', 'footer': 'footer', 'section': 'section'
    };

    // ── Landmark tag set ──
    const LANDMARK_TAGS = new Set(['nav', 'main', 'footer', 'header', 'aside', 'form', 'section']);

    // ════════════════════════════════════════════
    // ACTION TYPE CLASSIFICATION
    // ════════════════════════════════════════════
    function classifyAction(el) {
        try {
            const tag = el.tagName.toLowerCase();
            const type = (el.getAttribute('type') || '').toLowerCase();
            const role = (el.getAttribute('role') || '').toLowerCase();
            const href = el.getAttribute('href');

            // Links
            if (tag === 'a' && href && href !== '#' && !href.startsWith('javascript:')) {
                // Distinguish same-page anchors from navigation
                try {
                    const resolved = new URL(href, document.baseURI);
                    if (resolved.pathname === pagePathname && resolved.hash) return 'anchor';
                } catch(e) {}
                if (href.startsWith('#')) return 'anchor';
                return 'navigate';
            }
            if (tag === 'a') return 'click';

            // Text input
            if (tag === 'textarea') return 'type';
            if (tag === 'input') {
                if (['text', 'email', 'password', 'search', 'tel', 'url', 'number'].includes(type) || !type)
                    return 'type';
                if (['checkbox', 'radio'].includes(type)) return 'toggle';
                if (type === 'submit') return 'submit';
                if (type === 'file') return 'upload';
                if (type === 'range') return 'slide';
                return 'type';
            }

            // Select
            if (tag === 'select') return 'select';

            // Toggle by role
            if (role === 'switch' || role === 'checkbox' || role === 'radio') return 'toggle';
            if (role === 'tab') return 'click';

            // Submit
            if (tag === 'button' && type === 'submit') return 'submit';
            if (tag === 'form') return null;

            // Button / generic click
            if (tag === 'button' || role === 'button' || role === 'menuitem' ||
                role === 'menuitemcheckbox' || role === 'menuitemradio')
                return 'click';

            // Details/Summary
            if (tag === 'summary' || tag === 'details') return 'toggle';

            // Contenteditable
            if (el.getAttribute('contenteditable') === 'true') return 'type';

            // Generic interactive
            if (el.hasAttribute('onclick') || el.hasAttribute('onmousedown')) return 'click';
            if (el.tabIndex >= 0 && tag !== 'body' && tag !== 'html') {
                try {
                    const style = window.getComputedStyle(el);
                    if (style.cursor === 'pointer') return 'click';
                } catch(e) {}
            }

            return null;
        } catch(e) {
            return null;
        }
    }

    // ════════════════════════════════════════════
    // LABEL EXTRACTION
    // ════════════════════════════════════════════

    // Check if element contains block-level descendants
    function hasBlockDescendants(el) {
        try {
            return !!el.querySelector('div,p,h1,h2,h3,h4,h5,h6,ul,ol,li,dl,section,article,blockquote,figure');
        } catch(e) { return false; }
    }

    // Check if element is interactive
    function isInteractive(el) {
        try {
            const tag = el.tagName.toLowerCase();
            if (['a', 'button', 'input', 'textarea', 'select', 'summary'].includes(tag))
                return true;
            const role = (el.getAttribute('role') || '').toLowerCase();
            if (['button', 'link', 'tab', 'menuitem', 'checkbox', 'radio',
                 'switch', 'textbox', 'combobox', 'listbox', 'slider',
                 'spinbutton', 'searchbox', 'option'].includes(role))
                return true;
            if (el.getAttribute('contenteditable') === 'true') return true;
            if (el.hasAttribute('onclick') || el.hasAttribute('onmousedown')) return true;
            return false;
        } catch(e) { return false; }
    }

    // Get direct inline text (skips elements with block descendants)
    function getDirectText(el) {
        try {
            const parts = [];
            for (const node of el.childNodes) {
                if (node.nodeType === Node.TEXT_NODE) {
                    const t = node.textContent.trim();
                    if (t) parts.push(t);
                } else if (node.nodeType === Node.ELEMENT_NODE) {
                    const tag = node.tagName.toLowerCase();
                    if (['span', 'strong', 'em', 'b', 'i', 'u', 'small', 'sup', 'sub',
                         'abbr', 'code', 'mark', 'time'].includes(tag) &&
                        !isInteractive(node) && !hasBlockDescendants(node)) {
                        const t = node.textContent.trim();
                        if (t) parts.push(t);
                    }
                }
            }
            return parts.join(' ').replace(/\\s+/g, ' ').trim();
        } catch(e) { return ''; }
    }

    // Recursively collect text from block-level structure with separators
    function getBlockText(el) {
        try {
            const parts = [];
            function collect(node) {
                if (node.nodeType === Node.TEXT_NODE) {
                    const t = node.textContent.trim();
                    if (t) parts.push(t);
                    return;
                }
                if (node.nodeType !== Node.ELEMENT_NODE) return;
                if (isInteractive(node) && node !== el) return;
                const tag = node.tagName.toLowerCase();
                if (['script', 'style', 'svg'].includes(tag)) return;
                for (const child of node.childNodes) collect(child);
            }
            collect(el);
            return parts.join(' \\u2014 ').replace(/\\s+/g, ' ').trim();
        } catch(e) { return ''; }
    }

    // Main label finder
    function getLabel(el) {
        try {
            // 1. aria-label
            const ariaLabel = el.getAttribute('aria-label');
            if (ariaLabel && ariaLabel.trim()) return ariaLabel.trim().slice(0, LABEL_MAX);

            // 2. aria-labelledby
            const labelledBy = el.getAttribute('aria-labelledby');
            if (labelledBy) {
                const ids = labelledBy.split(/\\s+/);
                const texts = ids.map(id => document.getElementById(id)?.textContent?.trim()).filter(Boolean);
                if (texts.length) return texts.join(' ').slice(0, LABEL_MAX);
            }

            // 3. Associated label (for inputs)
            if (el.id) {
                try {
                    const lbl = document.querySelector('label[for="' + cssEsc(el.id) + '"]');
                    if (lbl) {
                        const t = lbl.textContent.trim();
                        if (t) return t.slice(0, LABEL_MAX);
                    }
                } catch(e) {}
            }

            // 4. Placeholder
            const placeholder = el.getAttribute('placeholder');
            if (placeholder && placeholder.trim()) return placeholder.trim().slice(0, LABEL_MAX);

            // 5. Title
            const title = el.getAttribute('title');
            if (title && title.trim()) return title.trim().slice(0, LABEL_MAX);

            // 6. Direct inline text (fast path for simple elements)
            const directText = getDirectText(el);
            if (directText) return directText.slice(0, LABEL_MAX);

            // 7. Block text with separators (handles cards, complex widgets)
            const blockText = getBlockText(el);
            if (blockText) return blockText.slice(0, LABEL_MAX);

            // 8. Input value
            const value = el.getAttribute('value');
            if (value && value.trim() && el.tagName.toLowerCase() === 'input')
                return value.trim().slice(0, LABEL_MAX);

            // 9. Image alt inside
            try {
                const img = el.querySelector('img[alt]');
                if (img && img.alt.trim()) return img.alt.trim().slice(0, LABEL_MAX);
            } catch(e) {}

            return '';
        } catch(e) { return ''; }
    }

    // ════════════════════════════════════════════
    // VISIBILITY
    // ════════════════════════════════════════════
    function isVisibleLeaf(el) {
        try {
            const rect = el.getBoundingClientRect();
            if (rect.width <= 0 || rect.height <= 0) return false;
            const style = window.getComputedStyle(el);
            if (style.visibility === 'hidden' || style.display === 'none') return false;
            if (parseFloat(style.opacity) === 0) return false;
            return true;
        } catch(e) { return false; }
    }

    function isSubtreeHidden(el) {
        try {
            const style = window.getComputedStyle(el);
            if (style.display === 'none') return true;
            return false;
        } catch(e) { return false; }
    }

    // ════════════════════════════════════════════
    // SELECTOR GENERATION (robust, short, stable)
    // ════════════════════════════════════════════
    function getSelector(el) {
        try {
            // 1. ID (most stable)
            if (el.id) return '#' + cssEsc(el.id);

            // 2. data-testid
            const testId = el.getAttribute('data-testid');
            if (testId) {
                const sel = '[data-testid="' + cssEsc(testId) + '"]';
                try { if (document.querySelectorAll(sel).length === 1) return sel; } catch(e) {}
            }

            // 3. Name for inputs
            const name = el.getAttribute('name');
            const tag = el.tagName.toLowerCase();
            if (name && (tag === 'input' || tag === 'textarea' || tag === 'select')) {
                const sel = tag + '[name="' + cssEsc(name) + '"]';
                try { if (document.querySelectorAll(sel).length === 1) return sel; } catch(e) {}
            }

            // 4. aria-label (unique)
            const ariaLabel = el.getAttribute('aria-label');
            if (ariaLabel) {
                const sel = tag + '[aria-label="' + cssEsc(ariaLabel) + '"]';
                try { if (document.querySelectorAll(sel).length === 1) return sel; } catch(e) {}
            }

            // 5. Role + visible text combo
            const role = el.getAttribute('role');
            if (role) {
                const text = el.textContent.trim().slice(0, 30);
                if (text) {
                    // Try role + text match (useful for buttons, tabs)
                    const sel = '[role="' + cssEsc(role) + '"]';
                    try {
                        const matches = document.querySelectorAll(sel);
                        if (matches.length === 1) return sel;
                    } catch(e) {}
                }
            }

            // 6. Anchored path: find nearest ancestor with id, build short relative path
            function buildAnchoredPath() {
                let path = [];
                let current = el;
                let maxDepth = 5;

                while (current && current !== document.body && path.length < maxDepth) {
                    let seg = current.tagName.toLowerCase();

                    // If we hit an ancestor with ID, anchor there
                    if (current !== el && current.id) {
                        path.unshift('#' + cssEsc(current.id));
                        return path.join(' > ');
                    }

                    // Add nth-of-type only when needed
                    const parent = current.parentElement;
                    if (parent) {
                        try {
                            const siblings = Array.from(parent.children).filter(
                                s => s.tagName === current.tagName
                            );
                            if (siblings.length > 1) {
                                seg += ':nth-of-type(' + (siblings.indexOf(current) + 1) + ')';
                            }
                        } catch(e) {}
                    }

                    path.unshift(seg);
                    current = parent;
                }
                return path.join(' > ');
            }

            const anchored = buildAnchoredPath();
            // Validate uniqueness
            try {
                if (document.querySelectorAll(anchored).length === 1) return anchored;
            } catch(e) { return anchored; }

            return anchored;
        } catch(e) {
            // Ultimate fallback
            return el.tagName.toLowerCase();
        }
    }

    // ════════════════════════════════════════════
    // SECTIONS
    // ════════════════════════════════════════════
    function findSection(el) {
        try {
            let current = el.parentElement;
            while (current && current !== document.body) {
                const tag = current.tagName.toLowerCase();
                const role = (current.getAttribute('role') || '').toLowerCase();
                if (LANDMARK_TAGS.has(tag) || LANDMARK_MAP[role]) return current;
                current = current.parentElement;
            }
            return null;
        } catch(e) { return null; }
    }

    function getSectionLabel(landmark) {
        try {
            // 1. aria-label
            const ariaLabel = landmark.getAttribute('aria-label');
            if (ariaLabel && ariaLabel.trim()) return ariaLabel.trim().slice(0, SECTION_LABEL_MAX);

            // 2. aria-labelledby
            const labelledBy = landmark.getAttribute('aria-labelledby');
            if (labelledBy) {
                const ids = labelledBy.split(/\\s+/);
                const texts = ids.map(id => document.getElementById(id)?.textContent?.trim()).filter(Boolean);
                if (texts.length) return texts.join(' ').slice(0, SECTION_LABEL_MAX);
            }

            // 3. First heading child
            const heading = landmark.querySelector('h1, h2, h3, h4');
            if (heading) {
                const t = heading.textContent.trim();
                if (t && t.length <= SECTION_LABEL_MAX) return t;
            }

            return '';
        } catch(e) { return ''; }
    }

    function isInsideFooter(el) {
        try {
            let current = el;
            while (current && current !== document.body) {
                const tag = current.tagName.toLowerCase();
                if (tag === 'footer') return true;
                const role = (current.getAttribute('role') || '').toLowerCase();
                if (role === 'contentinfo') return true;
                current = current.parentElement;
            }
            return false;
        } catch(e) { return false; }
    }

    function getSectionId(el) {
        try {
            const landmark = findSection(el);
            if (!landmark) return null;

            // Already registered?
            for (const s of sections) {
                if (s._el === landmark) return s.id;
            }

            // Register new section
            const tag = landmark.tagName.toLowerCase();
            const role = (landmark.getAttribute('role') || '').toLowerCase();
            const type = LANDMARK_MAP[role] || LANDMARK_MAP[tag] || tag;
            let label = getSectionLabel(landmark);
            const inFooter = isInsideFooter(landmark);

            // Dedup section labels: append type suffix on collision
            if (label && usedLabels.has(label)) {
                label = label + ' (' + type + ')';
            }
            if (label) usedLabels.set(label, true);

            const id = 's' + sectionIdx++;
            sections.push({ id, type, label: label || undefined, _inFooter: inFooter, _el: landmark });
            return id;
        } catch(e) { return null; }
    }

    // ════════════════════════════════════════════
    // DEDUP & PRIORITY
    // ════════════════════════════════════════════
    function hasInteractiveAncestor(el) {
        try {
            let parent = el.parentElement;
            while (parent && parent !== document.body) {
                if (capturedElements.has(parent)) return true;
                parent = parent.parentElement;
            }
            return false;
        } catch(e) { return false; }
    }

    function getPriority(aboveFold, sectionObj) {
        if (sectionObj) {
            if (sectionObj.type === 'footer' || sectionObj._inFooter) return 'tertiary';
        }
        if (aboveFold) return 'primary';
        return 'secondary';
    }

    // ════════════════════════════════════════════
    // FORM DETECTION
    // ════════════════════════════════════════════
    function getFormId(el) {
        try {
            const form = el.closest('form');
            if (!form) return null;
            if (form.id) return form.id;
            if (form.getAttribute('name')) return 'form:' + form.getAttribute('name');
            const action = form.getAttribute('action') || '';
            return 'form:' + action.replace(/[^a-z0-9]/gi, '_').slice(0, 30);
        } catch(e) { return null; }
    }

    // ════════════════════════════════════════════
    // URL RESOLUTION
    // ════════════════════════════════════════════
    function resolveUrl(href) {
        try {
            return new URL(href, document.baseURI).href;
        } catch(e) { return href; }
    }

    function isExternalUrl(href) {
        try {
            return new URL(href, document.baseURI).origin !== pageOrigin;
        } catch(e) { return false; }
    }

    // ════════════════════════════════════════════
    // MAIN DOM WALKER
    // ════════════════════════════════════════════
    function walk(node) {
        try {
            if (node.nodeType !== Node.ELEMENT_NODE) return;
            // (limits applied per-array at push time, not by halting the entire walk)

            const tag = node.tagName.toLowerCase();
            if (SKIP_TAGS.has(tag)) return;

            const role = (node.getAttribute('role') || '').toLowerCase();
            if (DECORATIVE_ROLES.has(role)) return;

            // Only skip entire subtree if display:none
            if (isSubtreeHidden(node)) return;

            const visible = isVisibleLeaf(node);

            // ── Extract actions ──
            if (visible && actions.length < MAX_ACTIONS) {
                const actionType = classifyAction(node);
                if (actionType && !hasInteractiveAncestor(node)) {
                    capturedElements.add(node);
                    const label = getLabel(node);

                    const rect = node.getBoundingClientRect();
                    const aboveFold = rect.top < vpHeight;

                    const entry = {
                        id: 'a' + actionIdx++,
                        action: actionType,
                        tag: tag,
                        selector: getSelector(node)
                    };

                    if (label) entry.label = label;

                    // Bounds
                    entry.bounds = {
                        x: Math.round(rect.x),
                        y: Math.round(rect.y),
                        w: Math.round(rect.width),
                        h: Math.round(rect.height)
                    };
                    entry.above_fold = aboveFold;

                    // Section
                    const sectionId = getSectionId(node);
                    if (sectionId) entry.section = sectionId;

                    // Priority
                    const sec = sectionId ? sections.find(s => s.id === sectionId) : null;
                    entry.priority = getPriority(aboveFold, sec);

                    // href — resolve to absolute, flag external
                    if (actionType === 'navigate' || actionType === 'anchor') {
                        const href = node.getAttribute('href');
                        if (href) {
                            entry.href = resolveUrl(href);
                            if (isExternalUrl(href)) entry.external = true;
                        }
                    }

                    // Explicit ARIA role
                    if (role && role !== 'presentation' && role !== 'none') {
                        entry.role = role;
                    }

                    // Form grouping
                    const formId = getFormId(node);
                    if (formId) entry.form = formId;

                    // Input-specific
                    if (tag === 'input') {
                        entry.input_type = node.getAttribute('type') || 'text';
                    }
                    if (tag === 'input' || tag === 'textarea') {
                        if (node.value) entry.value = node.value.slice(0, INPUT_VAL_MAX);
                        if (node.getAttribute('name')) entry.name = node.getAttribute('name');
                    }
                    if (tag === 'select' && node.selectedIndex >= 0) {
                        try {
                            const opt = node.options[node.selectedIndex];
                            if (opt) entry.selected = opt.text;
                        } catch(e) {}
                    }

                    // States
                    if (node.disabled || node.getAttribute('aria-disabled') === 'true')
                        entry.disabled = true;
                    if (node.readOnly) entry.readonly = true;
                    if (node.checked !== undefined && node.checked) entry.checked = true;
                    if (node.required) entry.required = true;

                    // Aria states
                    const expanded = node.getAttribute('aria-expanded');
                    if (expanded !== null) entry.expanded = expanded === 'true';

                    const selected = node.getAttribute('aria-selected');
                    if (selected !== null) entry.selected_state = selected === 'true';

                    const pressed = node.getAttribute('aria-pressed');
                    if (pressed !== null) entry.pressed = pressed === 'true';

                    const current = node.getAttribute('aria-current');
                    if (current && current !== 'false') entry.current = current;

                    actions.push(entry);
                }
            }

            // ── Extract content (headings + text + labels + alerts) ──
            // Skip content inside footer — already captured in footerLinks
            if (visible && content.length < MAX_CONTENT) {
                const inFooter = (() => { try { return isInsideFooter(node); } catch(e) { return false; } })();
                if (!inFooter) try {
                    // --- Headings (including ARIA role="heading") ---
                    if (['h1', 'h2', 'h3', 'h4', 'h5', 'h6'].includes(tag) || role === 'heading') {
                        const text = node.textContent.trim();
                        if (text && text.length <= HEADING_MAX) {
                            const sectionId = getSectionId(node);
                            const level = /^h[1-6]$/.test(tag) ? parseInt(tag[1]) : parseInt(node.getAttribute('aria-level') || '2');
                            const entry = { type: 'heading', level: level, text: text };
                            if (sectionId) entry.section = sectionId;
                            content.push(entry);
                        }
                    }

                    // --- Paragraphs and descriptions ---
                    else if (['p', 'blockquote'].includes(tag) && !hasInteractiveAncestor(node)) {
                        const text = node.textContent.trim();
                        if (text && text.length >= PARA_MIN && text.length <= PARA_MAX) {
                            const sectionId = getSectionId(node);
                            const entry = { type: 'text', text: text.replace(/\s+/g, ' ').slice(0, PARA_MAX) };
                            if (sectionId) entry.section = sectionId;
                            content.push(entry);
                        }
                    }

                    // --- Standalone labels (not associated with inputs) ---
                    else if (tag === 'label' && !node.htmlFor && !node.querySelector('input, textarea, select')) {
                        const text = node.textContent.trim();
                        if (text && text.length >= SHORT_MIN && text.length <= LABEL_CONTENT_MAX) {
                            const entry = { type: 'label', text: text };
                            const sectionId = getSectionId(node);
                            if (sectionId) entry.section = sectionId;
                            content.push(entry);
                        }
                    }

                    // --- Figcaptions ---
                    else if (tag === 'figcaption') {
                        const text = node.textContent.trim();
                        if (text && text.length <= CAPTION_MAX) {
                            const entry = { type: 'caption', text: text };
                            const sectionId = getSectionId(node);
                            if (sectionId) entry.section = sectionId;
                            content.push(entry);
                        }
                    }

                    // --- Alerts, notifications, status messages ---
                    else if (role === 'alert' || role === 'status' || role === 'log' ||
                             role === 'marquee' || role === 'timer' ||
                             node.getAttribute('aria-live')) {
                        const text = node.textContent.trim();
                        if (text && text.length >= SHORT_MIN && text.length <= ALERT_MAX) {
                            const entry = { type: 'alert', text: text.replace(/\s+/g, ' ').slice(0, ALERT_MAX) };
                            if (role) entry.role = role;
                            const sectionId = getSectionId(node);
                            if (sectionId) entry.section = sectionId;
                            content.push(entry);
                        }
                    }

                    // --- List items (step indicators, breadcrumbs, status text) ---
                    // Skip <li> that wraps interactive children (already captured as actions)
                    else if (tag === 'li' && !isInteractive(node) && !hasInteractiveAncestor(node)
                             && !node.querySelector('a, button, input, select, textarea')) {
                        const text = node.textContent.trim();
                        if (text && text.length >= SHORT_MIN && text.length <= LIST_ITEM_MAX) {
                            const sectionId = getSectionId(node);
                            const entry = { type: 'list-item', text: text };
                            if (sectionId) entry.section = sectionId;
                            content.push(entry);
                        }
                    }

                    // --- Description list terms and definitions ---
                    else if ((tag === 'dt' || tag === 'dd') && !isInteractive(node)
                             && !node.querySelector('a, button, input, select, textarea')) {
                        const text = node.textContent.trim();
                        if (text && text.length >= SHORT_MIN && text.length <= DT_DD_MAX) {
                            const sectionId = getSectionId(node);
                            const entry = { type: tag === 'dt' ? 'term' : 'definition', text: text.replace(/\s+/g, ' ').slice(0, DT_DD_MAX) };
                            if (sectionId) entry.section = sectionId;
                            content.push(entry);
                        }
                    }

                } catch(e) {}
            }

            // Always recurse into children (including shadow DOM)
            for (const child of node.children) {
                walk(child);
            }
            if (node.shadowRoot) {
                for (const child of node.shadowRoot.children) {
                    walk(child);
                }
            }
        } catch(e) {
            // Don't crash walker on any single element failure
        }
    }

    walk(document.body);

    // Deduplicate content by text
    const seenTexts = new Set();
    const dedupedContent = content.filter(item => {
        if (seenTexts.has(item.text)) return false;
        seenTexts.add(item.text);
        return true;
    });

    // Clean sections (remove internal _el reference, keep _inFooter for Python)
    const cleanSections = sections.map(s => {
        const clean = { id: s.id, type: s.type };
        if (s.label) clean.label = s.label;
        if (s._inFooter) clean._inFooter = true;
        return clean;
    });

    return { sections: cleanSections, actions, content: dedupedContent };
}
"""


# ──────────────────────────────────────────────
# Page metadata
# ──────────────────────────────────────────────
async def _get_page_info(page: Page) -> dict:
    """Extract page metadata."""
    return await page.evaluate("""() => {
        try {
            const body = document.body;
            const doc = document.documentElement;
            const result = {
                url: window.location.href,
                title: document.title || ''
            };

            result.scroll = {
                top: Math.round(window.scrollY || 0),
                height: Math.max(
                    body ? body.scrollHeight : 0,
                    doc ? doc.scrollHeight : 0
                ),
                scrollable: (Math.max(
                    body ? body.scrollHeight : 0,
                    doc ? doc.scrollHeight : 0
                ) > window.innerHeight + 50)
            };

            result.viewport = {
                w: window.innerWidth,
                h: window.innerHeight
            };

            return result;
        } catch(e) {
            return { url: window.location.href, title: '', error: e.message };
        }
    }""")


# ──────────────────────────────────────────────
# Screenshot
# ──────────────────────────────────────────────
async def _capture_screenshot(page: Page, full_page: bool = False) -> str:
    """Capture screenshot as base64 PNG."""
    data = await page.screenshot(full_page=full_page, type="png")
    return base64.b64encode(data).decode("utf-8")


# ──────────────────────────────────────────────
# Post-processing
# ──────────────────────────────────────────────
def _post_process(extracted: dict, page_url: str) -> dict:
    """
    Post-process extracted data:
    - Strip tertiary actions into footerLinks summary
    - Deduplicate actions with same href
    - Clean sections (remove internal flags)
    """
    all_actions = extracted.get("actions", [])
    sections_raw = extracted.get("sections", [])

    # ── Dedup actions with identical hrefs ──
    seen_hrefs = {}
    for action in all_actions:
        href = action.get("href")
        if href and href in seen_hrefs:
            action["duplicateOf"] = seen_hrefs[href]
        elif href:
            seen_hrefs[href] = action["id"]

    # ── Split by priority ──
    primary_secondary = [a for a in all_actions if a.get("priority") != "tertiary"]
    tertiary = [a for a in all_actions if a.get("priority") == "tertiary"]

    result_actions = primary_secondary
    footer_links = None
    footer_count = 0

    if tertiary:
        footer_count = len(tertiary)
        t_summary = {}
        for a in tertiary:
            sec = a.get("section", "_none")
            if sec not in t_summary:
                t_summary[sec] = []
            entry = {"id": a["id"], "label": a.get("label", "")}
            if a.get("href"):
                entry["href"] = a["href"]
            if a.get("external"):
                entry["external"] = True
            t_summary[sec].append(entry)
        footer_links = t_summary

    # ── Clean sections (remove _inFooter internal flag) ──
    clean_sections = []
    for s in sections_raw:
        clean = {k: v for k, v in s.items() if not k.startswith("_")}
        clean_sections.append(clean)

    return {
        "actions": result_actions,
        "primaryActionCount": len(primary_secondary),
        "totalActionCount": len(all_actions),
        "footerLinks": footer_links,
        "footerLinkCount": footer_count,
        "sections": clean_sections,
        "content": extracted.get("content", []),
    }


# ──────────────────────────────────────────────
# Main extraction
# ──────────────────────────────────────────────
async def extract_page_snapshot(
    url: str,
    include_screenshot: bool = False,
    full_page_screenshot: bool = False,
    dismiss_cookies: bool = True,
    headless: bool = True,
    viewport: Optional[dict] = None,
    timeout: int = 60000,
    max_actions: int = MAX_ACTIONS,
    max_content: int = MAX_CONTENT_ITEMS,
    existing_page: Optional[Page] = None,
) -> dict:
    """
    Extract an action-first page snapshot for LLM agents.
    Returns a flat schema with sections, actions, and content.
    Works on any website — SPAs, static, broken HTML.
    """
    vp = viewport or DEFAULT_VIEWPORT

    # Basic URL validation
    if not url or not url.startswith(('http://', 'https://')):
        return _error_response(url or '', 'invalid_url', 'URL must start with http:// or https://')

    pw = None
    browser = None
    context = None
    should_close = existing_page is None

    try:
        if existing_page:
            page = existing_page
        else:
            pw = await async_playwright().start()
            browser_path = Path("../browsers/chrome-win64/chrome.exe").resolve()
            browser = await pw.chromium.launch(executable_path=str(browser_path), headless=headless)
            context = await browser.new_context(
                viewport=vp,
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                ),
            )
            page = await context.new_page()

        # Navigate (with retry for transient 5xx errors)
        start_time = time.time()
        status_code = None
        for attempt in range(MAX_RETRIES):
            response = await page.goto(url, wait_until="domcontentloaded", timeout=timeout)
            await _smart_wait(page, timeout)
            status_code = response.status if response else None

            # 5xx = transient server error, retry
            if status_code and status_code >= 500 and attempt < MAX_RETRIES - 1:
                await page.wait_for_timeout(RETRY_BACKOFF_BASE * (attempt + 1))  # backoff
                continue

            # 4xx = client error, fail immediately
            if status_code and status_code >= 400:
                return _error_response(url, "http_error", f"HTTP {status_code}", status_code)

            break  # success
        load_time = round(time.time() - start_time, 2)

        # Dismiss cookies
        if dismiss_cookies:
            dismissed = await _try_dismiss_cookies(page)
            if dismissed:
                await page.wait_for_timeout(POST_COOKIE_WAIT)

        # ── Extract everything in one JS pass ──
        extracted = await page.evaluate(EXTRACT_JS, {
            "maxActions": max_actions,
            "maxContent": max_content,
            "labelMax": LABEL_MAX_LENGTH,
            "sectionLabelMax": SECTION_LABEL_MAX,
            "headingMax": HEADING_MAX_LENGTH,
            "paraMax": PARA_MAX_LENGTH,
            "paraMin": PARA_MIN_LENGTH,
            "alertMax": ALERT_MAX_LENGTH,
            "labelContentMax": LABEL_CONTENT_MAX,
            "captionMax": CAPTION_MAX_LENGTH,
            "listItemMax": LIST_ITEM_MAX_LENGTH,
            "dtDdMax": DT_DD_MAX_LENGTH,
            "inputValueMax": INPUT_VALUE_MAX,
            "shortMin": SHORT_TEXT_MIN,
        })

        # Page info
        page_info = await _get_page_info(page)

        # Post-process
        processed = _post_process(extracted, url)

        # Build result
        result = {
            "page": page_info,
            "loadTime": load_time,
            "httpStatus": status_code or 200,
        }

        if processed["sections"]:
            result["sections"] = processed["sections"]

        result["actions"] = processed["actions"]
        result["primaryActionCount"] = processed["primaryActionCount"]
        result["totalActionCount"] = processed["totalActionCount"]

        if processed["footerLinks"]:
            result["footerLinks"] = processed["footerLinks"]
            result["footerLinkCount"] = processed["footerLinkCount"]

        if processed["content"]:
            result["content"] = processed["content"]

        # Screenshot
        if include_screenshot:
            result["screenshot"] = {
                "format": "png",
                "encoding": "base64",
                "data": await _capture_screenshot(page, full_page_screenshot),
            }

        return result

    except Exception as e:
        return _error_response(url, _classify_error(e), str(e))

    finally:
        if should_close:
            if context:
                await context.close()
            if browser:
                await browser.close()
            if pw:
                await pw.stop()


# ──────────────────────────────────────────────
# Error handling
# ──────────────────────────────────────────────
def _classify_error(error: Exception) -> str:
    msg = str(error).lower()
    if "timeout" in msg: return "timeout"
    if "net::err" in msg or "dns" in msg: return "network_error"
    if "certificate" in msg or "ssl" in msg: return "ssl_error"
    if "navigation" in msg: return "navigation_error"
    return "unknown_error"


def _error_response(url: str, error_type: str, message: str, status_code: int = None) -> dict:
    result = {
        "page": {"url": url},
        "error": {"type": error_type, "message": message},
    }
    if status_code:
        result["httpStatus"] = status_code
    return result

# ──────────────────────────────────────────────
# Save
# ──────────────────────────────────────────────
def save_snapshot(url: str, data: dict) -> str:
    """Save snapshot to JSON file (excluding screenshot data)."""
    domain = urlparse(url).netloc
    safe_name = re.sub(r'[^a-zA-Z0-9.-]', '_', domain)
    filename = f"{safe_name}.json"
    save_data = {k: v for k, v in data.items() if k != "screenshot"}
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    return filename

if __name__ == "__main__":
    url = "https://www.instagram.com/rajasthanroyals/"
    print(f"Fetching: {url}")

    snapshot = asyncio.run(extract_page_snapshot(url, dismiss_cookies=True, headless=True))

    # Save
    filename = save_snapshot(url, snapshot)
    print(f"{filename} -Saved!")