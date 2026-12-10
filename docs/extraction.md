# Local extraction

Source: `C:/Users/91907/Desktop/o5 Shape/ai`.

Source HEAD: `d25baf299c743532b12f57aa8380341fdb37a318`.

The original repository was read without modifying its files, index, branches,
or configuration. A separate mirror clone was filtered to `ai/`, preserving
18 library commits on `main` and the other relevant local branch. No remote
is configured in this repository.

The rename to `src/agent_lib` is a subsequent migration commit. Filtering changes
commit hashes; the retained commit mapping is provided in `history-map.tsv`.
Historical commit messages, authors, and dates are retained.

The complete working directory was copied separately because cloning Git does
not copy ignored and untracked files. That copy contains 638 files totaling
10,295,092,446 bytes, including the original experimental code, downloaded model
weights, browser bundle, hidden credentials, sessions, and Python caches.

All original files remain present. Text files changed to update imports and
package paths have byte-exact originals in `.migration/original-text/`.
The local `.migration/source-manifest.json` records a SHA-256 digest for every
original file, and `.migration/copy-verification.json` records the comparison.
These private records are excluded from Git and package builds.

The copied experiments and runtime data remain on disk. Their existing ignore
boundaries are retained. Formerly tracked session files remain available locally
but are ignored in the current tree. Historical commits retain their original
session content; no history redaction was performed.

Installation archives contain the supported Python packages, documentation,
examples, and tests as appropriate. They do not contain local credentials,
session files, models, browser installations, or migration backups.

No GitHub repository was created, nothing was pushed, and the original o5 Shape
project and its customized preview copy were not updated.
