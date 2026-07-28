"""
check_tags.py — verify every tag in a Prompt Cycler file resolves to a real image.

Usage:
    python check_tags.py prompts_time_passing_40.txt E:\path\to\images [more\folders ...]

Scans the given folder(s) for image files, strips the char_/bg_ prefix and the
extension to build the tag table the router would see, then reports every
"image N is <tag>" binding in the prompt file that has no matching file.
For each miss it suggests the closest surviving tags.
"""

import sys
import os
import re
import difflib

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
BINDING_RE = re.compile(r"image\s+\d+\s+is\s+([A-Za-z0-9_]+)", re.IGNORECASE)


def build_tag_table(folders):
    """tag -> list of real filenames that produce that tag."""
    table = {}
    for folder in folders:
        if not os.path.isdir(folder):
            print(f"  ! not a folder, skipping: {folder}")
            continue
        for name in sorted(os.listdir(folder)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in IMAGE_EXTS:
                continue
            tag = stem
            for prefix in ("char_", "bg_"):
                if tag.startswith(prefix):
                    tag = tag[len(prefix):]
                    break
            table.setdefault(tag, []).append(os.path.join(folder, name))
    return table


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    prompt_path = sys.argv[1]
    folders = sys.argv[2:]

    print("Scanning image folders...")
    table = build_tag_table(folders)
    print(f"  found {len(table)} unique tags across {len(folders)} folder(s)\n")

    with open(prompt_path, "r", encoding="utf-8") as fh:
        lines = [ln.rstrip("\n") for ln in fh if ln.strip()]

    misses = []
    dupes = set()

    for line in lines:
        num = line.split(".", 1)[0].strip()
        tags = BINDING_RE.findall(line)
        if not tags:
            continue
        for tag in tags:
            if tag not in table:
                misses.append((num, tag))
            elif len(table[tag]) > 1:
                dupes.add(tag)

    if misses:
        print(f"DEAD TAGS ({len(misses)} bindings will fail):\n")
        for num, tag in misses:
            close = difflib.get_close_matches(tag, table.keys(), n=3, cutoff=0.5)
            hint = ("  ->  try: " + ", ".join(close)) if close else "  ->  no close match"
            print(f"  clip {num:>3}   {tag}{hint}")
        print()
    else:
        print("All tags resolve. No dead bindings.\n")

    if dupes:
        print("AMBIGUOUS TAGS (same tag from more than one file, router pick is undefined):\n")
        for tag in sorted(dupes):
            print(f"  {tag}")
            for path in table[tag]:
                print(f"      {path}")
        print()

    unused = sorted(set(table) - {t for line in lines for t in BINDING_RE.findall(line)})
    if unused:
        print(f"UNUSED TAGS ({len(unused)} images not referenced by any clip):\n")
        print("  " + ", ".join(unused))
        print()

    sys.exit(1 if misses else 0)


if __name__ == "__main__":
    main()
