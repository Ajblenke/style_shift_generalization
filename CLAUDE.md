# CLAUDE.md

## Comments

Comment the why, never the what.
A comment earns its place only when it records something the code cannot show: a reason, a constraint, a source, or a trap.
Examples from this repo: why the dataset revision is pinned, why rows are sorted before shuffling, why `--force` exists.
Explain what a line does with clear names and small functions instead of a comment.
Module docstrings say what the file produces and how to run it.

## Decisions

Record every design decision in `DECISIONS.md` as soon as it is made, with its reason and the alternatives rejected.
Append new bullets under a dated heading at the bottom.
Leave existing entries as they are; a reversed decision gets a new entry that says what changed and why.
