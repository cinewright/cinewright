# Content-first UI concept

The template for the new web UI (Phase 1), exported on 2026-12-02 from the design canvas "Cinewright · Content-first UI" (https://claude.ai/code/artifact/c0bc4985-2987-4848-a989-46d940eb3bfc). The issues that build it are in `docs/handoff/cinewright-ui-roadmap-issues.md`.

| File | Screen |
| --- | --- |
| `Main.dc.html` | Home: prompt entry, "Start from", camera moves, recently made, apps |
| `Video.dc.html` | Create: settings left, composer and generation feed right |
| `Presets.dc.html` | Presets (Phase 2) |
| `Cast.dc.html` | Cast with the new-member flow (Phase 2) |
| `Apps.dc.html` | Apps (Phase 2 and 3) |
| `Library.dc.html` | Library with filters and the detail panel |
| `Rail.dc.html` | The navigation rail shared by every screen |
| `content-first.css` | The concept's stylesheet, built on the design system tokens |
| `canvas.json` | The canvas index: frames, notes and the navigation change |

The `.dc.html` files are the canvas's source. They use the canvas runtime (`support.js`, `<x-dc>`, `<dc-import>`) and load the preview images from the canvas, so they do not render on their own; open the canvas link above to see them. The preview images are placeholders for real results.

The concept is a reference for layout, hierarchy and copy, not code to copy. The web UI keeps the design system in `design/` (tokens, components) and its own React components.
