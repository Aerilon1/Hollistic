# User guide: rules for agents and contributors

The pages in this folder are Hollistic's user guide. They are built into the program: Help ▸
Hollistic Help (F1) writes them as web pages to a folder in the system's temporary files and opens
the first one in the web browser. Nothing here is published online. This file and CLAUDE.md are
not part of the guide.

## How the guide is built

- `crates/engine/src/home/guide.rs` lists the pages (`PAGES`, in the order of the contents list)
  and includes each one with `include_str!`. A new page must be added there, or it is not shipped.
- The pages are a small subset of Markdown, turned into HTML by the same file: `#`, `##`, `###`
  headings, paragraphs, `- ` and `1. ` lists, `> ` notes, `|` tables, `**bold**`, `` `code` `` and
  links. Links to other pages are relative `.md` links (`[Exporting](exporting.md)`); they become
  `.html` links. No images, no nested lists, no raw HTML other than comments.
- `<!-- ... -->` comments are left out of the pages users see. `<!-- TODO(integrator): ... -->`
  marks a place where a section about a feature that is being built will go.
- The effect list page (`effects.html`) is made from the program's effect registry; it has no
  Markdown file.
- `cargo test -p effectcraft-engine guide` checks that every page is listed, that every link
  between pages works, and that no page names upstream's product, websites or chat servers.

## Who reads this

Someone who has never used a video editor, on an ordinary Windows PC. Write for them, not for a
developer.

## Page rules

- Plain words, short sentences, numbered steps for anything the reader does.
- Call the product Hollistic. The upstream project is named only in the credit line on the
  contents page.
- No links to websites, chat servers or issue trackers, and no promises about support.
- Name menus, buttons and dialogs exactly as the app shows them, in **bold**. Menu paths use the
  menu text from `crates/engine/src/menus.rs` (`AI ▸ Auto Captions...`).
- Shortcuts: the code writes `Cmd`, which is Ctrl on Windows. Write Ctrl.
- Check every claim in the code. When you are not sure a feature works as described, leave it out.
