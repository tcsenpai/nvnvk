<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Draft: asking the nnheaders maintainers for a licence

This is the text of an issue we intend to open on <https://github.com/open-ead/nnheaders> (a **different** project from Eden; this one is not covered by Eden's AI policy, but note that the issue is about our use of their headers and says honestly how our project was made). It is kept here so that the wording is reviewed before it is posted. Edit the placeholders before posting.

---

**Title:** Could the repository carry an explicit licence (and what do you allow for derived data)?

**Body:**

Hello, and thank you for nnheaders. It is an enormously useful piece of community work.

I maintain an open-source project (`nvnvk`, <repository-url>) that implements the *public shape* of the NVN graphics API on top of Vulkan (an Eden fork uses it as its graphics layer). For that it needs the names, argument types, enum values and struct sizes of NVN. We **do not redistribute nnheaders**. Instead, we have a small script (`tools/gen_nvn_catalog.py`, `--nnheaders DIR`) that reads a checkout of your repository that the *user* provides and generates (a) a C++ table of function names and argument classes, (b) enum names and values and (c) struct sizes, in our own layout. The generated JSON catalogue is not committed. We credit nnheaders, h1k421 (whose MIT notice is in `include/nvn/nvn.h`), Shadow, Shibbo and SciresM in our CREDITS file.

While preparing this we noticed that the repository has no `LICENSE` file (GitHub shows no licence) and that only `include/nvn/nvn.h` carries a notice (MIT, 2020, h1k421). The README says the headers are user-created from reverse engineering or public sources, which we understand and respect.

Could you please:

1. add an explicit licence to the repository (or state which licence applies to the headers without a notice), and
2. tell us whether you are comfortable with a project *generating* data (names, enum values, struct sizes) from a user-supplied checkout, as we do?

If you would rather we did not use the headers at all, tell us and we will remove the generated parts and rebuild the catalogue from our own observation of the API. We would much prefer to be good neighbours.

For full transparency: a large part of our code was written by AI coding agents under human direction and verified with tests and measurements. We say so in our README. We are not contributing anything to nnheaders and are not asking you to accept any change; we only ask about the licence.

Thank you,
the nvnvk maintainers

---

## Notes for the maintainer before posting

- Fill in `<repository-url>` and the contact line; post from the project's account.
- Do not mention game titles, keys or file names in the issue.
- If the nnheaders maintainers reply with a licence, update `THIRD_PARTY_NOTICES.md`, `LEGAL.md` and the nnheaders row in `CREDITS.md`, and then close this draft.
- If they object: remove the generated `nvn_types.h` / `nvn_api_table.inc` / `nvn_vk_api.h` values that came from the headers and regenerate them from our own API observation (the names in `tools/data/nvn_main.txt` remain).

---
