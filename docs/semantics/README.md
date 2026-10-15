<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: CC0-1.0
-->

# NVN semantics notes

What we know about how the Nintendo Switch's graphics API, **NVN**, behaves and which data formats it uses, written down so that anyone can
reuse it: other emulators, native ports, tools, and anyone who would rather write their own implementation than link ours.

## Licence: CC0-1.0

**To the extent possible under law, the contributors have dedicated all copyright and related and neighboring rights to the documents in this
directory (`docs/semantics/`) to the public domain worldwide, under the Creative Commons CC0 1.0 Universal dedication.** They are distributed
without any warranty. You can copy, modify, distribute and use them, even for commercial purposes, without asking permission and without
attribution (attribution is appreciated, not required). The full text is in [`LICENSES/CC0-1.0.txt`](../../LICENSES/CC0-1.0.txt) and at
<https://creativecommons.org/publicdomain/zero/1.0/>.

The rest of nvnvk is GPL-3.0-or-later ([LICENSE](../../LICENSE)). The two do not mix: these notes describe *knowledge*, they contain no
code, and nothing under the GPL is needed to read or reuse them. If you copy text from nvnvk's *other* documentation, that text is GPL.

## Scope: what belongs here, and what does not

**Belongs here:** knowledge about API semantics and data formats: the layout of a structure, what an argument means, in which order calls
happen, what a function returns in which situation, how a value is encoded.

**Does not belong here**, ever:

- code, or pseudo-code that is a transcription of code;
- game data of any kind: no titles, no title ids, no build ids;
- offsets, addresses or hashes of a particular game build, of a shader, or of a texture; no values copied from one title's memory
  (examples in these notes are synthetic);
- screenshots, frames, textures, shader binaries or dumps, audio, save data, keys or firmware;
- text copied from the Nintendo SDK, its headers or its documentation.

Facts about the *hardware* and the *API* are interoperability knowledge; a particular game's content is not.

## Provenance labels

Every non-trivial statement carries the way we know it. A reader should be able to tell a fact from a guess.

| Label | Meaning |
|---|---|
| **[header]** | stated by public or reconstructed headers (for example the enumerations and structure sizes of the reconstructed NVN 53.105 headers) |
| **[trace]** | observed in call traces of a real NVN driver (arguments and return values of every call recorded while a real program ran), or in data structures that the real driver or compiler produced and a program handed back to the API; checked on more than one occurrence |
| **[measured]** | measured on hardware, with the conditions stated |
| **[inference]** | derived from one of the above by argument, or implemented because the behaviour is the only one that fits; **not observed**. If you rely on it, test it. |

A statement that carries no label is a definition (what a term means in these notes).

The notes were written from the observations of **one title** running on **one NVN build**. They are therefore evidence about that build; where a
fact is likely to differ between builds (a structure size, an offset inside a driver-private structure), the note says so. 251 of the 535 NVN
functions were ever called; everything else is [header] or [inference] at best.

## The notes

| File | Topic |
|---|---|
| [control-section.md](control-section.md) | the control section and the data section of a compiled shader program, as handed to `nvnProgramSetShaders` |
| [handles.md](handles.md) | texture, sampler and image handles: the 64-bit encoding, the pool descriptors they index, how shaders see them |
| [constant-buffers.md](constant-buffers.md) | what each constant-buffer bank `c[0]`, `c[1]`, `c[2]`, `c[3..16]` means to a compiled shader |
| [queues-and-sync.md](queues-and-sync.md) | queues, fences, syncs, events and waits: ordering, results, timeouts |
| [present.md](present.md) | windows, acquiring and presenting textures, the present interval and the crop rectangle |

Everything in them has been checked against an implementation (nvnvk's, which runs a real title on it); where the implementation had to
guess, the note says [inference].

## How to contribute

1. **One fact, one label.** Add the statement, say how you know it, and say what you checked it against.
2. **Observation first.** The most valuable contribution is a trace-based correction: "call X with arguments Y returned Z on build B".
   Describe the observation in your own words; do not paste dumps.
3. **Keep it free of game specifics** (see the scope above). Replace real values by synthetic ones that show the same structure.
4. **Contribute only what you may give away.** By contributing you dedicate your text to the public domain under CC0-1.0. Do not copy from
   SDK documentation or from code under other licences.
5. Mark disagreement openly: if your observation contradicts a note, change the label to **[inference]** or add the conflicting observation,
   with the build it came from.

Process and licensing of the rest of the project: [CONTRIBUTING.md](../../CONTRIBUTING.md), [docs/licensing.md](../licensing.md).
