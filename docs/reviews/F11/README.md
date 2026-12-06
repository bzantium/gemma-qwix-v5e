# Fresh readers F11 (Part 3, 2026-12-07)

Three fresh subagents, each new, each given only the rendered page (local preview on port 4002),
the cover and the two figures, and the brief's Reader line, plus the owner-feedback checks (F1-F4,
F6). Outputs: `reader1.md` (after D10 fixes), `reader2.md` (after D11 and reader 1 fixes),
`reader3.md` (after reader 2 fixes).

| reader | reads straight through | remembered point | promise? | fixes (ledger) |
|---|---|---|---|---|
| 1 | yes | benchmark said 1.12x and an MXU wall; whole model 1.68x | yes (with the turn) | F11-1 |
| 2 | yes | kernel takes int4 from 0.58x to 1.68x int8, the bytes ratio; benchmark's false wall | yes | F11-2 |
| 3 | yes | unpacking inside the kernel lets int4 read HBM as fast as int8: 0.58x to 1.68x, the bytes ratio | yes | F11-3 |

Left on purpose (all three readers): the cover carries the fused unpack, not the "slower first"
twist or the misleading benchmark; the sections after the reveal (rotation, memory, blocks) read
as short answers to questions the intro raised. The owner chooses the cover at Gate B (B and C are
the alternatives). The opening starts with Part 2's recap and reaches the hook ("0.58x int8's
speed") in the second paragraph, as owner rule F1 asks (hook inside the narrative, numbers set up
first).
