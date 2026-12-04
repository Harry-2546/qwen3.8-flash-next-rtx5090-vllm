# Running four GPUs in step

Under tensor parallelism every layer ends in an all-reduce, so each decode step takes as long as the slowest GPU. Four cards of the same model don't run at the same clock: each has its own voltage/frequency curve, and GPU Boost picks a different point on each. The goal here is to make them equal, at the highest point the slowest card can hold.

## What the cards do on their own

All four cards are RTX 5090s with the same VBIOS family, memory clock +2000 MHz on all. Before tuning, GPU1–GPU3 had small core offsets from earlier work (+80, +30, +80) and GPU0 had none (GPU0 is the card that crashed at +300 on 10-31 and logged an Xid 62 on 11-26).

Median graphics clock during 8-way decode, no clock cap (power ~320–360 W per card, 50–56 °C, no throttle reason reported):

| | GPU0 | GPU1 | GPU2 | GPU3 |
|---|---|---|---|---|
| core offset | 0 | +80 | +30 | +80 |
| clock under decode | 3,022–3,037 | 2,962–2,977 | 2,970–2,985 | 2,955–2,970 |

GPU0, with no offset, runs ~65 MHz above the others: it has the best curve of the four. GPU3 is the slowest. Raising the cap to 3,090 changed nothing for GPU1–GPU3: they sit at the top of their curves, not at a limit.

## Two ways to equalize

- **Down:** cap every card at the slowest card's clock (`nvidia-smi -lgc 180,2962`). Nothing gets faster. GPU0 stops running ahead for nothing.
- **Up:** raise the slower cards' core offsets until they reach GPU0's clock, then cap every card there. GPU0's offset stays at 0. We found the offsets in two quick steps: +130/+75/+150 brought GPU1–GPU3 to 3,015–3,022, and one more 15 MHz step on GPU1 (+145) closed the gap.

The `180` lower bound keeps idle clocks low. Only the maximum is capped.

## Measured

Quick test: one single-stream generation and sixteen 1,024-token generations at 8-way, twice per configuration, telemetry sampled every 250 ms. The three configurations were alternated three times (base, down, up, base, down, up, …). This test uses a story prompt at temperature 0.6, so its absolute numbers are lower than the benchmark in RECIPE.

| | clocks under 8-way decode | single stream | 8-way | total GPU power at 8-way |
|---|---|---|---|---|
| base (offsets 0/80/30/80, no cap) | 2,955–3,037 (82 MHz spread) | 298.7 tok/s | 1,260 tok/s | 1,360 W |
| down (same offsets, cap 2,962) | 2,947–2,955 | 305.6 | 1,268 | 1,332 W |
| up (offsets 0/145/75/150, cap 3,030) | 3,015–3,022 | 307.5 | 1,287 (+2.1%) | 1,379 W |

- **Down confirms the model:** GPU0 lost ~80 MHz and nothing got slower, while total power fell 2%.
- **Up is the useful one:** the slowest card gained ~2%, and 8-way throughput rose 2.1% against base (1.5% against down), above our 1% threshold.
- Single-stream noise in this test is about ±5%, so read the single-stream column as "not slower", nothing finer.
- During long prefills the cards draw ~400 W and settle at 2,977–3,000 MHz, still within ~25 MHz of each other.

## Final setting

After this test we raised GPU1–GPU3 further (+190 / +120 / +195), and then GPU0 in small steps (+15, +30, +40, +45 MHz offset, checking for Xids at each step) so it runs with the other three. The setting in service since 11-27 is offsets **+40 / +190 / +120 / +195** with a cap of **3,075 MHz**, which puts all four cards at 3,052–3,067 MHz under decode. Syncing GPU0 measured +0.5% single stream and +0.2% at 8-way, within noise, so its main effect is that no card runs ahead of the others.

## Stability

- Before GPU0 was raised, the 0/190/120/195 setting ran a 46-minute stress loop (28 rounds of decode, CPU-tier offload checks and needle tests): no Xid, every check passed.
- Since 11-27 the final setting has served production and a week of tests with no single-GPU Xid (62, 109 or 154). There were three events of Xid 13, 31 and 43, each on several GPUs in the same second, which points to software (see LESSONS).

## Applying it

Core offsets and clock caps reset at reboot, so we apply them with a oneshot systemd unit that runs before Docker. Offsets are set through NVML (`nvmlDeviceSetGpcClkVfOffset`, as root), and the cap with `nvidia-smi -i 0,1,2,3 -lgc 180,3075`. To undo: offsets back to the previous values and `nvidia-smi -rgc`.

The offsets are specific to these four cards. On your own cards, measure clocks under your real decode load first. Raise only the cards below the fastest one, in small steps, and stop at the first error. Leave any card with a history of Xid 62/109/154 alone.
