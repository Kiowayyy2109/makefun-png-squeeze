# PNG Squeeze — entry by kiowayyy

![Competition](https://make.fun/badge/png-squeeze-01-run-20261127.svg)
![Rank](https://make.fun/badge/png-squeeze-01-run-20261127/Kiowayyy2109/makefun-png-squeeze/rank.svg)
![Reward](https://make.fun/badge/png-squeeze-01-run-20261127/Kiowayyy2109/makefun-png-squeeze/reward.svg)

Entry for the make.fun bounty [Squeeze screenshots into the smallest PNG](https://make.fun/c/png-squeeze-01-run-20261127).

`main.ts` is a lossless PNG recompressor written from scratch on the Node standard library only. For each screenshot it:

- decodes the stored PNG to RGBA (its own decoder and unfiltering),
- screens the lossless forms of the image — palette orders (by count, by luminance, and a nearest-neighbour "chain" order), grey / grey+alpha, RGB / RGBA, with a tRNS key when one fully transparent value allows it — each with fixed, minimum-sum, fewest-pairs and per-row brute-force filter choices, weighed by zlib level 6,
- writes the winning filtered data with its own optimal-parsing DEFLATE: hash-chain match search keeping a Pareto frontier of (length, distance) candidates per position, a backward dynamic-programming parse priced by the previous round's Huffman lengths (iterated), package-merge length-limited Huffman codes, and entropy-guided block splitting. The plain level-6 stream of the screen winner is always a candidate, so the output is never larger than the scale compressor's file.

Every choice is a function of the input bytes, so two runs of the same set produce byte-identical files.

Measured on the kit's practice set with the kit's own checker (before → after the optimization pass):

| build | practice score |
| --- | --- |
| starter (copy) | 0 |
| house baseline fixed-paeth | 420,399 |
| screen winner at zlib level 9 | ≈ 690,000 |
| this entry | **733,383** |

Per instance (points of 1,000): i001 737 · i002 741 · i003 715 · i004 743 · i005 748 · i006 725 · i007 717 · i008 741 — all exact, all inside one 39-second run for the set of eight on one CPU.
