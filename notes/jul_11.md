# PackUV Reproduction — RD Recap (Jul 11, 2026)

Recap of our latest successful PackUV run. Numbers confirmed from the `rd.json`
files under `impl/out/` (not just memory).

## Best "paper-regime" result — flame_steak, GoP=30

Matches the paper's regime (30-frame GoP; paper reports 60-frame windows / 30-frame
storage) and is where we match/exceed the claims.

| config                      | PSNR↑ | SSIM↑ | LPIPS↓ | MB/frame | total (30fr) |
|-----------------------------|-------|-------|--------|----------|--------------|
| Ours **SH1 (rate-matched)** | 32.27 | **0.957** | **0.209** | **0.366** | **11.0 MB** |
| Ours SH3 (D=59 faithful)    | 32.18 | 0.955 | ~0.21  | 0.575    | 17.2 MB      |
| **Paper (Table 2 / 5)**     | 32.81 | 0.953 | 0.21   | ~0.33    | 10 MB        |

Source `flame_steak_gop30/rd.json` (SH3): 32.175 dB / 0.9554 SSIM / 0.2098 LPIPS /
0.5745 MB/frame, 178169 Gaussians.

**Verdict vs. paper:** SSIM (0.957 vs 0.953) and LPIPS (0.209 vs 0.21) **match or
exceed**; PSNR within ~0.5 dB (32.27 vs 32.81); storage within ~11% (0.366 vs ~0.33
MB/frame).

## Full N3DV benchmark — GoP=60, 1352×1014, cam00 held out

| scene            | SH1 PSNR | SSIM  | LPIPS | MB/frame |
|------------------|----------|-------|-------|----------|
| flame_steak      | 32.41    | 0.955 | 0.210 | 0.297    |
| sear_steak       | 31.88    | 0.949 | 0.225 | 0.234    |
| cut_roasted_beef | 32.03    | 0.950 | 0.223 | 0.355    |
| coffee_martini   | 28.01    | 0.903 | 0.234 | 0.506    |
| **mean (4)**     | **31.08**| 0.939 | 0.223 | **0.348**|

The 3 steak/beef scenes average **32.1 dB @ 0.30 MB/frame** — right on the paper's
flame_steak point. coffee_martini (~28 dB for all methods) is the known-hard scene
that drags the 4-scene mean down.

## Experiment settings

- **Sequences / GoP:** N3DV (Neural 3D Video). Primary results at **GoP=30**
  (frames 0–29, paper regime); benchmark table at **GoP=60**. Earlier GoP=10 was
  preliminary scope.
- **Held-out view:** `cam00` (interior camera), 20 training cams.
- **Resolution:** 1352×1014 (~1.6K) for the N3DV benchmark.
- **Gaussians:** ~178k–192k after far-field prune (MCMC, cap_max 200k; adaptive
  prune radius = 4×P90 radial distance).
- **Attributes / SH:** positions explicit 16-bit, other attrs 8-bit. **SH1 is the
  best-RD config** (flame is near-Lambertian, so deg2–3 SH just adds noise on 20
  views); SH3 (D=59) is the "faithful" config but inflates rate.
- **Codec:** shared-layout atlas → **inter-frame lossless x264 (-qp 0)** +
  flow-guided static freezing (~13–18% Gaussians dynamic). Static Garden uses
  per-channel lossless PNG.
- **Env:** L40S GPU, `$WORK/conda/envs/packuv` (torch 2.9+cu130, gsplat 1.5.3).

## The key win — closing the ~24× storage gap

The original pipeline stored every frame independently (intra FFV1) → 7.87 MB/frame.
The paper's ~0.33 MB/frame is a **GoP average dominated by temporal coherence**:

| step                                    | PSNR | MB/frame |
|-----------------------------------------|------|----------|
| intra FFV1, per-frame independent (BUG) | 31.9 | 7.87     |
| + inter-frame lossless codec (temporal) | 31.9 | 2.00     |
| + flow-guided static freezing           | 32.9 | 1.07     |
| + SH matched to scene (SH1)             | 32.3 | 0.586    |
| + GoP=30 amortization                   | 32.3 | 0.366    |

## Reference: static scene (Garden, MipNeRF360)

PSNR 27.23 / SSIM 0.858 / LPIPS 0.138, 239 MB PNG lossless, 5.85M Gaussians.
(8-bit pack costs only 0.06 dB vs full precision — matches paper's LPO≈lossless claim.)

## Still open (extensions to close remaining storage gap)

Pyramid/quadtree atlas + direct-UV-space optimization + Max-K pruning; RAFT flow-guided
labeling refinements; longer sequences.
