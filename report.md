# Report: Three C++ Image-Processing Programs

This document summarizes **`NaiveApproach.cpp`**, **`OptmiziedAppoach.cpp`** *(filename spelling as in repo)*, and **`benchmark.cpp`**. All three use **`stb_image.h`** / **`stb_image_write.h`** for I/O.

---

## Shared ideas

Each program assumes an input **`image.jpg`** in the working directory.

**Pixel layout.** Indexing `(x, y, channel)` in a contiguous buffer uses:

`(y * width + x) * channels + c`.

**Rough pipeline:**

1. **5×5 box blur** — for interior pixels `(x, y)` with a 2-pixel border excluded, accumulate a 25-tap weighted sum (`0.04` per tap), write into **`temp`**.
2. **Feature / enhancement pass on `temp`** — for inner pixels with a 1-pixel border excluded, compute Sobel-style gradients **`gx`, `gy`**, edge magnitude \(\sqrt{g_x^2+g_y^2}\), a discrete **Laplacian**, **contrast**, and a **3×3 similarity-weighted local average**. Combined as **`(edge + lap + contrast + bilateral) * 0.25`**.
3. **Histogram / CDF remap** — 256-bin histogram from **`input`**; **`output`** is overwritten using **`cdf[input[i]]`**.
4. **Half-resolution pyramid buffer `small`** — stride sample from **`input`**. **`small`** is not written to disk.

---

## `NaiveApproach.cpp`

Single-process reference with plain nested loops, no OpenMP.

- Loads **`image.jpg`**, writes **`out.png`**.
- Blends intermediate values with **`min(255, …)`** only before cast (no explicit lower clamp to 0).

---

## `OptmiziedAppoach.cpp`

Same pipeline with OpenMP (**`BLOCK = 32` tiling**, parallel second pass, private histogram accumulation + merge, parallel pyramid fill). Matches the same bilateral + **`0.25`** blend + histogram-from-input semantics as **`benchmark.cpp`’s `runOptimized`** when configured consistently.

Standalone writes **`out.png`**.

---

## `benchmark.cpp`

Loads **`image.jpg`** once into memory and runs **`runNaive`** then **`runOptimized`** inline (not separate executables). Saves **`output/naive_out.png`** and **`output/optimized_out.png`**, prints times in ms, estimated operation count, and speedup.

**Note:** `runNaive` applies **`min`/`max` clamp to [0, 255]** on the blend before histogram equalization; the standalone **`NaiveApproach.cpp`** only upper-clamps with **`min(255, …)`**, so pixel outputs can differ slightly between standalone naive and **benchmark** naive.

---

## Build / run

See **`README.md`** for `g++` commands; **`benchmark.cpp`** and **`OptmiziedAppoach.cpp`** need **`-fopenmp`**.
