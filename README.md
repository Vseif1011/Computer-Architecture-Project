# Image Processing Benchmark Report

This project compares a straightforward image-processing pipeline against an optimized version. Both pipelines implement the same stages on an input `image.jpg`, and the benchmark reports timing and speedup.

## Project Files

- `NaiveApproach.cpp`: Single-threaded baseline pipeline with direct nested loops.
- `OptmiziedAppoach.cpp`: Optimized pipeline using OpenMP, cache blocking, and SIMD hints.
- `benchmark.cpp`: Runs the naive and optimized pipelines on the same input, measures time, estimates operations, and writes outputs.
- `stb_image.h` / `stb_image_write.h`: Image I/O (read/write) via stb.

## Pipeline and Filters (Applied in Both Versions)

1. **5x5 box blur** on the input image (interior pixels only), written into `temp`.
2. **Edge + detail pass** on `temp`, for each pixel/channel:
	- **Sobel gradients**: compute `gx` and `gy`, then edge magnitude $\sqrt{g_x^2 + g_y^2}$.
	- **Laplacian**: discrete 4-neighbor Laplacian centered at the pixel.
	- **Contrast adjustment**: `(p - 128) * 1.3 + 128`.
	- **Bilateral-like 3x3 filter**: weighted average where weight is $\exp(-|neighbor - p| / 20)$.
	- **Blend**: average of edge, Laplacian, contrast, and bilateral outputs.
3. **Histogram equalization**: build 256-bin histogram, compute CDF, and remap the output.
4. **Half-resolution pyramid**: sample every other pixel into a smaller buffer (not saved).

## What Happens in NaiveApproach.cpp

The naive version performs all stages with plain loops, single-threaded:

- Loads `image.jpg` into a contiguous RGB(A) buffer.
- Applies the 5x5 box blur into `temp`.
- Computes Sobel, Laplacian, contrast, and bilateral terms per pixel, then blends them.
- Builds a histogram from the filtered output and applies CDF-based equalization.
- Produces a half-resolution pyramid buffer (not written to disk).
- Writes `out.png`.

## What Is Optimized in OptmiziedAppoach.cpp

The optimized version keeps the same algorithm but accelerates it with several techniques:

- **OpenMP parallelism** for both the blur and the feature pass.
- **Cache blocking** with `BLOCK = 32` tiles to improve locality in the blur and feature stages.
- **Loop unrolling** in the 5x5 blur (explicit 5 taps per row) to reduce loop overhead.
- **SIMD hints** via `#pragma omp simd` on per-channel loops.
- **Unrolled bilateral filter** (explicit 3x3 neighborhood) to remove inner loops.
- **Parallel histogram reduction** using per-thread local histograms merged in a critical section.
- **Parallel pyramid downsample** across rows and channels.

## Benchmark Results (Standalone Executables)

The following timings were collected by running the standalone programs in this workspace:

- `NaiveApproach.exe`: 31897.9 ms
- `OptmiziedAppoach.exe`: 2727.07 ms

Speedup is computed as:

$$\text{speedup} = \frac{31897.9}{2727.07} \approx 11.7\times$$

## Build

```
g++ -std=c++17 -O2 NaiveApproach.cpp -o NaiveApproach
```

```
g++ -std=c++17 -O2 -fopenmp OptmiziedAppoach.cpp -o OptmiziedAppoach
```

```
g++ -std=c++17 -O2 -fopenmp benchmark.cpp -o benchmark
```

## Run

Place `image.jpg` in the project root, then run:

```
./benchmark
```

Outputs:

- `output/naive_out.png`
- `output/optimized_out.png`

The console prints the time for each pipeline, estimated operations, and speedup.
