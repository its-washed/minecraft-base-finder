MC Base Finder
==============

Finds Minecraft bases from screenshots by detecting directional block
rotations (furnaces, chests, dispensers, observers, etc.) and triangulating
their world coordinates. Uses CUDA for GPU acceleration.

Build
-----

With CUDA:

    make

Without CUDA (CPU only):

    g++ -O2 -std=c++17 -o mcbase main.cpp detector.cpp basefinder.cpp -lm

Requires: g++ with C++17 support, stb_image.h (included).

Usage
-----

Basic:

    ./mcbase screenshot.png

Custom block size (32 for zoomed screenshots):

    ./mcbase screenshot.png -b 32

Custom FOV:

    ./mcbase screenshot.png -f 90

Verbose output (shows every detected block):

    ./mcbase screenshot.png -v

Output results to JSON:

    ./mcbase screenshot.png -o results.json

Multiple screenshots:

    ./mcbase img1.png img2.png img3.png

Combined:

    ./mcbase *.png -b 32 -f 90 -v -o results.json

How It Works
------------

1. Loads the screenshot and sends pixel data to GPU (or CPU fallback).
2. Divides the image into a grid of blocks and computes local color variance.
3. High-variance regions (likely block edges) get scanned first.
4. Each block-sized region is compared against known block colors.
5. Directional blocks (furnace, chest, etc.) have their visible face
   determined by matching face-specific color regions.
6. Detected blocks are clustered by proximity and rotation similarity.
7. Camera direction is inferred from which face is visible.
8. Block size gives distance, screen position gives lateral offset.
9. Multiple estimates are combined into final coordinates.

Supported Blocks
----------------

Directional (rotation-detected):
  furnace, dispenser, dropper, observer, chest, hopper,
  piston, comparator, redstone_lamp, rail, log_oak

Terrain (color-matched):
  bedrock, stone, grass, dirt, path_block, sand, red_sand,
  mycelium, concrete_powder, podzol, lily_pad

Options
-------

  -b <size>   Block size in pixels. Default 16 (vanilla). Use 32 for zoomed.
  -f <fov>    Camera field of view. Default 70 degrees.
  -v          Verbose. Prints every detected block with type and face.
  -o <file>   Write results to JSON file.

GPU Acceleration
----------------

The CUDA kernels handle:
  - RGB to float conversion (parallel per-pixel)
  - Color distance computation (parallel per-pixel)
  - Block average color (atomic reduction)
  - Variance grid (parallel per-cell)

Without CUDA the tool still works on CPU, just slower.
Install CUDA toolkit and build with `make` to enable GPU mode.
