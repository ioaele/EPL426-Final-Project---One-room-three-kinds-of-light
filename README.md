# EPL426 Final Project — One room, three kinds of light
University of Cyprus · Department of Computer Science  
EPL426 — Computer Graphics

## Team

- Charalambia Kousrarou
- Eleni Ioannou
- Elisavet Tsioli
- Katerina Ioannidou

## Overview

## Repository structure

```text
.
├── README.md
├── render.py # The main file you run to generate an image.
│
├── project-files
│ ├── reference/
│ │   ├── spotlight_rays.png
│ │   ├── glass_abuffer.png
│ │   ├── whitted.png
│ │   ├── whitted_depth0.png
│ │   ├── soft_reference.npy
│ │   ├── radiosity.png
│ │   └── final.png
|
├── scenes/
│   │   ├── cornell.json
│   │   ├── furnace.json
│   │   ├── glass_panes.json
│   │   ├── spotlight.json
│   │   ├── terrain.json
│   │   ├── terrain.obj            # (Eleni) made by tools/generate_terrain.py
│   │   └── teapot.obj
│
├── renderer/
│   ├── intersections.py       # (Eleni) ray-triangle, ray-box, brute-force nearest/any hit (one ray or many rays - batch)
│   ├── bvh_median.py          # (Eleni) BVH build, median split
│   ├── bvh_sah.py             # (Eleni) BVH build, surface area heuristic
│   ├── bvh_walk.py            # (Eleni) BVH walk: nearest hit, any hit (one ray or many rays - batch)
│   ├── final.py               # (Eleni) the final frame: radiosity for the bounced light + ray tracing
│   └── radiosity.py            # (Katerina) splits surfaces into patches,calculates light transfer between them,finds their final colours.
│
├── tools/
│   └── generate_terrain.py    # (Eleni) diamond-square terrain -> scenes/terrain.obj
│
├── tests/
│   ├── test_intersections.py  # (Eleni) ray-triangle, ray-box and brute-force tests
│   ├── test_bvh.py            # (Eleni) BVH build and BVH against brute force (median and SAH)
│   ├── test_final.py          # (Eleni) final frame: bounced light, patch room, patch_id order, small image
│   └── test_radiosity.py        # (Katerina) checks that the radiosity functions are calculated correctly.
│
├── benchmarks/
│   ├── check_chapter1.py      # (Eleni) the 3 "It works when" checks of Chapter 1
│   ├── benchmark_bvh.py       # (Eleni) cost of a ray from 2000 to 500000 triangles (report measurement 1)
│   └── benchmark_radiosity.py # (Katerina) creates a furnace box, runs the patch-size and progressive-shot measurements, and saves a CSV table and two plots in the output folder.
│
├── pytest.ini                 # pytest settings
│
```

## Installation (only once)

```bash
pip install numpy numba matplotlib pillow pytest
```

## Running the tests

```bash
pytest
```

## Generating the terrain (Eleni)

```bash
python tools/generate_terrain.py 8
```

Writes `project-files/scenes/terrain.obj` 

## Running the renderer

## Report

Each member contributes:

- A description of their modules and design decisions.
- Tests and validation results.
- Benchmark tables or plots.
- Rendered images and known limitations.

## Elisabeth part
## Elisavet part

**My files:** in the renderer folder: camera.py, lights.py, materials.py, shading.py, image.py, vecmath.py and raytracer.py. In the tools folder: compare_images.py. My tests in the tests folder: test_photograph_basics.py and test_raytracer.py. In the benchmarks folder: benchmark_noise.py. I also wrote the first render.py (the whitted and distributed modes); Charalambia finished it.

**What they do:**
- materials.py, lights.py: turn the materials and lights of the scene into flat arrays for Numba
- camera.py: loads the camera (the eye is d behind vrp) and makes the camera rays: pixel samples, lens rays (depth of field) and ray times (motion blur)
- shading.py: the shading model of Appendix C, shared by the preview and the ray tracer
- raytracer.py: the Whitted and distributed ray tracer, a loop over a stack of rays, with soft shadows (direct_light_with_soft_shadows), glossy reflection, depth of field and motion blur
- image.py: saves PNGs with the rule of Appendix C (clip, gamma 2.2, 8 bits)
- vecmath.py: dot3, our own dot product (np.dot needs SciPy inside Numba)
- compare_images.py: compares two PNGs (MATCH if fewer than 1% of pixels differ by more than 0.05)
- benchmark_noise.py: measurement 3 of the report (noise against rays per pixel, with and without jitter)

Run my tests:
py -m pytest tests/test_photograph_basics.py tests/test_raytracer.py -v
   -> It should output **16 passed**

Make the Whitted image and compare it with the reference:
py render.py project-files/scenes/cornell.json --mode whitted -o output/whitted.png
py tools/compare_images.py output/whitted.png project-files/reference/whitted.png
   -> It should say **MATCH**. Add --max-depth 0 and compare with whitted_depth0.png the same way.

Make the photograph (about 8 seconds):
py render.py project-files/scenes/cornell.json --mode distributed --spp 4 --jitter --light-samples 2 -o output/photo.png
   -> add --aperture 0.25 --focus 8 for depth of field, and --shutter 0 1 for motion blur

Measurement 3 (about 2 minutes, writes output/benchmark_noise.csv and output/benchmark_noise.png):
py benchmarks/benchmark_noise.py

## Eleni part

**My files:** in the renderer folder: intersections.py, bvh_median.py, bvh_sah.py and bvh_walk.py. In the tools folder: generate_terrain.py. My tests in the tests folder: test_intersections.py and test_bvh.py. In the benchmarks folder: check_chapter1.py and benchmark_bvh.py. For the final frame: renderer/final.py, tests/test_final.py, run_final and the "final" line of MODES in render.py, and one line in Elisavet's prepare_scene in raytracer.py (so patch_id follows the triangles). I also made pytest.ini (so the tests can find the renderer and tools folders), the terrain file project-files/scenes/terrain.obj and our room project-files/scenes/my_scene.json.

**What they do:**
- intersections.py: tests if a ray hits a triangle or a box, and the brute force (tests the ray against every triangle)
- bvh_median.py and bvh_sah.py: build the BVH tree of boxes (median split or SAH with 12 bins)
- bvh_walk.py: finds the nearest triangle a ray hits (bvh_nearest_hit) or if it hits anything (bvh_any_hit, for shadow rays)
- the batch functions (bvh_nearest_hits_batch, brute_force_nearest_hits_batch): the same for many rays at once, on all the cores
- generate_terrain.py: makes the fractal landscape (with the diamond-square algorithm) and generates terrain.obj
- check_chapter1.py: checks the 3 "It works when" points of Chapter 1 (same hit as brute force, Cornell room speed and image, terrain build time)
- benchmark_bvh.py: the measurement 1 of the report (cost of a ray with brute force, median and sah, from 2000 to 500000 triangles)
- final.py: the final frame (Chapter 5)
   - separate_direct_and_bounced_light: solves the radiosity (Katerina's functions, visibility with my BVH) and keeps only the bounced light of every patch (total - direct)
   - build_patch_scene: the room for the ray tracer, the diffuse triangles are replaced by the patches, mirror and glass stay, and patch_id says which patch every triangle is (-1 = mirror or glass)
   - shade_final_hit: a copy of Elisavet's trace with no ambient, a diffuse patch gets direct light (soft shadows) + its bounced light
   - render_final_kernel and render_final: draw every pixel (spp x spp rays) and join all the steps
- run_final in render.py: the --mode final, it reads the options (of distributed and radiosity) and calls render_final

Run my tests:
py -m pytest tests/test_intersections.py tests/test_bvh.py tests/test_final.py -v
   -> It should output **35 passed** 

Make the final frame (takes about 45 seconds, the image is saved in output/final.png):
py render.py project-files/scenes/cornell.json --mode final --spp 4 --jitter --light-samples 2 -o output/final.png
   -> 4x4 rays per pixel with jitter and 2x2 light samples (the command of the handout), the patch size (0.6) and the tolerance (0.01) are the defaults. Add --stats to see the time

Compare it with the reference (it should look like it but a pixel match is not needed):
py tools/compare_images.py output/final.png project-files/reference/final.png

Check Chapter 1 (takes about 1 minute): py benchmarks/check_chapter1.py
   -> For every check it prints the result and what the handout expects (for example: sah: about 5 million rays per second (expected: 2 to 5 million))

The measurement for the report (takes about 1 minute): py benchmarks/benchmark_bvh.py
   -> It prints the results for every terrain level and saves them in output/benchmark_bvh.csv (opens in excel)

Make the terrain again (8 is the level, level L gives 2*4^L triangles): py tools/generate_terrain.py 8
   -> It should output **level 8: 66049 points, 131072 triangles** and it generates project-files/scenes/terrain.obj

If you change intersections.py, delete the numba cache first (numba does not notice changes in functions from another file):
rm renderer/__pycache__/*.nbi renderer/__pycache__/*.nbc



## Katerina Part
**My files** :

In the *renderer* folder: radiosity.py 

My tests files in the *tests* folder: test_radiosity.py 

My benchmark in the *benchmarks* folders: benchmark_radiosity.py

**What they do**
My module calculates the light that bounces between diffuse surfaces in the scene. Radiosity splits the diffuse surface into small triagles called 'patches' and each patch can receive light, reflect a part of it and send light to other patches. This creates the bounced light that a normal ray tracer doesn't calculate. If the scene has mirrors and glass, they remain in the scene and can block light between the patches but are not turned into patches, because radiosity can't handle specular reflection or refractor.

**Function description**

*radiosity.py*
- triangle_properties(): Calculates and returns the centre, area and unit normal of a single triangle using its three vertices.
- compute_patch_properties():Calculates and returns the centre, area and unit normal of every patch.
- create_patches(): Splits diffuse surfeces into small triagular patches and stores theis material and source triagles IDs.
- compute_visibility(): Checks whether light can travel between two patches witKMhout being blocked.
- compute_form_factor_disc(): Calculates the form factor between two patches using the small-disc formula.
- compute_form_factor_rays(): Estimates form factors by shooting random rays from one patch and counting witch patches they hit.
- solve_radiocity_full_matrix(): Solves radiosity using the full form factor matrix.
- shoot_patch_light(): Sends the unshot light of one patch to all the other patches.
- solve_radiosity_progressive(): repeatedly chooses the patch with the most unshot light ans sends the patches light to the others.
- seperate_direct_light(): Saves the light received directly from the light panel before the diffuse bounces start.
- compute_ambient_term(): Estimates the light that is still unshot and adds it as an ambient term for an unfinished solution.
- subdivide_patches(): Splits selected patches into four smaller triangles.
- compute_patch_vertex_radiosity(): Calculate radiosity at each patch corner.
- render_radiosity(): Displays radiosity using the rasteriser.

**Install and run**
*python -m pip install numpy matplotlib pytest*
*pip install numba*
*pip install -r requirements.txt*   

**Tests**
Tests Run them with: python -m pytest tests/test_radiosity.py -v

Furnace test: The Furnace scene ia a closed box where every surface emits E=1 and reflects 0.5. Because every patch sees only the inside of the box the form factors of each patch add up to 1. The radiosity equation equals to => B=1+0.5B and the expected result equals to B=2.

Benchmark Run it with: python -m benchmarks.benchmark_radiosity

benchmark_radiosity.py: Measures how patch size, form-factor method and progressive shots affect radiosity accuracy and running time. It tests different patch sizes, calculates the form factors, solves radiosity with the full matrix solver and measures the error from the expected furnace result. It also tests the progressive solver with different numbers of shots and saves a plot showing how the error changes with the number of patches in output/benchmark_radiosity.png.


<img width="451" height="694" alt="image" src="https://github.com/user-attachments/assets/12e7893c-8959-4fc1-b032-7604b2cc35e3" />
