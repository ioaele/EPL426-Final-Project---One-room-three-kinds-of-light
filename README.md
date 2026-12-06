# EPL426 Final Project — One room, three kinds of light
University of Cyprus · Department of Computer Science  
EPL426 — Computer Graphics

## Team

- Charalambia Kousparou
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
├── output/
│   ├── benchmark_bvh.csv (Eleni)
│   ├── benchmark_patch_size.png (Katerina)
│   ├── benckmark_radiosity.csv (Katerina)
│   ├── benchmark_shots.png (Katerina)
│   ├── distributed.png (Eleni)
│   ├── final.png (Eleni)
│   ├── my_scene.png (Eleni)
│   ├── terrain.png (Eleni)
│   ├── rDistributed.png (Charalambia)
│   ├── rFinal.png (Charalambia)
│   ├── rPreview.png (Charalambia)
│   ├── rRadiosity.png (Charalambia)
│   ├── rWhitted.png (Charalambia)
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
│   └── radiosity.py           # (Katerina) splits surfaces into patches,calculates light transfer between them,finds their final colours
│   ├── materials.py           # (Elisavet) materials of the scene as a flat array for Numba (defaults, checker)
│   ├── lights.py              # (Elisavet) point, directional, spot and area lights as a flat array for Numba
│   ├── camera.py              # (Elisavet) the camera (eye d behind vrp) and camera rays: pixel samples, lens, shutter time
│   ├── shading.py             # (Elisavet) the shading model of Appendix C, shared by the preview and the ray tracer
│   ├── raytracer.py           # (Elisavet) Whitted and distributed ray tracer: stack loop, soft shadows, glossy, depth of field, motion blur
│   ├── image.py               # (Elisavet) saves PNGs with the rule of Appendix C (clip, gamma 2.2, 8 bits)
│   ├── vecmath.py             # (Elisavet) dot3, our own dot product (np.dot needs SciPy inside Numba)
│   └── loadingObjects.py      # (Charalambia) Extracting and saving the needed data of an .obj file.
│   └── transformations.py     # (Charalambia) Matrix Transformations.
│   └── geometry.py            # (Charalambia) Compute normals.
│   └── trigonometria.py       # (Charalambia) Turns quads, boxes, spheres, and meshes into triangles.
│   └── loadScene.py           # (Charalambia) Getting all needed info to load a scene.
│   └── culling.py             # (Charalambia) Computes which triangles we are keeping, and how many we are culling.
│   └── shadows.py             # (Charalambia) Computes shadows.
│   └── glass.py               # (Charalambia) Computes glass/transparent surfaces.
│   └── reasteriser.py         # (Charalambia) Turns 3D to 2Dpixels with the appropriate properties.
│
├── tools/
│   └── generate_terrain.py    # (Eleni) diamond-square terrain -> scenes/terrain.obj
│   └── compare_images.py      # (Elisavet) compares two PNGs: MATCH if fewer than 1% of pixels differ by more than 0.05
│
├── tests/
│   ├── test_intersections.py  # (Eleni) ray-triangle, ray-box and brute-force tests
│   ├── test_bvh.py            # (Eleni) BVH build and BVH against brute force (median and SAH)
│   ├── test_final.py          # (Eleni) final frame: bounced light, patch room, patch_id order, small image
│   └── test_radiosity.py      # (Katerina) checks that the radiosity functions are calculated correctly.
│   ├── test_photograph_basics.py # (Elisavet) image, materials, lights, shading and camera (11 tests)
│   ├── test_raytracer.py      # (Elisavet) Whitted references, moving ball, glossy, noise (5 tests)
│   └── test_shadowMaps.py     # (Charalambia) Maps speed and image accuracy against raytraced shadows across map sizes, biases, and PCF filters.
│
├── benchmarks/
│   ├── check_chapter1.py      # (Eleni) the 3 "It works when" checks of Chapter 1
│   ├── benchmark_bvh.py       # (Eleni) cost of a ray from 2000 to 500000 triangles (report measurement 1)
│   └── benchmark_radiosity.py # (Katerina) creates a furnace box, runs the patch-size and progressive-shot measurements, and saves a CSV table and two plots in the output folder.
│   ├── benchmark_noise.py     # (Elisavet) noise against rays per pixel, with and without jitter (report measurement 3)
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

## Charalambia's Part
### **My files:**

> In the *renderer* folder:  
>  
> &emsp;&emsp;1) loadingObjects.py  
> &emsp;&emsp;2) transformations.py  
> &emsp;&emsp;3) geometry.py  
> &emsp;&emsp;4) trigonometria.py  
> &emsp;&emsp;5) loadScene.py   
> &emsp;&emsp;6) culling.py  
> &emsp;&emsp;7) shadows.py  
> &emsp;&emsp;8) glass.py   
> &emsp;&emsp;9) reasteriser.py  

> In the *tests* folder:  
> &emsp;&emsp;1) test_shadowMaps.py  

> In the main folder:  
> &emsp;&emsp;1) render.py  
> &emsp;&emsp;2) examps.txt 


### **What they do**
My module implements the interactive rasterisation preview pipeline, flattening JSON scene hierarchies into world-space triangle arrays and optimizing throughput via back-face and BVH-accelerated view-volume culling. It includes a deferred G-buffer opaque rasteriser supporting planar projected shadows and PCF shadow maps. Finally, it provides multi-mode transparency rendering ~covering distance-sorted painter's, BSP-tree splitting, per-pixel A-buffers, and deterministic/stochastic screen-door dithering~ to handle intersecting translucent surfaces. It also incorporates perspective-correct barycentric interpolation, eye-space near-plane clipping, and an automated shadow-map benchmark suite measuring build/render times and MAE, RMSE, PSNR, and mismatch error against shadow rays. 

#### **Functions' descriptions**

> **1) loadingObjects.py**  
> &emsp;&emsp;◆ <u>loadObj(fpath)</u> &emsp;➤ Reads what is need from an object file.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"fpath" is the path for the .obj file  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"veFlAr" is an array of vertex coordinate(?x3). &emsp;▪"faFlAr" is the faces (index on vertices)(?x3).  
  

> **2) transformations.py**   
> &emsp;&emsp;◆ <u>rotation(axis, angleDeg)</u> &emsp;➤ Builds a 4x4 rotation matrix.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"axis" zero vector with 1 only on the axis of rotation (3floats).  &emsp;★"angleDeg" angle of rotation in degrees(int). counter-clockwise.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"M" is the rotation matrix (4x4).  
>  
> &emsp;&emsp;◆ <u>tranStep(step)</u> ➤ 'Translates' an instruction (e.g: ["scale", s]) into the appropriate 4x4 matrix.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"step" the instrunction (list/tuple).   
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"M" Equivalent homogenous transformation matrix for that instrunction (4x4).  
>  
> &emsp;&emsp;◆ <u>composeTransforms(steps, parentMatrix=None)</u> ➤ Takes an ordered set of instructions and 'translates' them into one transformation matrix.   
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"steps" ordered set of transformations(list).  &emsp;★"parentMatrix" the existing matrix - default=4x4identity.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"M" is the combined homogenous transformation matrix(4x4).  
>  
> &emsp;&emsp;◆ <u>tranPoints(point, matrix)</u> ➤ Applies the matrix on the points.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"point" 3D points to be transformed.  &emsp;★"matrix" Homogenous tansformation matrix.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"tansformedPoints" is the 3D points we got from the arguments after we apply the transformation matrix.  


> **3) geometry.py**  
> &emsp;&emsp;◆ <u>rowNorm(vectors)</u> ➤ Normalises vectors.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"vectors" 3D vectors(nx3).  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"a" is the unit-length vectors(nx3).  
>
> &emsp;&emsp;◆ <u>normals(v0, v1, v2, smooth=False)</u> ➤ Calculates triangles' normals.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"v0","v1","v2" is the 1st,2nd,3rd coordinate of N triangles, accordingly.  &emsp;★"smooth" false=>identical flat face normals, true=> interpolated smooth vertex normals  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"n0","n1","n2" is the unit normal of every triangle at v0&v1&v2, accordingly.  

  
> **4) trigonometria.py**  
> &emsp;&emsp;◆ <u>faces20edron(vert)</u> ➤ Finds in what order the vertices of a regular icosahedron will have the faces outward.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"vert" normalised 3D coordinates of the 12 vertices of a regular icosahedron(12x3).  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"faces" indeces of the three vertices that create the 20 outward faces(20x3).  
>  
> &emsp;&emsp;◆ <u>midP(i1, i2, mids, vList)</u> &emsp;➤ Computes the unit-sphere midpoint vertex between two vertex indices.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"i1","i2" vertex indices forming the edge. &emsp;★"mids" dictionary caching already-split edge midpoints. &emsp;★"vList" list of vertex coordinates being expanded.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"ind" is the index of the new or existing midpoint vertex in "vList"(int).  
>  
> &emsp;&emsp;◆ <u>sph20(detail)</u> &emsp;➤ Generates sphere by subdividing icosahedron.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"detail" number of recursive subdivision iterations.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"verts" unit sphere vertex coordinates(x3). &emsp;▪"faces" triangle vertex indices(x3).    
>  
> &emsp;&emsp;◆ <u>trigonopoiisi(geometryD, matrix, baseDirectory, smooth=False)</u> &emsp;➤ Converts a scene geometry into world-space triangles and normals.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"geometryD" dictionary describing the shape. &emsp;★"matrix" 4x4 transformation matrix. &emsp;★"baseDirectory" base folder path for resolving external .obj files. &emsp;★"smooth" enables smooth vertex normals if True.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"v0","v1","v2" world-space triangle vertices(Nx3). &emsp;▪"n0","n1","n2" corresponding unit normals(Nx3).  

  
> **5) loadScene.py**   
> &emsp;&emsp;◆ <u>doMaterial(matEntry, inherMatId, matName, matTable)</u> &emsp;➤ Resolves a node's material ID from a name, inline dict, or inherited parent ID.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"matEntry" material(str or dict or None). &emsp;★"inherMatId" parent's material ID. &emsp;★"matName" lookup dict of materials' names. &emsp;★"matTable" MaterialTable instance.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪Material ID.  
>  
> &emsp;&emsp;◆ <u>loadScene(scenePath, width=None, height=None)</u> &emsp;➤ Converts a JSON, into the world-space scene parts.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"scenePath" path to the JSON file. &emsp;★"width","height" optional image resolution.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪Dictionary containing triangle vertices, normals, materials, lights, camera, velocities, and render settings.  
> &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;❖ <u>traverse(nodeKey, parentM, inherMatId, inherVel)</u> &emsp;➔ Recursively traverses a scene node and its children, accumulating transforms, materials, velocities, lights, and world-space triangles.  
> &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"nodeKey" node in "nodesDict". &emsp;★"parentM" parent 4x4 transformation matrix. &emsp;★"inherMatId" inherited material ID. &emsp;★"inherVel" inherited 3D velocity vector.  
> &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;Nothing, it appends geometry and lights directly to outer lists.  

  
> **6) culling.py**  
> &emsp;&emsp;◆ <u>backfaceCull(v0, v1, v2, materialIDs, materials, camera)</u> &emsp;➤ Filters out opaque triangles facing away from the camera while keeping transparent ones.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"v0","v1","v2" triangle vertex coordinates(Nx3). &emsp;★"materialIDs" material index per triangle(N). &emsp;★"materials" material properties table. &emsp;★"camera" camera parameters array.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"keep" boolean for kept triangles(N). &emsp;▪"culledAmount" how many got removed.  
>  
> &emsp;&emsp;◆ <u>addPl(normal, pOnPl, pl)</u> &emsp;➤ Normalizes a plane normal, computes its plane equation offset, and appends it to a list.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"normal" plane normal vector(3floats). &emsp;★"pOnPl" a 3D point lying on the plane(3floats). &emsp;★"pl" list storing plane tuples.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪Nothing, modifies "pl".  
>  
> &emsp;&emsp;◆ <u>getPlanes(camera, far=1111.0)</u> &emsp;➤ Builds the 6 inward-facing frustum clipping planes (near, far, left, right, top, bottom) from the camera.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"camera" camera parameters array. &emsp;★"far" distance to the far clipping plane.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"planes" array of the 6 plane equations(6x4).  
>  
> &emsp;&emsp;◆ <u>axAlBouBoxInPl(bmin, bmax, pl)</u> &emsp;➤ Checks if an axis-aligned bounding box lies completely outside any of the 6 frustum planes.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"bmin","bmax" minimum and maximum corners. &emsp;★"pl" frustum planes array(6x4).  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪True if completely outside the frustum, False otherwise.  
>  
> &emsp;&emsp;◆ <u>viewVolumeCull(v0, v1, v2, camera, bvh=None, far=1111.0)</u> &emsp;➤ Culls triangles outside the camera's view frustum using a BVH if provided or per-triangle, if not.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"v0","v1","v2" triangle vertices(N*3). &emsp;★"camera" camera parameters array. &emsp;★"bvh" optional BVH tuple for hierarchical culling. &emsp;★"far" far plane distance.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"keep" boolean for triangles inside the view volume(N). &emsp;▪"culledAmount" how many triangles got culled(int).


> **7) shadows.py**  
> &emsp;&emsp;◆ <u>projVerts(pts, mShw, offset, n)</u> &emsp;➤ Projects 3D vertices onto a plane using a 4x4 shadow matrix and offsets them along the plane normal.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"pts" points. &emsp;★"mShw" 4x4 planar shadow projection matrix. &emsp;★"offset" normal displacement to prevent z-fighting. &emsp;★"n" unit plane normal(3floats).  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"a" projected 3D coordinates(Nx3).  
>  
> &emsp;&emsp;◆ <u>projectedShadow(v0, v1, v2, lightR, planeN, planeD, offset=1e-3)</u> &emsp;➤ Projects triangles lying between a light source and a receiver plane onto that plane to form planar shadows.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"v0","v1","v2" caster triangle vertices(Nx3). &emsp;★"lightR" light parameters row. &emsp;★"planeN","planeD" receiver plane normal and offset. &emsp;★"offset" surface bias(float).  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"sv0","sv1","sv2" projected shadow triangles. &emsp;▪"valid" boolean for valid caster triangles.  
>  
> &emsp;&emsp;◆ <u>lightCam(lightR, scMin, scMax)</u> &emsp;➤ Constructs an orthographic/perspective light camera, framing the scene bounds.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"lightR" light parameters row. &emsp;★"scMin","scMax" scene bounding box corners.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"cop","u","v","fwd","umin","umax","vmin","vmax","ortho" light camera basis, frustum bounds, and projection flag.  
>  
> &emsp;&emsp;◆ <u>edgeFn(ax, ay, bx, by, px, py)</u> &emsp;➤ Evaluates the 2D edge function for shadow depth-map triangle rasterization.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"ax","ay","bx","by" edge endpoints. &emsp;★"px","py" pixel center coordinates.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪Signed 2D cross-product value(float).  
>  
> &emsp;&emsp;◆ <u>rastDepthMap(v0, v1, v2, matIds, mats, cop, u, v, fwd, umin, umax, vmin, vmax, ortho, mapSize, near=1e-3)</u> &emsp;➤ Reasterizes opaque geometry from a light's viewpoint into a 2D depth buffer[shadow map].  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"v0","v1","v2","matIds","mats" scene geometry and materials. &emsp;★"cop".."ortho" light camera parameters. &emsp;★"mapSize" shadow map resolution. &emsp;★"near" near clip distance.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"depMap" 2D light-space depth array(mapSize x mapSize).  
>  
> &emsp;&emsp;◆ <u>renShMap(v0, v1, v2, matIds, mats, lightR, mapSize=1024)</u> &emsp;➤ Computes scene bounds, builds light camera, and renders its shadow depth map.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"v0","v1","v2","matIds","mats" scene geometry and materials. &emsp;★"lightR" light parameters row. &emsp;★"mapSize" square shadow map resolution.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"depMap" depth map(mapSize x mapSize). &emsp;▪"lightCamer" light camera array.  
>  
> &emsp;&emsp;◆ <u>shwTstMap(p, n, lightR, depMap, lightCam, bias=0.02, pcf=1)</u> &emsp;➤ Tests whether a 3D surface point is lit by sampling a shadow map with slope-scaled bias and PCF filtering.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"p","n" world hit point and normal. &emsp;★"lightR" light row. &emsp;★"depMap","lightCam" shadow map and light camera. &emsp;★"bias" bias depth. &emsp;★"pcf" filter kernel width.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪Visibility factor between 0.0 (shadowed) and 1.0 (fully lit).  
>  
> &emsp;&emsp;◆ <u>shawRay(p, n, lightR, v0, v1, v2, minNode, maxNode, left, right, start, count, trigOrder)</u> &emsp;➤ Casts a BVH-accelerated shadow ray from a surface point toward a light source to test hard shadow visibility.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"p","n" world hit point and normal. &emsp;★"lightR" light row. &emsp;★v0, v1, v2, minNode, maxNode, left, right, start, count, trigOrder scene triangles and BVH arrays.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪0.0 if occluded, 1.0 if not.


> **8) glass.py**  
> &emsp;&emsp;◆ <u>world2eye(point, cop, u, v, fwd)</u> &emsp;➤ Transforms a 3D world-space point into camera eye-space coordinates.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"point" 3D world point. &emsp;★"cop" camera center of projection. &emsp;★"u","v","fwd" camera basis vectors.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"xe","ye","ze" eye-space coordinates.  
>  
> &emsp;&emsp;◆ <u>eye2screen(xe, ye, ze, d, umin, umax, vmin, vmax, width, height)</u> &emsp;➤ Projects eye-space coordinates onto 2D pixel screen space and computes inverse depth.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"xe","ye","ze" eye-space coordinates. &emsp;★"d" focal distance. &emsp;★"umin","umax","vmin","vmax" view window bounds. &emsp;★"width","height" screen resolution in pixels.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"sx","sy" pixel coordinates. &emsp;▪"diaZ" inverse depth.  
>  
> &emsp;&emsp;◆ <u>edgeFun(ax, ay, bx, by, px, py)</u> &emsp;➤ Evaluates the 2D signed edge function for barycentric coordinate calculation.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"ax","ay","bx","by" edge endpoints. &emsp;★"px","py" sample pixel coordinates.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪Signed 2D cross-product value.  
>  
> &emsp;&emsp;◆ <u>clipNearTrig(p0, p1, p2, n0, n1, n2, near)</u> &emsp;➤ Clips an eye-space triangle and its vertex normals against the camera near plane.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"p0","p1","p2" eye-space vertices. &emsp;★"n0","n1","n2" vertex normals. &emsp;★"near" near plane distance.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"out" output vertex count (0, 3, or 4). &emsp;▪"pOut" clipped vertices(4x3). &emsp;▪"nOut" interpolated normals(4x3).  
>  
> &emsp;&emsp;◆ <u>buildBsp(tris)</u> &emsp;➤ Recursively constructs a Binary Space Partitioning tree by splitting transparent triangles along pivot planes.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"tris" list of triangle tuples.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪Root dictionary node of the BSP tree.  
>  
> &emsp;&emsp;◆ <u>travBspBa2Fr(node, cop, outList)</u> &emsp;➤ Traverses a BSP tree in back-to-front painter's order relative to the camera position.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"node" current BSP tree node. &emsp;★"cop" camera position. &emsp;★"outList" accumulator list for ordered triangles.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪appends ordered triangles to outList.  
>  
> &emsp;&emsp;◆ <u>rasteriseTransparentOrdered(img, zbuf, v0, v1, v2, n0, n1, n2, matIds, mats, lights, Ia, camera, modeCode, bayerMat, seed)</u> &emsp;➤ Rasterizes transparent triangles using alpha blending (0), Bayer screen-door dithering (1), or stochastic alpha testing (2).  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"img","zbuf" color and depth buffers. &emsp;★"v0","v1","v2","n0","n1","n2" triangle vertices and normals. &emsp;★"matIds","mats","lights","Ia","camera" scene shading/camera data. &emsp;★"modeCode" blending mode int. &emsp;★"bayerMat" 4x4 dither matrix. &emsp;★"seed" RNG seed.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"img" updated color buffer.  
>  
> &emsp;&emsp;◆ <u>collectAbufferFragms(zbuf, v0, v1, v2, n0, n1, n2, matIds, mats, lights, Ia, camera, maxFrags=32)</u> &emsp;➤ Captures and shades all visible transparent fragments per pixel into fixed-capacity per-pixel A-buffer lists.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"zbuf" opaque depth buffer. &emsp;★"v0","v1","v2","n0","n1","n2" transparent geometry. &emsp;★"matIds","mats","lights","Ia","camera" scene data. &emsp;★"maxFrags" max fragments stored per pixel.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"fragDepth","fragColor","fragAlpha","fragCount" per-pixel fragment buffers.  
>  
> &emsp;&emsp;◆ <u>resolveAbuffer(img, fragDepth, fragColor, fragAlpha, fragCount)</u> &emsp;➤ Sorts collected A-buffer fragments back-to-front per pixel and composites them onto the image.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"img" color buffer. &emsp;★"fragDepth","fragColor","fragAlpha","fragCount" A-buffer arrays from collectAbufferFragms.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"img" composited final image buffer.  
>  
> &emsp;&emsp;◆ <u>renderTransp(img, zbuf, v0, v1, v2, n0, n1, n2, matIds, mats, lights, Ia, camera, method="bsp", seed=0)</u> &emsp;➤ Renders transparent geometry using the selected technique ("abuffer", "sorted", "bsp", "screen-door", or "stochastic").  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"img","zbuf" color/depth buffers. &emsp;★from "v0" to "n2","matIds","mats","lights","Ia","camera" scene data. &emsp;★"method" transparency algorithm name. &emsp;★"seed" random seed.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"img" updated color buffer. 


> **9) reasteriser.py**  
> &emsp;&emsp;◆ <u>reasteriseOpaque(v0, v1, v2, n0, n1, n2, matIds, mats, camera, width, height)</u> &emsp;➤ Rasterizes opaque triangles into G-buffers.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"v0","v1","v2","n0","n1","n2" triangle vertices and normals. &emsp;★"matIds","mats" material indices and table. &emsp;★"camera" camera parameters. &emsp;★"width","height" output resolution.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"zbuf","triBuf","posBuf","nBuf" per-pixel geometry buffers.  
>  
> &emsp;&emsp;◆ <u>shadeOpaqueBuffer(img, zbuf, triBuf, posBuf, normBuf, matIds, mats, lights, Ia, camera, shawMod, v0, v1, v2, nodeMin, nodeMax, left, right, start, count, trigOrder, depMaps, liCams, bias, pcf)</u> &emsp;➤ Shades visible opaque pixels from the G-buffers using raytraced or shadow-mapped visibility.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"img" output color buffer. &emsp;★from "zbuf" to "normBuf" G-buffers. &emsp;★from "matIds" to "camera" scene data. &emsp;★"shawMod" shadow mode. &emsp;★"v0"..."trigOrder" opaque BVH data. &emsp;★"depMaps","liCams","bias","pcf" shadow map data.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"img" shaded opaque image buffer.  
>  
> &emsp;&emsp;◆ <u>rastProjShaw(img, zbuf, sv0, sv1, sv2, camera, shadowColor, depthEps=2e-3)</u> &emsp;➤ Reasterizes planar-projected shadow triangles onto the image where they match the surface depth.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"img","zbuf" color and depth buffers. &emsp;★"sv0","sv1","sv2" projected shadow triangle vertices. &emsp;★"camera" camera array. &emsp;★"shadowColor" RGB shadow tint. &emsp;★"depthEps" depth comparison tolerance.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"img" image buffer with drawn planar shadows.  
>  
> &emsp;&emsp;◆ <u>findFloorPl(v0, v1, v2)</u> &emsp;➤ Finds an upward-facing horizontal ground plane located at the scene's minimum Y coordinate.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"v0","v1","v2" scene triangle vertices(Nx3).  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪Plane normal [0.0, 1.0, 0.0] and plane offset -minY.  
>  
> &emsp;&emsp;◆ <u>rasterise(v0, v1, v2, n0, n1, n2, matIds, mats, lights, camera, width, height, background, Ia, bvh=None, shadows="map", map_size=1024, bias=0.02, pcf=1, transparency="bsp", cull=True, seed=0)</u> &emsp;➤ Executes the full rasterization pipeline including culling, shadow maps, deferred opaque shading, and transparency.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"v0".."Ia" scene geometry, materials, lights, and camera. &emsp;★"bvh" optional BVH. &emsp;★"shadows","map_size","bias","pcf" shadow settings. &emsp;★"transparency" transparency mode. &emsp;★"cull" enable culling(bool). &emsp;★"seed" RNG seed.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪"img" rendered RGB image(HxWx3).  ▪"stats" dictionary of total and culled triangle counts.  



> **10) test_shadowMaps.py**  
> &emsp;&emsp;◆ <u>build_bvh(v0, v1, v2, accel)</u> &emsp;➤ Builds a contiguous BVH acceleration structure using SAH or median splitting, or returns None for brute-force.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"v0","v1","v2" scene triangle vertices(Nx3). &emsp;★"accel" acceleration mode ("brute", "median", or "sah").  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪ BVH numpy arrays.  
>  
> &emsp;&emsp;◆ <u>compute_metrics(ref_img, test_img, threshold=0.05)</u> &emsp;➤ Computes image comparison error metrics between a shadow-ray reference render and a shadow-map test render.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"ref_img" reference RGB image(H x W x 3). &emsp;★"test_img" test RGB image(H x W x 3). &emsp;★"threshold" per-pixel max channel difference threshold for mismatch percentage.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪Dictionary containing "mae", "rmse", "psnr", "max_err", "mismatch_pct", and "signed_diff".  
>  
> &emsp;&emsp;◆ <u>make_diff_heatmap(ref_img, test_img, scale=5.0)</u> &emsp;➤ Generates a false-color RGB error heatmap visualizing absolute pixel differences between two renders.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★"ref_img" reference RGB image. &emsp;★"test_img" test RGB image. &emsp;★"scale" error amplification multiplier.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪RGB heatmap image array.  
>  
> &emsp;&emsp;◆ <u>main()</u> &emsp;➤ Parses CLI flags, benchmarks shadow maps across map sizes, biases, and PCF filters against raytraced shadows, and exports CSV stats and images.  
> &emsp;&emsp;&emsp;&emsp;ARGUMENTS: &emsp;★reads CLI arguments.  
> &emsp;&emsp;&emsp;&emsp;RETURNS: &emsp;▪prints benchmark table and writes the PNG/CSV.  
