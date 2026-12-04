'''
Measures how radiosity changes with patch size,form factor method and shots
'''
import time
import os
import numpy as np
import matplotlib.pyplot as plt

from renderer.radiosity import (create_patches,compute_patch_properties,compute_form_factor_disc,compute_form_factor_rays,solve_radiosity_full_matrix,solve_radiosity_progressive)

#Visibility function that says nothing blocks the rays.
def no_blocker(origin,direction,max_distance):
  return False

#Create a simple closed box for the benchmark.
def create_box_triangles():
  #Box corners.
  min_corner=np.array([0.0,0.0,0.0])
  max_corner=np.array([1.0,1.0,1.0])

  #Create the 12 triangles for the box.
  triangles=[]

  #Bottom face.
  triangles.append(np.array([
                   [0.0,0.0,0.0],
                   [1.0,0.0,0.0],
                   [1.0,0.0,1.0]
                   ])
  )
  triangles.append(np.array([
                   [0.0,0.0,0.0],
                   [1.0,0.0,1.0],
                   [0.0,0.0,1.0]
                   ])
                  )
  #Top face.
  triangles.append(np.array([
                   [0.0,1.0,0.0],
                   [1.0,1.0,0.0],
                   [1.0,1.0,1.0]
                   ])
                  )
  triangles.append(np.array([
                   [0.0,1.0,0.0],
                   [1.0,1.0,1.0],
                   [0.0,1.0,1.0]
                   ])
                  )  
  #Front face.
  triangles.append(np.array([
                   [0.0,0.0,0.0],
                   [1.0,0.0,0.0],
                   [1.0,1.0,0.0]
                   ])
                  )
  triangles.append(np.array([
                   [0.0,0.0,0.0],
                   [1.0,1.0,0.0],
                   [0.0,1.0,0.0]
                   ])
                  )
  #Back face.
  triangles.append(np.array([
                   [0.0,0.0,1.0],
                   [1.0,0.0,1.0],
                   [1.0,1.0,1.0]
                   ])
                  )  
  triangles.append(np.array([
                   [0.0,0.0,1.0],
                   [1.0,1.0,1.0],
                   [0.0,1.0,1.0]
                   ])
                  )  
  #Left face.
  triangles.append(np.array([
                   [0.0,0.0,0.0],
                   [0.0,1.0,0.0],
                   [0.0,1.0,1.0]
                   ])
                  )  
  triangles.append(np.array([
                   [0.0,0.0,0.0],
                   [0.0,1.0,1.0],
                   [0.0,0.0,1.0]
                   ])
                  )
  #Right face.
  triangles.append(np.array([
                   [1.0,0.0,0.0],
                   [1.0,1.0,0.0],
                   [1.0,1.0,1.0]
                   ])
                  )
  triangles.append(np.array([
                   [1.0,0.0,0.0],
                   [1.0,1.0,1.0],
                   [1.0,0.0,1.0]
                   ])
                  )
  #Convert triangles to a numpy array.
  triangles=np.asarray(triangles,dtype=np.float64)
  #Point all box normals inward.
  flip_ids=[0, 1, 6, 7, 10, 11]
  triangles[flip_ids]=triangles[flip_ids][:,[0,2,1],:]

  #Return the triangles.
  return triangles

#Calculates the form-factor matrix using the disc method.
def calculate_disc_form_factors(patch_vertices,centres,areas,normals):
  #Number of patches.
  patch_count=len(centres)

  #Start with zero form factors.
  form_factors=np.zeros((patch_count,patch_count))

  #Calculate every pair of patches.
  for i in range(patch_count):
    for j in range(patch_count):
      #A patch does not send light to itself.
      if i==j:
        continue

      form_factors[i,j]=compute_form_factor_disc(centres[i],normals[i],areas[i],centres[j],normals[j],areas[j],no_blocker)
      
  #Return the form-factor matrix.
  return form_factors

#Calculates the form-factor matrix using ray shooting.
def calculate_ray_form_factors(patch_vertices,normals,ray_count,nearest_hit,triangle_to_patch):
  #Number of patches.
  patch_count=len(patch_vertices)

  #Start with zero form factors.
  form_factors=np.zeros((patch_count,patch_count))

  #Shoot rays from every patch.
  for i in range(patch_count):
    form_factors[i]=compute_form_factor_rays(i,patch_vertices,normals,ray_count,nearest_hit,triangle_to_patch,seed=i)

  #Return the form-factor matrix.
  return form_factors

#Runs one radiosity benchmark.
def run_benchmark(patch_size,form_factor_method,shots,ray_count=64):
  #Create the box triangles.
  triangles=create_box_triangles()

  #Every triangle is diffuse and becomes patches.
  material_ids=np.zeros(len(triangles),dtype=np.int64)
  patch_mask=np.ones(len(triangles),dtype=bool)

  #Split the triangles into patches.
  patch_vertices,patch_material_ids,source_triangle_ids=create_patches(triangles,material_ids,patch_mask,patch_size)

  #Calculate the patch properties.
  centres,areas,normals=compute_patch_properties(patch_vertices)

  #Number of patches.
  patch_count=len(centres)

  #Every patch emits light.
  emissions=np.ones((patch_count,3))

  #Every patch reflects half of the incoming light.
  reflectances=np.full((patch_count,3),0.5)

  #Start timing the form factors.
  start_time=time.perf_counter()

  #Calculate the form factors.
  if form_factor_method=="disc":
    form_factors=calculate_disc_form_factors(patch_vertices,centres,areas,normals)
  else:
    #The ray method needs the renderer's nearest-hit adapter.
    raise ValueError("The ray method needs nearest_hit and triangle_to_patch")

  #Calculate the form-factor time.
  form_factor_time=time.perf_counter()-start_time

  #Start timing the solver.
  solver_start_time=time.perf_counter()

  #Solve radiosity with the full matrix.
  #radiosity=solve_radiosity_full_matrix(emissions,reflectances,areas,form_factors)

  #Solve radiosity with the chosen solver.
  if shots is None:
    #Solve radiosity with the full matrix.
    radiosity=solve_radiosity_full_matrix(emissions,reflectances,areas,form_factors)
  else:
    #Return one form-factor row for the progressive solver.
    def compute_form_factor_row(patch_index):
      return form_factors[patch_index]

    #Solve radiosity with progressive refinement.
    radiosity=solve_radiosity_progressive(emissions,reflectances,areas,compute_form_factor_row,tolerance=0.0,max_shots=shots)
  
  #Calculate the solver time.
  solver_time=time.perf_counter()-solver_start_time

  #Find the error from the exact furnace answer.
  error=np.mean(np.abs(radiosity-2.0))

  #Return the benchmark result.
  return {
      "patch_size":patch_size,
      "form_factor_method":form_factor_method,
      "shots":shots,
      "patch_count":patch_count,
      "form_factor_time":form_factor_time,
      "solver_time":solver_time,
      "error":error
  }

#Runs all benchmarks and saves a table and a plot.
def benchmark_radiosity():
  #Create the output folder.
  os.makedirs("output",exist_ok=True)

  #Store every benchmark result.
  results=[]

  #Patch sizes for the first measurement.
  patch_sizes=[0.5,0.25,0.125]

  #Measure the effect of patch size using disc form factors.
  for patch_size in patch_sizes:
    result=run_benchmark(patch_size,"disc",shots=None)
    results.append(result)

    print(
      f"patch_size={patch_size}, "
      f"patches={result['patch_count']}, "
      f"form_factors={result['form_factor_time']:.3f}s, "
      f"solver={result['solver_time']:.3f}s, "
      f"error={result['error']:.4f}"
    )

  #Use one patch size for the other measurements.
  patch_size=0.25

  #Measure the effect of the form-factor method.
  #The ray method needs nearest_hit and triangle_to_patch from the renderer.
  #result=run_benchmark(patch_size,"rays",shots=None,ray_count=256)
  #results.append(result)

  #Number of progressive shots to test.
  shot_counts=[1,5,10,25,50,100]

  #Measure the effect of progressive shots.
  for shots in shot_counts:
    result=run_benchmark(patch_size,"disc",shots=shots)
    results.append(result)

    print(
      f"shots={shots}, "
      f"solver={result['solver_time']:.3f}s, "
      f"error={result['error']:.4f}"
    )

  #Create a CSV table with all results.
  with open("output/benchmark_radiosity.csv","w") as file:
    file.write("patch_size,form_factor_method,shots,patch_count,form_factor_time,solver_time,error\n")

    for result in results:
      file.write(
        f"{result['patch_size']},"
        f"{result['form_factor_method']},"
        f"{result['shots']},"
        f"{result['patch_count']},"
        f"{result['form_factor_time']:.6f},"
        f"{result['solver_time']:.6f},"
        f"{result['error']:.6f}\n"
      )

  #Create a plot for the patch-size results.
  patch_counts=[result["patch_count"] for result in results[:len(patch_sizes)]]
  patch_errors=[result["error"] for result in results[:len(patch_sizes)]]

  plt.figure()
  plt.plot(patch_counts,patch_errors,marker="o")
  plt.xlabel("Number of patches")
  plt.ylabel("Mean absolute error from B = 2")
  plt.title("Radiosity accuracy against patch count")
  plt.grid(True)
  plt.savefig("output/benchmark_patch_size.png",dpi=150)
  plt.close()

  #Create a plot for the progressive-shot results.
  shot_results=results[len(patch_sizes):]
  shots=[result["shots"] for result in shot_results]
  shot_errors=[result["error"] for result in shot_results]

  plt.figure()
  plt.plot(shots,shot_errors,marker="o")
  plt.xlabel("Number of progressive shots")
  plt.ylabel("Mean absolute error from B = 2")
  plt.title("Radiosity accuracy against progressive shots")
  plt.grid(True)
  plt.savefig("output/benchmark_shots.png",dpi=150)
  plt.close()

  #Return all benchmark results.
  return results

#Run the benchmark when this file is executed.
if __name__=="__main__":
  benchmark_radiosity()
