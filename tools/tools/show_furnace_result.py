'''
Shows the results from the furnace radiosity test.
'''

import os
import numpy as np
import matplotlib.pyplot as plt

from renderer.radiosity import (create_patches,compute_patch_properties,compute_form_factor_disc,solve_radiosity_full_matrix)

#Visibility function that says nothing blocks the rays.
def no_blocker(origin,direction,max_distance):
  return False

#Create a simple closed box from 12 triangles.
def create_furnace_box():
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
  flip_ids=[0, 1, 6, 7, 8, 9]
  triangles[flip_ids]=triangles[flip_ids][:, [0, 2, 1], :]

  #Return the triangles.
  return triangles

#Creates a simple camera looking into the box.
def create_simple_camera():
  #Camera position.
  position=np.array([0.5,0.5,2.0])
  #Camera looks towards the box centre.
  target=np.array([0.5,0.5,0.5])
  #Up direction
  up=np.array([0.0,1.0,0.0])

  #Return the camera data.
  return position,target,up

#Shows the furnace radiosity result.
def show_furnace_result():
  #Create the output folder.
  os.makedirs("output",exists_ok=True)
  #Create furnace box.
  triangles=create_furnace_box()

  #Every triangle is diffuse and becomes patches.
  material_ids=np.zeros(len(triangles),dtype=np.int64)
  patch_mask=np.ones(len(triangles),dtype=bool)

  #Split the triangles into patches.
  patch_vertices,patch_material_ids,source_triangle_ids=create_patches(triangles,material_ids,patch_mask,patch_size=0.25)

  #Calculate the patch properties.
  centres,areas,normals=compute_patch_properties(patch_vertices)

  #NUmber of patches.
  patch_count=len(centres)

  #Every patch emits light.
  emissions=np.ones((patch_count,3))

  #Every patch reflectes half of the incoming light.
  reflectances=np.full((patch_count,3),0.5)

  #Create the form factor matrix.
  form_factors=np.zeros((patch_count,patch_count))

  #Calculate the form factors.
  for i in range(patch_count):
    for j in range(patch_count):
      #A patch does not send light to itself.
      if i==j:
        continue
      #Calculate the form factor.
      form_factors[i,j]=compute_form_factor_disc(centres[i],normals[i],areas[i],centres[j],normals[j],areas[j],no_blocker)

  #Solve the radiosity.
  radiosity=solve_radiosity_full_matrix(emissions,reflectances,areas,form_factors)

  #Print the result.
  print(f"Patch count: {patch_count}")
  print(f"Mean radiosity: {np.mean(radiosity):.4f}")
  print(f"Expected radiosity: 2.0")

  #Create a simple camera.
  camera=create_simple_camera()

  #Show the patch colours with matplotlib.
  plt.figure(figsize=(6,6))
  plt.scatter(
    centres[:,0],
    centres[:,2],
    c=np.clip(radiosity[:,0],0.0,1.0),
    cmap="gray",
    s=20
  )
  plt.title("Furnace radiosity result")
  plt.xlabel("x")
  plt.ylabel("z")
  plt.axis("equal")
  plt.savefig("output/furnace_result.png",dpi=150)
  plt.close()

  #Return the radiosity result.
  return radiosity
#Run the demo.
if __name__=="__main__":
  show_furnace_result()
