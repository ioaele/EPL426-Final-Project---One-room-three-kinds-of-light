from renderer.materials import KD,KR,KT,EMISSION #the places in a material row where each value starts
from renderer.radiosity import compute_patch_properties,create_patches, compute_form_factor_disc,separate_direct_light,solve_radiosity_progressive #Katerina's radiosity functions
import numpy as np
from renderer.bvh_sah import build_bvh_sah
from renderer.bvh_walk import bvh_any_hit
def separate_direct_and_bounced_light(scene,patch_size,tolerance):
    #solves the radiosity of the room and keeps only the bounced light of each patch
    #bounced=total light-direct light (the direct light is drawn by the ray tracer)

    #getting the triangles of the room as one array with shape (T,3,3)
    v0=scene["v0"]
    v1=scene["v1"]
    v2=scene["v2"] #each row is the 3 corners of a triangle
    triangles=np.stack((v0,v1,v2),axis=1)
    material_ids = scene["material_id"]
    materials = scene["materials"]
    
    is_patch=np.zeros(len(triangles),dtype=bool) #False for every triangle at the start
    
    #find out which triangles become patches (only the diffuse ones no mirror -kr no glass -kt)
    for i in range(len(triangles)): 
        material=material_ids[i] 
        is_patch[i]=(materials[material,KR]==0 and materials[material,KT]==0) #True if it is diffuse


    #splitting the diffuse triangles into small patches (from Katerina)
    patches,patch_material_ids,source_triangle_ids=create_patches(triangles,material_ids,is_patch,patch_size)
    centres,areas,normals=compute_patch_properties(patches) #the centre, area and normal of every patch

    emissions=np.zeros((len(patches),3)) #3 numbers (r,g,b) for every patch
    reflectances=np.zeros((len(patches),3))
    
    #collecting how much light each patch emmits and how much it bounces back (ρ)
    for patch in range(len(patches)):
        material=patch_material_ids[patch] #the row of the patch's material in the materials table
        emissions[patch]=materials[material,EMISSION:EMISSION+3]     #the (r,g,b) light (+3) it gives out (only a light source is not 0)
        reflectances[patch]=materials[material,KD:KD+3] #the (r,g,b) part (+3) of the light it bounces back


    #a BVH for the visibility rays
    #the triangles that can stand between two patches and block the light=all the patches+the mirror and glass triangles (not patches but still in the room)
    #visibility_triangles=patches+the triangles where is_patch is False

    visibility_triangles=np.concatenate((patches,triangles[is_patch==False]),axis=0)
    v0_vis=visibility_triangles[:,0] 
    v1_vis=visibility_triangles[:,1] 
    v2_vis=visibility_triangles[:,2]

    tree=build_bvh_sah(v0_vis,v1_vis,v2_vis) #my bvh (sah) of the visibility triangles

    #found out if there is something in the way between the two patches (True=blocked False=the light gets through)
    #Katerina's code gives only start,direction,tmax so i added the triangles and the tree for my bvh_any_hit
    def any_hit(start,direction,tmax):
        return bvh_any_hit(start,direction,v0_vis,v1_vis,v2_vis,1e-4,tmax,*tree)


    #form factor: how much of patch i's light reaches every other patch j (one number for every j)
    #Katerina's solvers call it for the patch they want to shoot
    def compute_form_factor_row(i):
        form_factors=np.zeros(len(patches)) 
        for j in range(len(patches)):
            if j!=i: 
                form_factors[j]=compute_form_factor_disc(centres[i],normals[i],areas[i],
        centres[j],normals[j],areas[j],any_hit)
        return form_factors

    #the two radiosity solutions (Katerina)
    direct_light=separate_direct_light(emissions,reflectances,areas,compute_form_factor_row) #light that comes straight from the light panel
    total_light=solve_radiosity_progressive(emissions,reflectances,areas,compute_form_factor_row,tolerance) #direct light+all the bounces

    #"the total radiosity minus the direct part, which you recorded after the panel’s first shot"
    bounced_light=total_light-direct_light #only the light that came from other surfaces

    #a very small negative number can come out from rounding so we make it 0 
    bounced_light=np.maximum(bounced_light,0)

    return patches,patch_material_ids,source_triangle_ids,bounced_light,is_patch,normals




def build_patch_scene(scene,patches,patch_material_ids,source_triangle_ids,is_patch,normals):

    #the triangles that stay the same (mirror and glass) - is_patch=False
    keep=is_patch==False

    #the corners of the the patches and the mirror/glass triangles
    new_v0=np.concatenate((patches[:,0],scene["v0"][keep]))
    new_v1=np.concatenate((patches[:,1],scene["v1"][keep]))
    new_v2=np.concatenate((patches[:,2],scene["v2"][keep]))

    
    #the normals from compute_patch_properties of the patches (one face normal) and the mirror/glass triangles
    new_n0=np.concatenate((normals,scene["n0"][keep]))
    new_n1=np.concatenate((normals,scene["n1"][keep]))
    new_n2=np.concatenate((normals,scene["n2"][keep]))

    #a patch takes the material and velocity of the triangle it came from (source_triangle_ids)
    new_material_id=np.concatenate((patch_material_ids,scene["material_id"][keep]))
    new_velocities=np.concatenate((scene["velocities"][source_triangle_ids],scene["velocities"][keep]))

    #the patches get their own number (0,1...) 
    patch_numbers=np.arange(len(patches))

    #the mirror and glass triangles get -1 (not a patch)
    number_of_kept=np.sum(is_patch==False) #how many mirror and glass triangles there are
    kept_numbers=np.full(number_of_kept,-1) #-1 for each one of them

    #concatenate the patches and the mirror and glass triangles patch ids 
    patch_id=np.concatenate((patch_numbers,kept_numbers))
   
    new_scene=dict(scene) #a copy, so the original scene stays the same 
    new_scene["v0"]=new_v0
    new_scene["v1"]=new_v1
    new_scene["v2"]=new_v2
    new_scene["n0"]=new_n0
    new_scene["n1"]=new_n1
    new_scene["n2"]=new_n2
    new_scene["material_id"]=new_material_id
    new_scene["velocities"]=new_velocities
    new_scene["patch_id"]=patch_id 
 
    return new_scene