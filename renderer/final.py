from renderer.materials import KD,KR,KT,EMISSION #the places in a material row where each value starts
from renderer.radiosity import compute_patch_properties,create_patches, compute_form_factor_disc,separate_direct_light,solve_radiosity_progressive #Katerina's radiosity functions
import numpy as np
from renderer.bvh_sah import build_bvh_sah
from renderer.bvh_walk import bvh_any_hit

from numba import njit
from renderer import materials as Mt
from renderer.vecmath import dot3
from renderer.shading import material_kd
from renderer.raytracer import prepare_scene,scene_nearest,direct_light_with_soft_shadows,_unit,_cross,_reflect,glossy_direction,EPS,STACK_SIZE


from numba import prange
from renderer import camera as C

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


@njit(cache=True)
def shade_final_hit(ray_origin,ray_direction,time,max_depth,min_weight,background,
                    glossy,light_samples,light_jitter,
                    materials,lights,N0,N1,N2,material_ids,
                    V0,V1,V2,ns,accel,
                    s_nmin,s_nmax,s_left,s_right,s_start,s_count,s_order,
                    m_nmin,m_nmax,m_left,m_right,m_start,m_count,m_order,
                    m_vel,tri_off,node_off,order_off,patch_id,bounced_light):
    #the colour of one camera ray in the final frame (a copy of Elisavet's trace with some changes)
    #1.no ambient light because the bounced light of the radiosity replaces it
    #2.a diffuse patch gets direct light (ray tracer)+bounced light (radiosity)
    #mirrors and glass work like in the ray tracer - they send a reflected or refracted ray

    #numba can not call a function inside itself so the rays still to follow wait in a stack (a list of arrays)
    #every ray in the stack has: where it starts,where it goes,how much it counts (weight) and how many bounces it did (depth)
    stack_origin=np.empty((STACK_SIZE,3))
    stack_direction=np.empty((STACK_SIZE,3))
    stack_weight=np.empty(STACK_SIZE)
    stack_depth=np.empty(STACK_SIZE,np.int64)

    #the first ray is the camera ray:it counts fully (weight 1) and has 0 bounces
    stack_origin[0]=ray_origin
    stack_direction[0]=ray_direction
    stack_weight[0]=1.0
    stack_depth[0]=0
    top=1 #how many rays are in the stack
    colour=np.zeros(3) #the (r,g,b) colour of the pixel we add to it the colour of every ray

    while top>0:
        #take the last ray out of the stack
        top-=1
        origin=stack_origin[top].copy()
        direction=stack_direction[top].copy()
        weight=stack_weight[top]
        depth=stack_depth[top]

        #the nearest triangle the ray hits (my bvh through Elisavet's scene_nearest)
        t,triangle,u,v=scene_nearest(origin,direction,np.inf,time,V0,V1,V2,ns,accel,
                                     s_nmin,s_nmax,s_left,s_right,s_start,s_count,s_order,
                                     m_nmin,m_nmax,m_left,m_right,m_start,m_count,m_order,
                                     m_vel,tri_off,node_off,order_off)
        #the ray hits nothing:it gets the background colour
        if triangle<0:
            colour+=weight*background
            continue

        hit_point=origin+t*direction #where the ray hits the triangle

        #face_normal:the normal of the flat triangle
        #normal the smooth normal, mixed from the 3 corner normals with u,v (for curved objects like the teapot)
        face_normal=_unit(_cross(V1[triangle]-V0[triangle],V2[triangle]-V0[triangle]))
        normal=_unit((1.0-u-v)*N0[triangle]+u*N1[triangle]+v*N2[triangle])
        to_eye=-direction #from the hit point back to where the ray came from

        #if we see the back side of the triangle we turn both normals to face us
        front=dot3(face_normal,to_eye)>0.0
        if not front:
            face_normal=-face_normal
            normal=-normal

        #the material of the triangle
        material=material_ids[triangle]
        kd=material_kd(materials,material,hit_point) #diffuse colour (for a checker floor it depends on the hit point)
        ks=materials[material,Mt.KS:Mt.KS+3] #shiny highlight colour
        shininess=materials[material,Mt.M] #how small the highlight is

        #the colour at the hit point (before mirrors and glass)
        local_colour=np.zeros(3)

        #light that the surface gives out itself (only the light panel), only from its front side
        if front:
            local_colour+=materials[material,Mt.EMISSION:Mt.EMISSION+3]

       

        #direct light from the lights with soft shadows (Elisavet's ray tracer)
        local_colour+=direct_light_with_soft_shadows(
            hit_point,normal,to_eye,kd,ks,shininess,lights,light_samples,light_jitter,time,
            V0,V1,V2,ns,accel,
            s_nmin,s_nmax,s_left,s_right,s_start,s_count,s_order,
            m_nmin,m_nmax,m_left,m_right,m_start,m_count,m_order,
            m_vel,tri_off,node_off,order_off)

        #a diffuse patch also gets the light that bounced off the other walls (radiosity)
        #it already has the colour of the patch (kd) inside so we do not multiply it by kd again
        patch=patch_id[triangle] #which patch the ray hit (-1=mirror or glass)
        if patch>=0:
            local_colour+=bounced_light[patch]

        #a reflected ray counts less than the camera ray, so we multiply by its weight
        colour+=weight*local_colour

        #too many bounces: we stop following this ray
        if depth>=max_depth:
            continue

        reflect_amount=materials[material,Mt.KR] #how much of a mirror it is (0=not a mirror)
        refract_amount=materials[material,Mt.KT] #how much of glass it is (0=not glass)

        #MIRROR:a new reflected ray goes into the stack (only if it still counts enough and the stack is not full)
        if reflect_amount>0.0 and weight*reflect_amount>=min_weight and top<STACK_SIZE:
            reflected=_reflect(direction,normal) #the mirror direction
            gloss=materials[material,Mt.GLOSS]
            if glossy and gloss>0.0: #a glossy surface: the reflection is a bit blurry
                reflected=glossy_direction(reflected,face_normal,gloss)
            stack_origin[top]=hit_point+EPS*face_normal #start a tiny bit outside the surface (so it does not hit itself)
            stack_direction[top]=reflected
            stack_weight[top]=weight*reflect_amount
            stack_depth[top]=depth+1
            top+=1

        #GLASS:a new refracted ray (bent by the glass) goes into the stack
        if refract_amount>0.0 and weight*refract_amount>=min_weight and top<STACK_SIZE:
            ior=materials[material,Mt.IOR] #index of refraction (how much the glass bends the light)
            #entering the glass: air/glass, leaving it: glass/air
            if front:
                eta=1.0/ior
            else:
                eta=ior
            cos_in=-dot3(direction,normal) #cosine of the angle between the ray and the normal
            k=1.0-eta*eta*(1.0-cos_in*cos_in) #Snell's law, if it is negative the ray can not leave the glass
            if k<0.0:
                #total internal reflection: the ray is reflected back inside like a mirror
                stack_origin[top]=hit_point+EPS*face_normal
                stack_direction[top]=_reflect(direction,normal)
            else:
                #the refracted (bent) direction, it starts a tiny bit inside the surface
                refracted=eta*direction+(eta*cos_in-np.sqrt(k))*normal
                stack_origin[top]=hit_point-EPS*face_normal
                stack_direction[top]=_unit(refracted)
            stack_weight[top]=weight*refract_amount
            stack_depth[top]=depth+1
            top+=1

    return colour




@njit(cache=True,parallel=True)
def render_final_kernel(width,height,camera,spp,jitter,glossy,use_lens,use_motion,
                        light_samples,light_jitter,seed,max_depth,min_weight,background,
                        materials,lights,N0,N1,N2,material_ids,
                        V0,V1,V2,ns,accel,
                        s_nmin,s_nmax,s_left,s_right,s_start,s_count,s_order,
                        m_nmin,m_nmax,m_left,m_right,m_start,m_count,m_order,
                        m_vel,tri_off,node_off,order_off,patch_id,bounced_light):
    #draws the whole final image (a copy of Elisavet's render_kernel that calls shade_final_hit instead of trace)
    #every pixel shoots spp x spp rays and its colour is the average of their colours
    #returns the image as an array (height,width,3) with the (r,g,b) of every pixel

    image=np.zeros((height,width,3)) #black image at the start
    rays_per_pixel=spp*spp #for --spp 4: 4x4=16 rays in every pixel

    #prange:the rows of the image are shared between the cores and run at the same time
    for row in prange(height):
        np.random.seed(seed+row) #same random numbers every run, so the same image every time (Appendix E)
        for column in range(width):
            pixel_colour=np.zeros(3) #we add the colour of every ray of this pixel here
            #a grid of spp x spp small cells inside the pixel, one ray through each cell
            for cell_x in range(spp):
                for cell_y in range(spp):
                    #where inside the pixel the ray goes (with --jitter at a random spot of its cell)
                    x,y=C.sample_position(column,row,cell_x,cell_y,spp,jitter)
                    ray_origin,ray_direction=C.generate_pixel_ray(camera,x,y,width,height)

                    #depth of field:if the camera has a lens (aperture>0) the ray starts from a random spot of the lens
                    if use_lens and camera[C.APERTURE]>0.0:
                        ray_origin,ray_direction=C.depth_of_field_ray(camera,ray_direction,np.random.random(),np.random.random())

                    #motion blur: if the shutter is open for some time the ray gets a random time (moving objects are in another place)
                    time=camera[C.T0]
                    if use_motion and camera[C.T1]>camera[C.T0]:
                        time=C.ray_time(camera,np.random.random())

                    #the colour of this ray (direct light+bounced light, mirrors and glass)
                    pixel_colour+=shade_final_hit(ray_origin,ray_direction,time,max_depth,min_weight,background,
                                                  glossy,light_samples,light_jitter,
                                                  materials,lights,N0,N1,N2,material_ids,
                                                  V0,V1,V2,ns,accel,
                                                  s_nmin,s_nmax,s_left,s_right,s_start,s_count,s_order,
                                                  m_nmin,m_nmax,m_left,m_right,m_start,m_count,m_order,
                                                  m_vel,tri_off,node_off,order_off,patch_id,bounced_light)

            #the pixel gets the average colour of its rays
            image[row,column]=pixel_colour/rays_per_pixel
    return image


def render_final(scene,spp,jitter,light_samples,patch_size,tolerance,seed,accel,max_depth):
    #makes the final frame: radiosity for the bounced light, then ray tracing for everything else
    #scene:the dict from loadScene
    #spp:spp x spp rays per pixel, jitter: random spot inside each cell of the pixel
    #light_samples:light_samples x light_samples shadow rays to the area light (soft shadows)
    #patch_size:how big the patches are, tolerance: when the radiosity stops (1%=0.01)
    #seed:the start of the random numbers (same seed gives the same image)

    #1 the radiosity gives the bounced light of every patch
    patches,patch_material_ids,source_triangle_ids,bounced_light,is_patch,normals=separate_direct_and_bounced_light(scene,patch_size,tolerance)

    #2 the room made of patches (+ the mirror and glass triangles)
    patch_scene=build_patch_scene(scene,patches,patch_material_ids,source_triangle_ids,is_patch,normals)

    #Elisavet's prepare_scene: the bvh trees of the patch room (and patch_id in the same order as the triangles)
    trees=prepare_scene(patch_scene,accel)

    #how many times a ray can bounce off mirrors and glass
    #if the user did not give --max-depth (None) we use the one of the scene
    if max_depth is None:
        max_depth=scene["max_depth"]
    
    
    #3 for every pixel we draw the image
    #glossy,use_lens,use_motion are True: everything on, like the distributed mode
    #accel:brute, median or sah (which way to find the hits), max_depth:how many bounces (None=the scene's)
    image=render_final_kernel(int(scene["width"]),int(scene["height"]),scene["camera"],
                              int(spp),bool(jitter),True,True,True,
                              int(light_samples),bool(jitter),int(seed),int(max_depth),float(scene["min_weight"]),
                              np.asarray(scene["background"],np.float64),
                              scene["materials"],scene["lights"],trees["n0"],trees["n1"],trees["n2"],trees["mat_id"],
                              trees["v0"],trees["v1"],trees["v2"],trees["ns"],trees["accel"],
                              trees["s_nmin"],trees["s_nmax"],trees["s_left"],trees["s_right"],trees["s_start"],trees["s_count"],trees["s_order"],
                              trees["m_nmin"],trees["m_nmax"],trees["m_left"],trees["m_right"],trees["m_start"],trees["m_count"],trees["m_order"],
                              trees["m_vel"],trees["tri_off"],trees["node_off"],trees["order_off"],
                              trees["patch_id"],bounced_light)
    return image
