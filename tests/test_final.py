#tests for the final frame 
#they check the things most likely to go wrong when we join the radiosity and the ray tracer
# source .venv/bin/activate
# pytest tests/test_final.py -v
import numpy as np
from renderer.loadScene import loadScene
from renderer.raytracer import prepare_scene
from renderer.final import separate_direct_and_bounced_light,build_patch_scene,render_final

#big patches (2.0 instead of 0.6) so the radiosity takes about 2 seconds and not 40
PATCH_SIZE=2.0
TOLERANCE=0.01

def make_patch_room():
    #the cornell room, its radiosity and its patch version 
    scene=loadScene("project-files/scenes/cornell.json")
    patches,patch_material_ids,source_triangle_ids,bounced_light,is_patch,normals=separate_direct_and_bounced_light(scene,PATCH_SIZE,TOLERANCE)
    patch_scene=build_patch_scene(scene,patches,patch_material_ids,source_triangle_ids,is_patch,normals)
    return scene,patches,bounced_light,is_patch,patch_scene


#TESTING separate_direct_and_bounced_light
def test_bounced_light_is_not_negative():
    scene,patches,bounced_light,is_patch,patch_scene=make_patch_room()
    #one (r,g,b) for every patch
    assert bounced_light.shape==(len(patches),3)
    #light can not be negative
    assert np.all(bounced_light>=0)
    #the room is closed so some light must bounce off the walls
    assert bounced_light.max()>0


#TESTING build_patch_scene
def test_patch_scene_has_the_same_number_everywhere():
    #every key must have one row for every triangle:the patches+the mirror and glass triangles
    scene,patches,bounced_light,is_patch,patch_scene=make_patch_room()
    triangles=len(patches)+np.sum(is_patch==False)
    for key in ["v0","v1","v2","n0","n1","n2","material_id","velocities","patch_id"]:
        assert len(patch_scene[key])==triangles


def test_patch_id_numbers():
    #the patches come first with numbers 0,1,.. and the mirror and glass triangles get -1
    scene,patches,bounced_light,is_patch,patch_scene=make_patch_room()
    patch_id=patch_scene["patch_id"]
    assert list(patch_id[:len(patches)])==list(range(len(patches)))
    assert np.all(patch_id[len(patches):]==-1)


def test_original_scene_does_not_change():
    #build_patch_scene makes a copy so the scene of the other modes stays the same
    scene,patches,bounced_light,is_patch,patch_scene=make_patch_room()
    assert "patch_id" not in scene
    assert len(scene["v0"])==len(is_patch)


#TESTING patch_id after Elisavet's prepare_scene
def test_patch_id_follows_the_triangles():
    #prepare_scene puts the moving triangles last so patch_id must move with them
    #if it does not, a ray would get the bounced light of another patch
    scene,patches,bounced_light,is_patch,patch_scene=make_patch_room()
    trees=prepare_scene(patch_scene)
    for triangle in range(len(trees["v0"])):
        patch=trees["patch_id"][triangle]
        if patch>=0:
            #the triangle must have the same first corner as its patch
            assert np.all(trees["v0"][triangle]==patches[patch][0])


#TESTING render_final
def test_small_final_image():
    #a small 16x16 image (right size,no negative colours and no nan)
    scene=loadScene("project-files/scenes/cornell.json")
    scene["width"]=16
    scene["height"]=16
    image=render_final(scene,1,False,1,PATCH_SIZE,TOLERANCE,0,"sah",None)
    assert image.shape==(16,16,3)
    assert np.all(image>=0)
    assert not np.any(np.isnan(image))
