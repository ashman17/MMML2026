import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import facing_gt as FG
items = FG.needed()
for key in [("i8c", "h8-test-046"), ("i8v2", "h8r-test-007"), ("i8v2", "h8r-test-025"), ("i8c", "h8-test-028"), ("i8v2", "h8r-test-026")]:
    it = items[key]; sc = it["source"]["scene"]; i = it["source"]["instance_ids"]["C"]
    d = FG.OUT / sc / "_detail/mesh"
    Rb = FG.h5(d / "metadata_semantic_instance_bounding_box_object_aligned_2d_orientations.hdf5")[i]
    ext = FG.h5(d / "metadata_semantic_instance_bounding_box_object_aligned_2d_extents.hdf5")[i]
    (c1, f1), _ = FG.cams_of(it)
    R1, C1, mpu = FG.hs_cam(sc, c1, f1)
    np.set_printoptions(precision=3, suppress=True)
    print(key, it["spec"]["premise"], "ext*mpu", ext * mpu)
    print(" Rb\n", Rb)
    print(" cols in cv1:", [(FG.GL2CV @ R1.T @ Rb[:, j]).round(2).tolist() for j in range(3)])
    print(" rows in cv1:", [(FG.GL2CV @ R1.T @ Rb[j]).round(2).tolist() for j in range(3)])
