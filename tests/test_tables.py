import json
from PIL import Image
from driveforge.datasets import prepare


def test_native_tables(tmp_path):
    root=tmp_path/"v1.0-mini"
    root.mkdir()
    Image.new("RGB",(100,100)).save(tmp_path/"fixture.jpg")
    pose=dict(token="pose",rotation=[1,0,0,0],translation=[0,0,0])
    tables=dict(ego_pose=[pose],sensor=[dict(token="sensor",channel="CAM_FRONT")],
        calibrated_sensor=[dict(pose,sensor_token="sensor",camera_intrinsic=[[90,0,50],[0,90,50],[0,0,1]])],
        instance=[dict(token="instance",category_token="car")],category=[dict(token="car",name="vehicle.car")],
        sample=[],sample_data=[],sample_annotation=[])
    for k in "abc":
        tables["sample"].append(dict(token=k,scene_token=k))
        tables["sample_data"].append(dict(token=k,is_key_frame=True,calibrated_sensor_token="pose",
            ego_pose_token="pose",sample_token=k,timestamp=1,filename="fixture.jpg",width=100,height=100))
        tables["sample_annotation"].append(dict(pose,token=k,translation=[0,0,10],size=[2,2,2],
            instance_token="instance",visibility_token="3",sample_token=k))
    for name,data in tables.items():
        (root/(name+".json")).write_text(json.dumps(data))
    frames=prepare(dict(root=tmp_path,version=root.name,cameras=["CAM_FRONT"],classes=["car"],seed=42,
        stride=1,limit=3,visibility=2),tmp_path)
    assert len(frames)==3 and frames[0]["objects"][0]["bbox"]==[40,40,60,60]
