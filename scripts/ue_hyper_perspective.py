#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Read-only verification for the mounted LI_FirstPerson view controls."""
from ue_city_properties import require
from ue_hyper_exhibit import verified_packages, objects


def verify():
    level, button, base, fp, controller, keys, mode, movement, shared = (
        "LI_FirstPerson", "BP_Example_CameraMode", "CH_Base_Mover", "CH_Base_Mover_FP",
        "BP_Example_Button", "IM_Camera", "E_Camera_Mode", "AC_CH_Extended_Movement_Abstract",
        "AC_CH_Extended_Movement_Shared")
    _, _, files = verified_packages([level, button, base, fp, controller, keys, mode, movement, shared])

    def template(asset, name):
        d, = [d for o, d in objects(files[asset]).values() if o["name"] == name]
        return d

    actor, data = objects(files[level])[32]
    require(actor["class"] == button+"_C" and data["CameraMode"].endswith("::NewEnumerator4"),
            "camera placement")
    nodes = objects(files[button])
    require(nodes[18][1]["EventReference"]["MemberName"] == "HandleExample"
            and nodes[15][1]["FunctionReference"]["MemberName"] == "Server_Server: Switch Camera Mode"
            and all(d.get("VariableReference", {}).get("MemberName") != "CameraMode"
                    for _, d in nodes.values()), "camera toggle changed")
    require(template(controller, "CanInteractSphere_GEN_VARIABLE")["RelativeLocation"] == [0, 0, 75],
            "control pivot")
    modes = {k: v[-1] for k, v in objects(files[mode])[1][1]["DisplayNameMap"]}
    require(modes["NewEnumerator4"] == "Shoulder Camera Right"
            and modes["NewEnumerator5"] == "Rear Facing Camera", "camera mode aliases")
    action = files[keys]
    mappings = objects(action)[1][1]["DefaultKeyMappings"]["Mappings"]
    mapping = {r["Key"]["KeyName"]: action["imports"][-1-r["Action"]][-1] for r in mappings}
    require(mapping["V"] == "IA_FirstPerson_ThirdPerson_Switch"
            and mapping["Q"] == "IA_ShoulderCamera_Switch"
            and mapping["B"] == "IA_RearCamera", "control contract")
    m = template(movement, "Default__"+movement+"_C")
    require((m["Original Field Of View First Person Camera"], m["Original Field Of View Third Person Camera"],
             m["Shoulder_Camera_Location_Left"][1], m["Shoulder_Camera_Location_Right"][1])
            == (115, 90, -45, 45), "view tuning")
    rear = objects(files[shared])
    require(any(p["default"] == "NewEnumerator5" for p in rear[282][0]["pins"])
            and rear[1058][1]["VariableReference"]["MemberName"] == "Previous Active Camera Mode",
            "rear return")
    require(template(base, "Capsule_GEN_VARIABLE")["CapsuleHalfHeight"] == 86
            and template(base, "SpringArm_GEN_VARIABLE")["RelativeLocation"] == [0, 0, 80]
            and template(fp, "FPCamera_GEN_VARIABLE")["RelativeLocation"][:2] == [4.2, 3.2],
            "camera offsets")


if __name__ == "__main__":
    verify()
    print("Verified camera switch, shoulder and rear controls, lens, capsule and camera offsets")
