"""Unit tests for universal humanoid animation retargeter (`gintools/anim_retarget.py`)."""

from __future__ import annotations

import unittest

from engine.tool_registry import TOOL_SPECS
from engine.toolboxes import TOOLBOX_SPECS
from gintools.anim_retarget import _cape_profile_for_clip, build_bone_map


class TestAnimRetarget(unittest.TestCase):
    def test_retarget_anim_registered_in_prometheus(self):
        self.assertIn("retarget_anim", TOOLBOX_SPECS["creative_3d"].tools)
        spec = next(s for s in TOOL_SPECS if s.name == "retarget_anim")
        self.assertIn("Mixamo", spec.description)

    def test_mixamo_bone_mapping(self):
        mixamo = [
            "mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2",
            "mixamorig:Neck", "mixamorig:Head", "mixamorig:LeftArm", "mixamorig:LeftForeArm",
            "mixamorig:LeftHand", "mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightHand",
            "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot",
            "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot",
            "mixamorig:RightHandIndex1", "mixamorig:RightHandThumb1",
        ]
        target = [
            "Root", "pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head",
            "upperarm_l", "lowerarm_l", "hand_l", "upperarm_r", "lowerarm_r", "hand_r",
            "thigh_l", "calf_l", "foot_l", "thigh_r", "calf_r", "foot_r",
            "index_01_r", "thumb_01_r",
        ]
        mp = build_bone_map(mixamo, target)
        self.assertEqual(mp["mixamorig:Hips"], "pelvis")
        self.assertEqual(mp["mixamorig:RightUpLeg"], "thigh_r")
        self.assertEqual(mp["mixamorig:LeftArm"], "upperarm_l")
        self.assertEqual(mp["mixamorig:RightHandIndex1"], "index_01_r")
        self.assertGreaterEqual(len(mp), 20)

    def test_quaternius_ual_bone_mapping(self):
        ual = ["root", "DEF-hips", "DEF-spine.001", "DEF-spine.002", "DEF-spine.003", "DEF-neck", "DEF-head", "DEF-upper_arm.L", "DEF-forearm.L", "DEF-hand.L", "DEF-thigh.R", "DEF-shin.R", "DEF-foot.R", "DEF-toe.R", "DEF-f_index.01.R", "DEF-thumb.01.R"]
        target = ["Root", "pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head", "upperarm_l", "lowerarm_l", "hand_l", "thigh_r", "calf_r", "foot_r", "ball_r", "index_01_r", "thumb_01_r"]
        mp = build_bone_map(ual, target)
        self.assertEqual(mp["DEF-hips"], "pelvis")
        self.assertEqual(mp["DEF-spine.002"], "spine_02")
        self.assertEqual(mp["DEF-shin.R"], "calf_r")
        self.assertEqual(mp["DEF-toe.R"], "ball_r")
        self.assertEqual(mp["DEF-f_index.01.R"], "index_01_r")
        self.assertEqual(mp["DEF-thumb.01.R"], "thumb_01_r")
        self.assertEqual(len(mp), 16)

    def test_cape_profile_scales_with_energy(self):
        idle = _cape_profile_for_clip("Idle_Breath")
        walk = _cape_profile_for_clip("Walk_Forward")
        sprint = _cape_profile_for_clip("Sprint_Loop")
        self.assertLess(idle[0], walk[0])
        self.assertLess(walk[0], sprint[0])


if __name__ == "__main__":
    unittest.main()
