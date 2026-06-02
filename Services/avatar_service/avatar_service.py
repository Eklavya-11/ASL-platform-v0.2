import numpy as np
from typing import List, Dict
from Services.avatar_service.base import AvatarGenerator

class SkeletonAnimationAvatarService(AvatarGenerator):
    """
    Generates time-series coordinate animations representing hand gestures.
    Uses parametric mathematical equations to generate fluid skeletal motion 
    for HELLO, YES, NO, PLEASE, and THANK_YOU.
    """
    
    def __init__(self):
        self.supported_signs = ["HELLO", "YES", "NO", "PLEASE", "THANK_YOU"]
        
        # Base relative joint offsets from wrist [x, y, z] for a flat open hand
        self.open_hand_offsets = {
            0: [0.0, 0.0, 0.0],
            # Thumb
            1: [0.03, -0.02, -0.01],
            2: [0.06, -0.04, -0.02],
            3: [0.08, -0.06, -0.03],
            4: [0.09, -0.07, -0.03],
            # Index
            5: [0.02, -0.05, -0.01],
            6: [0.025, -0.09, -0.02],
            7: [0.027, -0.12, -0.03],
            8: [0.028, -0.15, -0.03],
            # Middle
            9: [0.0, -0.05, -0.01],
            10: [0.0, -0.10, -0.02],
            11: [0.0, -0.14, -0.03],
            12: [0.0, -0.17, -0.03],
            # Ring
            13: [-0.02, -0.05, -0.01],
            14: [-0.025, -0.09, -0.02],
            15: [-0.027, -0.12, -0.02],
            16: [-0.028, -0.15, -0.03],
            # Pinky
            17: [-0.04, -0.04, -0.01],
            18: [-0.055, -0.07, -0.02],
            19: [-0.065, -0.09, -0.02],
            20: [-0.07, -0.11, -0.03]
        }

        # Base relative joint offsets for a curled finger fist
        self.curled_hand_offsets = {
            0: [0.0, 0.0, 0.0],
            # Thumb (curled inward across palm)
            1: [0.02, -0.02, -0.01],
            2: [0.04, -0.03, -0.02],
            3: [0.04, -0.04, -0.03],
            4: [0.03, -0.04, -0.03],
            # Index (curled down)
            5: [0.02, -0.05, -0.01],
            6: [0.03, -0.07, -0.02],
            7: [0.02, -0.06, -0.03],
            8: [0.01, -0.05, -0.03],
            # Middle (curled down)
            9: [0.0, -0.05, -0.01],
            10: [0.0, -0.07, -0.02],
            11: [0.0, -0.06, -0.03],
            12: [0.0, -0.05, -0.03],
            # Ring (curled down)
            13: [-0.02, -0.05, -0.01],
            14: [-0.02, -0.07, -0.02],
            15: [-0.02, -0.06, -0.03],
            16: [-0.015, -0.05, -0.03],
            # Pinky (curled down)
            17: [-0.04, -0.04, -0.01],
            18: [-0.04, -0.06, -0.02],
            19: [-0.045, -0.05, -0.03],
            20: [-0.035, -0.04, -0.03]
        }

    def get_supported_signs(self) -> List[str]:
        return self.supported_signs

    def _generate_hand_pose(self, wrist_pos: List[float], curl_factors: Dict[str, float]) -> List[List[float]]:
        """
        Generates 21 landmark points by interpolating between open and curled offsets,
        then applying the wrist offset.
        
        Args:
            wrist_pos: [x, y, z] position of the wrist.
            curl_factors: Dict mapping finger names ('thumb', 'index', 'middle', 'ring', 'pinky') to curl amount [0.0 - 1.0].
        """
        # Map joints to finger groups
        finger_groups = {
            "thumb": [1, 2, 3, 4],
            "index": [5, 6, 7, 8],
            "middle": [9, 10, 11, 12],
            "ring": [13, 14, 15, 16],
            "pinky": [17, 18, 19, 20]
        }

        landmarks = []
        
        # Wrist is landmark 0
        landmarks.append([wrist_pos[0], wrist_pos[1], wrist_pos[2]])
        
        for idx in range(1, 21):
            # Find which finger group this joint belongs to
            finger_name = next(name for name, ids in finger_groups.items() if idx in ids)
            curl = curl_factors.get(finger_name, 0.0)
            
            # Interpolate offset between open and curled offsets
            open_off = self.open_hand_offsets[idx]
            curl_off = self.curled_hand_offsets[idx]
            
            rx = open_off[0] + curl * (curl_off[0] - open_off[0])
            ry = open_off[1] + curl * (curl_off[1] - open_off[1])
            rz = open_off[2] + curl * (curl_off[2] - open_off[2])
            
            # Apply absolute wrist translation
            landmarks.append([
                wrist_pos[0] + rx,
                wrist_pos[1] + ry,
                wrist_pos[2] + rz
            ])
            
        return landmarks

    def generate_animation(self, sign: str) -> List[List[List[float]]]:
        """
        Returns a sequence of frames containing hand skeletons to play back.
        
        Returns:
            List of 20-25 frames, each containing 21 landmark points.
        """
        sign_upper = sign.upper()
        if sign_upper not in self.supported_signs:
            raise ValueError(f"Sign '{sign}' is not supported by the Avatar service.")

        frames = []

        if sign_upper == "HELLO":
            # HELLO: Open hand waving from left to right at shoulder level
            num_frames = 24
            for t in range(num_frames):
                phase = 2 * np.pi * t / num_frames
                # Sinusoidal lateral motion (waving)
                wx = 0.5 + 0.08 * np.sin(phase)
                wy = 0.35 + 0.01 * np.cos(phase)
                wz = -0.05
                
                # Waving: fingers open (curl = 0)
                curls = {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0}
                frames.append(self._generate_hand_pose([wx, wy, wz], curls))

        elif sign_upper == "YES":
            # YES: Fist hand nodding (rotating wrist up and down)
            num_frames = 20
            for t in range(num_frames):
                phase = 2 * np.pi * t / num_frames
                # Vertical nodding
                wx = 0.5
                wy = 0.45 + 0.04 * np.sin(phase * 2)  # 2 nods
                wz = -0.05
                
                # Closed fist (curl = 1.0)
                curls = {"thumb": 1.0, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0}
                frames.append(self._generate_hand_pose([wx, wy, wz], curls))

        elif sign_upper == "NO":
            # NO: Index and middle fingers snapping down onto thumb
            num_frames = 20
            for t in range(num_frames):
                # Double snap oscillation
                snap_factor = 0.5 + 0.5 * np.sin(2 * np.pi * t / 10)
                
                wx = 0.5
                wy = 0.45
                wz = -0.05
                
                # Index, Middle and Thumb curl dynamically, Ring and Pinky remain curled
                curls = {
                    "thumb": snap_factor,
                    "index": snap_factor,
                    "middle": snap_factor,
                    "ring": 1.0,
                    "pinky": 1.0
                }
                frames.append(self._generate_hand_pose([wx, wy, wz], curls))

        elif sign_upper == "PLEASE":
            # PLEASE: Flat open hand moving in large circles on the chest
            num_frames = 20
            for t in range(num_frames):
                phase = 2 * np.pi * t / num_frames
                # Circular motion
                wx = 0.5 + 0.07 * np.cos(phase)
                wy = 0.55 + 0.07 * np.sin(phase)
                wz = -0.05
                
                # Flat open hand
                curls = {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0}
                frames.append(self._generate_hand_pose([wx, wy, wz], curls))

        elif sign_upper == "THANK_YOU":
            # THANK_YOU: Flat hand moving down and out from the lips/chin
            num_frames = 20
            for t in range(num_frames):
                # Interpolating from lips to forward/down
                alpha = t / (num_frames - 1)
                wx = 0.5
                wy = 0.35 + alpha * 0.25      # Moves down
                wz = -0.01 - alpha * 0.15     # Moves closer to camera (negative Z)
                
                # Flat hand
                curls = {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0}
                frames.append(self._generate_hand_pose([wx, wy, wz], curls))

        return frames
