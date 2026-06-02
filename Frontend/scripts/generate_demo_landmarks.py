import json
import math
import random
import os

signs = [
  'hello', 'how_are_you', 'thank_you', 'nice_to_meet_you',
  'what_is_your_name', 'i_need_help', 'where_is_restroom',
  'good_morning', 'goodbye', 'love_learning'
]
languages = ['asl', 'isl', 'bsl', 'csl']

def generate_random_landmarks(num):
    return [{"x": random.uniform(0, 1) * 0.5 + 0.25, 
             "y": random.uniform(0, 1) * 0.5 + 0.25, 
             "z": (random.uniform(0, 1) - 0.5) * 0.2} for _ in range(num)]

def interpolate(start, end, progress, noise):
    eased = (1 - math.cos(progress * math.pi)) / 2
    res = []
    for i in range(len(start)):
        res.append({
            "x": start[i]["x"] + (end[i]["x"] - start[i]["x"]) * eased + (random.uniform(0, 1) - 0.5) * noise,
            "y": start[i]["y"] + (end[i]["y"] - start[i]["y"]) * eased + (random.uniform(0, 1) - 0.5) * noise,
            "z": start[i]["z"] + (end[i]["z"] - start[i]["z"]) * eased + (random.uniform(0, 1) - 0.5) * noise
        })
    return res

dataset = {}
for signId in signs:
    for lang in languages:
        key = f"{signId}_{lang}"
        variants = []
        for v in range(1, 4):
            numFrames = 20 + random.randint(0, 9)
            frames = []
            startPose = generate_random_landmarks(12)
            endPose = generate_random_landmarks(12)
            startLeft = generate_random_landmarks(21)
            endLeft = generate_random_landmarks(21)
            startRight = generate_random_landmarks(21)
            endRight = generate_random_landmarks(21)
            
            for f in range(numFrames):
                progress = f / (numFrames - 1)
                noise = 0.005 * v
                frames.append({
                    "pose": interpolate(startPose, endPose, progress, noise),
                    "leftHand": interpolate(startLeft, endLeft, progress, noise),
                    "rightHand": interpolate(startRight, endRight, progress, noise)
                })
            variants.append({"variant": f"v{v}", "frames": frames})
        
        dataset[key] = {"signId": signId, "language": lang, "variants": variants}

outPath = os.path.join(os.path.dirname(__file__), '../src/demo/datasets/landmarks.json')
with open(outPath, 'w') as f:
    json.dump(dataset, f)
print(f"Generated at {outPath}")
