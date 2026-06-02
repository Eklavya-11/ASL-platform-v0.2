import React, { useRef, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Line, Sphere, Grid } from '@react-three/drei';
import * as THREE from 'three';

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],        // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],        // Index Finger
  [5, 9], [9, 10], [10, 11], [11, 12],   // Middle Finger
  [9, 13], [13, 14], [14, 15], [15, 16], // Ring Finger
  [13, 17], [17, 18], [18, 19], [19, 20],// Pinky
  [0, 17]                                // Palm base
];

function Skeleton({ frame, frameIdx, selectedGuideSign }) {
  const headNod = (selectedGuideSign === "YES" || selectedGuideSign === "NO") ? 0.05 * Math.sin(frameIdx * 0.5) : 0;
  
  const originX = -0.3;
  const originY = 1.0;

  const head = new THREE.Vector3(originX, originY + headNod, 0);
  const collar = new THREE.Vector3(originX, originY - 0.4 + headNod * 0.5, 0);
  const leftShoulder = new THREE.Vector3(originX - 0.5, originY - 0.4, 0);
  const rightShoulder = new THREE.Vector3(originX + 0.5, originY - 0.4, 0);
  const pelvis = new THREE.Vector3(originX, originY - 1.2, 0);
  const leftHip = new THREE.Vector3(originX - 0.3, originY - 1.2, 0);
  const rightHip = new THREE.Vector3(originX + 0.3, originY - 1.2, 0);
  const leftElbow = new THREE.Vector3(originX - 0.65, originY - 0.9, 0);
  const leftWrist = new THREE.Vector3(originX - 0.7, originY - 1.5, 0);
  
  // Frame mappings
  const rightWristX = originX + 0.5 + (frame[0][0] - 0.5) * 3;
  const rightWristY = originY - 0.4 - (frame[0][1] - 0.5) * 3;
  const rightWristZ = -frame[0][2] * 3;
  const rightWrist = new THREE.Vector3(rightWristX, rightWristY, rightWristZ);
  
  const rightElbow = new THREE.Vector3(
    (rightShoulder.x + rightWrist.x)/2 + 0.1, 
    (rightShoulder.y + rightWrist.y)/2 - 0.1, 
    (rightShoulder.z + rightWrist.z)/2
  );

  const bodyLines = [
    [head, collar],
    [leftShoulder, rightShoulder],
    [collar, pelvis],
    [leftHip, rightHip],
    [leftShoulder, leftElbow],
    [leftElbow, leftWrist],
    [rightShoulder, rightElbow],
    [rightElbow, rightWrist]
  ];

  const handLines = HAND_CONNECTIONS.map(([start, end]) => {
    const p1 = frame[start];
    const p2 = frame[end];
    return [
      new THREE.Vector3(originX + 0.5 + (p1[0] - 0.5)*3, originY - 0.4 - (p1[1] - 0.5)*3, -p1[2]*3),
      new THREE.Vector3(originX + 0.5 + (p2[0] - 0.5)*3, originY - 0.4 - (p2[1] - 0.5)*3, -p2[2]*3)
    ];
  });

  return (
    <group>
      {/* Head */}
      <Sphere args={[0.15, 16, 16]} position={head}>
        <meshStandardMaterial color="#a855f7" emissive="#a855f7" emissiveIntensity={0.5} />
      </Sphere>

      {/* Body Lines */}
      {bodyLines.map((points, idx) => (
        <Line key={`body-${idx}`} points={points} color="#a855f7" lineWidth={4} />
      ))}

      {/* Hand Lines */}
      {handLines.map((points, idx) => (
        <Line key={`hand-${idx}`} points={points} color="#fb923c" lineWidth={3} />
      ))}

      {/* Hand Joints */}
      {frame.map((p, idx) => (
        <Sphere 
          key={`joint-${idx}`} 
          args={[idx === 0 ? 0.04 : 0.02, 8, 8]} 
          position={[originX + 0.5 + (p[0] - 0.5)*3, originY - 0.4 - (p[1] - 0.5)*3, -p[2]*3]}
        >
          <meshBasicMaterial color={[4, 8, 12, 16, 20].includes(idx) ? "#ef4444" : "#e2e8f0"} />
        </Sphere>
      ))}
    </group>
  );
}

function AvatarAnimation({ frames, selectedGuideSign }) {
  const [frameIdx, setFrameIdx] = useState(0);
  const timeRef = useRef(0);

  useFrame((state, delta) => {
    timeRef.current += delta;
    if (timeRef.current > 0.07) { // ~14 fps equivalent
      setFrameIdx((prev) => (prev + 1) % frames.length);
      timeRef.current = 0;
    }
  });

  if (!frames || frames.length === 0) return null;
  const currentFrame = frames[frameIdx];

  return <Skeleton frame={currentFrame} frameIdx={frameIdx} selectedGuideSign={selectedGuideSign} />;
}

export default function ThreeAvatar({ frames, selectedGuideSign }) {
  if (!frames || frames.length === 0) return null;

  return (
    <div className="w-full h-[210px] relative pointer-events-auto">
      <Canvas camera={{ position: [0, 0, 3], fov: 55 }}>
        <ambientLight intensity={0.5} />
        <pointLight position={[10, 10, 10]} intensity={1} />
        
        {/* Subtle grid background similar to the 2D canvas */}
        <Grid 
          infiniteGrid 
          fadeDistance={10} 
          sectionColor="rgba(255,255,255,0.1)" 
          cellColor="rgba(255,255,255,0.02)" 
          position={[0, -2, -2]} 
          rotation={[Math.PI / 2, 0, 0]} 
        />

        <OrbitControls enableZoom={false} enablePan={false} autoRotate={false} />
        <AvatarAnimation frames={frames} selectedGuideSign={selectedGuideSign} />
      </Canvas>
    </div>
  );
}
