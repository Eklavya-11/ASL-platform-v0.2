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

function Skeleton({ frame }) {
  if (!frame || !frame.pose) return null;

  const originX = 0;
  const originY = 1.0;

  // We map x,y,z to Three.js coordinates.
  // The synthetic landmarks are roughly 0.0 -> 1.0
  const mapPoint = (pt, isHand = false) => {
    // Center it roughly at 0, with a scale
    const scale = 3;
    // For hands, they might be rendered relative to wrist, but we'll just scale them directly.
    return new THREE.Vector3(
      (pt.x - 0.5) * scale,
      -(pt.y - 0.5) * scale,
      -pt.z * scale
    );
  };

  const posePoints = frame.pose.map(pt => mapPoint(pt));
  
  // Connect the random pose points into a central 'body' mass just for visual anchor
  const bodyLines = [];
  if (posePoints.length >= 12) {
    // Just connect them sequentially or to the first point to look like a body
    for (let i = 0; i < posePoints.length - 1; i++) {
      bodyLines.push([posePoints[i], posePoints[i+1]]);
    }
  }

  const leftHandPoints = frame.leftHand.map(pt => mapPoint(pt, true));
  const rightHandPoints = frame.rightHand.map(pt => mapPoint(pt, true));

  const getHandLines = (handPts) => {
    return HAND_CONNECTIONS.map(([start, end]) => {
      if(handPts[start] && handPts[end]) {
        return [handPts[start], handPts[end]];
      }
      return null;
    }).filter(Boolean);
  };

  const leftHandLines = getHandLines(leftHandPoints);
  const rightHandLines = getHandLines(rightHandPoints);

  return (
    <group>
      {/* Body Lines */}
      {bodyLines.map((points, idx) => (
        <Line key={`body-${idx}`} points={points} color="#a855f7" lineWidth={2} opacity={0.5} transparent />
      ))}

      {/* Left Hand */}
      {leftHandLines.map((points, idx) => (
        <Line key={`lhand-${idx}`} points={points} color="#f38ba8" lineWidth={3} />
      ))}
      {leftHandPoints.map((p, idx) => (
        <Sphere key={`lhand-joint-${idx}`} args={[0.03, 8, 8]} position={p}>
          <meshBasicMaterial color="#f38ba8" />
        </Sphere>
      ))}

      {/* Right Hand */}
      {rightHandLines.map((points, idx) => (
        <Line key={`rhand-${idx}`} points={points} color="#89b4fa" lineWidth={3} />
      ))}
      {rightHandPoints.map((p, idx) => (
        <Sphere key={`rhand-joint-${idx}`} args={[0.03, 8, 8]} position={p}>
          <meshBasicMaterial color="#89b4fa" />
        </Sphere>
      ))}
    </group>
  );
}

export default function ThreeDemoAvatar({ landmarks }) {
  if (!landmarks) return (
    <div className="w-full h-[300px] bg-[#eff1f5] rounded-xl shadow-inner border border-gray-200 flex items-center justify-center">
      <span className="text-gray-400 font-medium">Select a sign to animate</span>
    </div>
  );

  return (
    <div className="w-full h-[300px] relative pointer-events-auto bg-[#eff1f5] rounded-xl overflow-hidden shadow-inner border border-gray-200">
      <Canvas camera={{ position: [0, 0, 3], fov: 55 }}>
        <ambientLight intensity={0.5} />
        <pointLight position={[10, 10, 10]} intensity={1} />
        <Grid 
          infiniteGrid 
          fadeDistance={10} 
          sectionColor="rgba(0,0,0,0.1)" 
          cellColor="rgba(0,0,0,0.02)" 
          position={[0, -1.5, -2]} 
          rotation={[Math.PI / 2, 0, 0]} 
        />
        <OrbitControls enableZoom={true} enablePan={true} autoRotate={false} />
        <Skeleton frame={landmarks} />
      </Canvas>
    </div>
  );
}
