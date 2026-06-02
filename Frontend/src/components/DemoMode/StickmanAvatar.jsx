import React, { useRef, useEffect } from 'react';

const StickmanAvatar = ({ landmarks }) => {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!landmarks || !landmarks.pose) return;
    
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    const w = canvas.width;
    const h = canvas.height;
    
    const drawPoint = (pt, color, radius = 3) => {
      ctx.beginPath();
      ctx.arc(pt.x * w, pt.y * h, radius, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
    };
    
    const drawLine = (pt1, pt2, color) => {
      ctx.beginPath();
      ctx.moveTo(pt1.x * w, pt1.y * h);
      ctx.lineTo(pt2.x * w, pt2.y * h);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.stroke();
    };

    // Draw Pose (simplified stickman core)
    const pose = landmarks.pose;
    // Assume pose has shoulders (11, 12), elbows (13, 14), wrists (15, 16)
    // Draw joints
    pose.forEach(pt => drawPoint(pt, '#ffffff', 4));
    
    // Connect arms if available
    if(pose[0] && pose[1]) drawLine(pose[0], pose[1], '#4c4f69'); // just connect the random points for now

    // Draw Hands
    const drawHand = (hand, color) => {
      if(!hand) return;
      hand.forEach(pt => drawPoint(pt, color, 2));
      // Connect adjacent points to form a pseudo-hand
      for(let i=0; i<hand.length-1; i++){
        drawLine(hand[i], hand[i+1], color);
      }
    };
    
    drawHand(landmarks.leftHand, '#f38ba8'); // Reddish
    drawHand(landmarks.rightHand, '#89b4fa'); // Bluish

  }, [landmarks]);

  return (
    <canvas 
      ref={canvasRef} 
      width={400} 
      height={300} 
      className="bg-[#eff1f5] rounded-xl shadow-inner border border-gray-200"
    />
  );
};

export default StickmanAvatar;
