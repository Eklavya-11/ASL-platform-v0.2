const fs = require('fs');
const path = require('path');

const signs = [
  'hello', 'how_are_you', 'thank_you', 'nice_to_meet_you',
  'what_is_your_name', 'i_need_help', 'where_is_restroom',
  'good_morning', 'goodbye', 'love_learning'
];

const languages = ['asl', 'isl', 'bsl', 'csl'];

function generateRandomLandmarks(num) {
  const lm = [];
  for(let i=0; i<num; i++) {
    lm.push({
      x: Math.random() * 0.5 + 0.25,
      y: Math.random() * 0.5 + 0.25,
      z: (Math.random() - 0.5) * 0.2
    });
  }
  return lm;
}

function interpolate(start, end, progress, noise) {
  const eased = (1 - Math.cos(progress * Math.PI)) / 2; // smooth easing
  const res = [];
  for(let i=0; i<start.length; i++) {
    res.push({
      x: start[i].x + (end[i].x - start[i].x) * eased + (Math.random() - 0.5) * noise,
      y: start[i].y + (end[i].y - start[i].y) * eased + (Math.random() - 0.5) * noise,
      z: start[i].z + (end[i].z - start[i].z) * eased + (Math.random() - 0.5) * noise
    });
  }
  return res;
}

const dataset = {};

signs.forEach(signId => {
  languages.forEach(lang => {
    
    const key = `${signId}_${lang}`;
    
    // We will generate 3 variants
    const variants = [];
    
    for(let v=1; v<=3; v++) {
      const numFrames = 20 + Math.floor(Math.random() * 10);
      const frames = [];
      
      const startPose = generateRandomLandmarks(12);
      const endPose = generateRandomLandmarks(12);
      const startLeft = generateRandomLandmarks(21);
      const endLeft = generateRandomLandmarks(21);
      const startRight = generateRandomLandmarks(21);
      const endRight = generateRandomLandmarks(21);
      
      for(let f=0; f<numFrames; f++) {
        const progress = f / (numFrames - 1);
        const noise = 0.005 * v; // higher variant = slightly more noise
        
        frames.push({
          pose: interpolate(startPose, endPose, progress, noise),
          leftHand: interpolate(startLeft, endLeft, progress, noise),
          rightHand: interpolate(startRight, endRight, progress, noise)
        });
      }
      
      variants.push({
        variant: `v${v}`,
        frames: frames
      });
    }
    
    dataset[key] = {
      signId,
      language: lang,
      variants
    };
  });
});

const outPath = path.join(__dirname, '../src/demo/datasets/landmarks.json');
fs.writeFileSync(outPath, JSON.stringify(dataset));
console.log(`Successfully generated synthetic landmarks at ${outPath}`);
