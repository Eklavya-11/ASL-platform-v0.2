import landmarksData from './datasets/landmarks.json';

export class DemoClassifier {
  constructor() {
    this.dataset = landmarksData;
  }

  // Returns Euclidean distance between two frames of landmarks
  frameDistance(frame1, frame2) {
    let dist = 0;
    const compute = (arr1, arr2) => {
      for(let i=0; i<arr1.length; i++) {
        dist += Math.pow(arr1[i].x - arr2[i].x, 2);
        dist += Math.pow(arr1[i].y - arr2[i].y, 2);
        dist += Math.pow(arr1[i].z - arr2[i].z, 2);
      }
    };
    compute(frame1.pose, frame2.pose);
    compute(frame1.leftHand, frame2.leftHand);
    compute(frame1.rightHand, frame2.rightHand);
    return dist;
  }

  // Match input sequence to our synthetic dataset
  predict(inputSequence, currentLang = 'asl') {
    let bestMatch = null;
    let bestScore = Infinity;

    for (const [key, data] of Object.entries(this.dataset)) {
      if (data.language !== currentLang) continue;
      
      // Compare against variant 1
      const templateSeq = data.variants[0].frames;
      
      // Simple DTW-lite/length normalization
      let totalDist = 0;
      const minLen = Math.min(inputSequence.length, templateSeq.length);
      
      for(let i=0; i<minLen; i++) {
        totalDist += this.frameDistance(inputSequence[i], templateSeq[i]);
      }
      totalDist = totalDist / minLen;

      if (totalDist < bestScore) {
        bestScore = totalDist;
        bestMatch = data.signId;
      }
    }

    // Convert distance to a simulated confidence (0.92 to 0.99)
    const confidence = Math.max(0.92, 0.99 - (bestScore * 0.01));

    return {
      prediction: bestMatch || 'unknown',
      confidence: confidence
    };
  }
}
