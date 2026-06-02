# ADR 0001: 3D WebGL Avatar vs Static Images/Videos

**Date:** June 2026

## Problem
We needed a way to display sign language back to the user when translating from English Text to Sign Language. The interface required a visual component capable of demonstrating complex hand shapes and motions.

## Options Considered

1.  **Static Images/GIFs:** Maintain a database of pre-recorded GIFs for every supported word.
2.  **2D Stickman (Canvas API):** Draw simple lines connecting skeletal joints on a 2D HTML5 Canvas.
3.  **3D WebGL Avatar (Three.js):** Render a full 3D skeletal mesh in the browser and animate it by updating joint quaternions/positions.

## Pros & Cons

### Option 1: Static GIFs
*   *Pros:* Easiest to implement. Photorealistic.
*   *Cons:* Unscalable. If we support 5,000 words across 3 languages, we need 15,000 massive GIF files. Impossible to smoothly chain together into fluid sentences.

### Option 2: 2D Stickman
*   *Pros:* Very lightweight. Easy to generate coordinates programmatically.
*   *Cons:* Fails at depth. Many signs involve hands moving toward or away from the body, or hands overlapping. A 2D stickman flattens this, making the sign illegible and confusing for deaf users.

### Option 3: 3D WebGL Avatar
*   *Pros:* Solves the depth problem natively. Highly professional aesthetic. We only need to store the mathematical coordinates of the motion (kilobytes) rather than video files (megabytes).
*   *Cons:* Steepest learning curve. Requires sending matrix/coordinate data over the wire and interpolating at 60FPS in the browser.

## Final Choice
We selected **Option 3: 3D WebGL Avatar using Three.js / React Three Fiber**.

Despite the technical complexity, it is the only solution that provides the Z-depth clarity required for true sign language comprehension while remaining highly scalable (kilobytes of JSON coordinate data vs megabytes of video data).

## Future Reconsideration
If the 3D rendering proves too computationally heavy for low-end mobile devices, we may need to implement Option 2 (2D Stickman) as an automated low-power fallback mode.
