# Frontend Architecture

The Uni-Sign frontend is built using React (bootstrapped with Vite) and styled using TailwindCSS. Our primary goal was to create a responsive, fluid interface that handles intense real-time media processing (webcam scraping) without dropping frames or freezing the browser.

## Component Hierarchy & Organization

The UI is built around a central monolithic component (`App.jsx`) which manages the core state and routing logic. While this might seem unoptimized at first glance, it was an intentional choice for the MVP to avoid complex prop-drilling or the overhead of Redux when dealing with 20Hz video loops.

```text
Frontend/src/
├── App.jsx                 # Main application controller and state orchestrator
├── index.css               # Catppuccin light theme and Tailwind utilities
├── main.jsx                # React mount point
└── components/
    └── ThreeAvatar.jsx     # Isolated 3D WebGL rendering context
```

## The Rendering Pipeline

Handling video and 3D graphics simultaneously in the browser requires careful architectural planning.

### The Webcam Loop
We use the native `navigator.mediaDevices.getUserMedia` API. The video stream is bound to a hidden `<video>` element. 
Instead of relying on React state (`useState`) to trigger frame captures, we use a standard JavaScript `setInterval` coupled with React `useRef`s. 

**Why?** React state updates trigger component re-renders. If we stored the current video frame in state 20 times a second, the entire UI tree would re-render 20 times a second, bringing the browser to its knees. By keeping the interval loop outside the React rendering lifecycle, we only trigger a re-render when the *semantic output* (the translated text) actually changes.

### 3D Avatar Rendering (Three.js)
To visualize sign language outputs (Text-to-Sign), we built a custom `ThreeAvatar.jsx` component using `@react-three/fiber`. 
This component mounts a WebGL canvas independent of the DOM. 
When the backend returns a sequence of skeletal frames (from the `/avatar/animate` endpoint), the avatar component uses a `useFrame` hook to interpolate the joints smoothly from one frame to the next at 60 FPS, completely independent of the React UI thread.

## State Management

State in Uni-Sign is broadly categorized into two buckets:

1.  **High-Frequency State (Mutable Refs):** The current webcam stream, canvas contexts, and the interval timer IDs. These are stored in `useRef` to avoid re-renders.
2.  **Low-Frequency State (React State):** The current predicted gloss, the accumulated sentence translation, UI toggles (is camera on?), and error messages. These use `useState` because we *want* the UI to visibly react when they change.

## Styling & Design System
We utilize the **Catppuccin (Latte)** color palette combined with TailwindCSS. The architecture of our CSS (`index.css`) leans heavily on "glassmorphism"—translucent backgrounds (`bg-white/70`), heavy background blurs (`backdrop-blur-xl`), and crisp borders to create a premium, modern aesthetic that feels light and responsive.
