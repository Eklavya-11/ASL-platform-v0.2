from abc import ABC, abstractmethod
from typing import List, Dict, Any

class AvatarGenerator(ABC):
    """Abstract Base Class for generating 3D skeletal trajectory animations representing sign language production."""
    
    @abstractmethod
    def generate_animation(self, sign: str) -> List[List[List[float]]]:
        """
        Generates a sequence of skeletal frames for the requested sign.
        
        Args:
            sign: The sign name (e.g. "HELLO").
            
        Returns:
            A list of frames, where each frame is a list of 21 landmark points [x, y, z]:
            [
              [[x0, y0, z0], [x1, y1, z1], ...],  # Frame 0
              [[x0, y0, z0], [x1, y1, z1], ...],  # Frame 1
              ...
            ]
        """
        pass

    @abstractmethod
    def get_supported_signs(self) -> List[str]:
        """Returns the list of signs supported by this avatar system."""
        pass
