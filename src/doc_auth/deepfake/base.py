from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseDeepfakeDetector(ABC):
    @abstractmethod
    def analyze_frame(self, frame: np.ndarray) -> dict[str, Any]:
        pass
