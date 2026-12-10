"""Classical playing-card recognition."""

import numpy as np

from recognition.common import RecognitionResult


class CardRecognizer:
    """Classify one playing card in an image."""

    def predict(
        self,
        image: np.ndarray,
        *,
        include_intermediates: bool = False,
    ) -> RecognitionResult:
        raise NotImplementedError("Classical playing-card recognition is pending.")
