"""Classical rock-paper-scissors recognition."""

import numpy as np

from recognition.common import RecognitionResult


class RPSRecognizer:
    """Classify one rock-paper-scissors gesture in an image."""

    def predict(
        self,
        image: np.ndarray,
        *,
        include_intermediates: bool = False,
    ) -> RecognitionResult:
        raise NotImplementedError("Classical rock-paper-scissors recognition is pending.")
