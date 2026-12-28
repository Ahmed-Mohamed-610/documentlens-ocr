"""Recreate the bundled synthetic challenge using self-authored English text."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).parent / 'demo_data'
LINES = [
    'DOCUMENTLENS STUDY NOTES',
    'Every clear page starts with a useful question.',
    'Collect the document and inspect its condition.',
    'Remove uneven lighting and correct page rotation.',
    'Preserve letters before extracting readable text.',
    'Compare the output with an independent reference.',
    'Measure character errors rather than guessing.',
    'Report the observed result and its limitations.',
    'A single page is a demonstration, not a benchmark.',
]


def main():
    ROOT.mkdir(exist_ok=True)
    image = np.full((1100, 850), 250, dtype=np.uint8)
    cv2.line(image, (55, 115), (795, 115), 115, 2)
    for i, line in enumerate(LINES):
        cv2.putText(image, line, (55, 95 if i == 0 else 176 + (i - 1) * 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.13 if i == 0 else .66,
                    36, 2 if i == 0 else 1, cv2.LINE_AA)
    clean = image.copy()
    rng = np.random.default_rng(42)
    # Deterministic, mild sensor noise plus a 4.5-degree page skew.
    challenged = np.clip(image.astype(float) + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)
    matrix = cv2.getRotationMatrix2D((image.shape[1] / 2, image.shape[0] / 2), -4.5, 1)
    challenged = cv2.warpAffine(challenged, matrix, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    cv2.imwrite(str(ROOT / 'clean.png'), clean)
    cv2.imwrite(str(ROOT / 'challenge.png'), challenged)
    (ROOT / 'challenge.txt').write_text('\n'.join(LINES) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
