"""Symptom-based enhancement of real or scanned English book pages."""
import math
import cv2
import numpy as np

# Thresholds chosen using the provided examples; each is explained in the report.
CFG = {
    "max_side": 1600, "skew_limit": 8.0, "skew_on": 0.4,
    "shadow_on": 18.0, "noise_on": 6.0, "impulse_on": 0.002,
    "grain_split": 12.0, "blur_on": 120.0, "periodic_on": 100.0,
    "clahe_clip": 1.0, "contrast_range": 100.0,
}


def to_gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# 1. Geometric correction
def page_quad(image):
    """Find a bright four-sided page surrounded by a darker background."""
    small = cv2.resize(to_gray(image), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (5, 5), 0)
    _, bw = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if not .30 <= cv2.contourArea(contour) / small.size <= .98:
        return None
    quad = cv2.approxPolyDP(contour, .02 * cv2.arcLength(contour, True), True)
    if len(quad) != 4 or not cv2.isContourConvex(quad):
        return None
    mask = np.zeros_like(small)
    cv2.fillConvexPoly(mask, quad, 255)
    paper, surround = small[mask != 0], small[mask == 0]
    if not paper.size or not surround.size or np.median(paper) - np.median(surround) < 35:
        return None
    return quad.reshape(4, 2).astype(np.float32) / .25


def warp_page(image, quad):
    """Map four corners to a rectangular page."""
    sums, diffs = quad.sum(axis=1), np.diff(quad, axis=1).ravel()
    indices = [np.argmin(sums), np.argmin(diffs), np.argmax(sums), np.argmax(diffs)]
    if len(set(indices)) != 4:
        # A rotated/diamond-shaped quad can share an extreme on the sum/difference
        # axes. Sort the four distinct corners around the center instead.
        center = quad.mean(axis=0)
        around = np.arctan2(quad[:,1]-center[1], quad[:,0]-center[0])
        ordered = quad[np.argsort(around)]
        start = int(np.argmin(ordered.sum(axis=1)))
        ordered = np.roll(ordered, -start, axis=0)
        tl, tr, br, bl = ordered
    else:
        tl, tr, br, bl = quad[indices]
    w = int(max(np.linalg.norm(br-bl), np.linalg.norm(tr-tl)))
    h = int(max(np.linalg.norm(tr-br), np.linalg.norm(tl-bl)))
    if min(w,h) < 2 or len(np.unique([tl,tr,br,bl], axis=0)) != 4:
        return None
    target = np.float32([[0,0], [w-1,0], [w-1,h-1], [0,h-1]])
    transform = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), target)
    return cv2.warpPerspective(image, transform, (w, h))


def deskew(gray, angle, interpolation=cv2.INTER_CUBIC, border=cv2.BORDER_REPLICATE):
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    return cv2.warpAffine(gray, matrix, (w, h), flags=interpolation, borderMode=border)


def skew_angle(gray):
    """Search for the rotation with the sharpest horizontal ink profile."""
    # Blank and uniformly shaded pages have no text-line angle.
    if int(gray.max()) - int(gray.min()) < 2:
        return 0.0
    ink = 255 - cv2.resize(gray, None, fx=.35, fy=.35, interpolation=cv2.INTER_AREA)
    def score(angle):
        rot = deskew(ink, angle, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)
        return float(np.var(np.diff(rot.sum(axis=1, dtype=np.float64))))
    limit = CFG["skew_limit"]
    # Prefer the smaller rotation when profiles tie. Clamp refinement to the same
    # documented maximum; previously an endpoint could be refined to ±10°.
    rank = lambda angle: (score(angle), -abs(angle))
    coarse = max(np.arange(-limit, limit + .01, 2), key=rank)
    return float(max(np.arange(max(-limit,coarse-2),min(limit,coarse+2)+.01,.25),key=rank))


# 2. Illumination and contrast
def background(gray):
    k = max(9, (min(gray.shape)//5) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel), k


def shadow_strength(gray):
    small = cv2.resize(gray, None, fx=.15, fy=.15, interpolation=cv2.INTER_AREA)
    bg, _ = background(small)
    return float(np.percentile(bg, 98) - np.percentile(bg, 2))


def paper_mask(image):
    """Ignore colored/dark desk pixels when estimating the page lighting."""
    quad = page_quad(image)
    if quad is not None:
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.fillPoly(mask, [quad.astype(np.int32)], 255)
        return mask
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:,:,1], hsv[:,:,2]
    if np.mean((saturation > 120) | (value < 80)) < .15:
        return None
    mask = ((saturation < 90) & (value > 70)).astype(np.uint8) * 255
    kernel = np.ones((15, 15), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    return filled if filled.mean() >= .15*255 else None


def remove_shadow(gray, mask):
    """Divide pixel intensities by a smooth background estimate."""
    work = gray if mask is None else np.where(mask > 0, gray, 255).astype(np.uint8)
    h, w = gray.shape
    s = max(1, min(h,w)//300)
    small = cv2.resize(work, (max(1,w//s), max(1,h//s)), interpolation=cv2.INTER_AREA)
    bg, k = background(small)
    bg = cv2.GaussianBlur(bg, (0,0), k/4)
    bg = cv2.resize(bg, (w,h), interpolation=cv2.INTER_LINEAR)
    out = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    if mask is not None:
        out[mask == 0] = 255
    return out


# 3. Noise removal
def impulse_pixels(gray):
    """Detect isolated black/white pixels, rather than entire dark strokes."""
    extremes = ((gray <= 2) | (gray >= 253)).astype(np.uint8)
    kernel = np.float32([[1,1,1], [1,0,1], [1,1,1]])
    neighbors = cv2.filter2D(extremes, -1, kernel)
    return (extremes != 0) & (neighbors <= 1)


def noise_level(gray):
    """Estimate Gaussian grain from a robust high-frequency residual."""
    kernel = np.float32([[1,-2,1], [-2,4,-2], [1,-2,1]])
    residual = cv2.filter2D(gray.astype(np.float32), -1, kernel) / 6
    return float(np.median(np.abs(residual)) * 1.4826 * math.sqrt(math.pi/2) * .80)


def noise_measurements(gray):
    return float(impulse_pixels(gray).mean()), noise_level(gray)


def denoise(gray, impulse, sigma):
    if impulse > CFG["impulse_on"] and sigma <= CFG["grain_split"]:
        median = cv2.medianBlur(gray, 3)
        repaired = np.where(impulse_pixels(gray), median, gray).astype(np.uint8)
        return repaired, "selective median %.4f" % impulse
    if sigma > CFG["noise_on"]:
        # Bilateral uses Gaussian weights and protects character edges.
        return cv2.bilateralFilter(gray, 5, 35, 2), "Gaussian-weighted bilateral %.1f" % sigma
    return gray, None


# 4. Frequency-domain filtering
def text_line_spacing(gray):
    profile = (255-gray).astype(np.float32).mean(axis=1)
    profile -= profile.mean()
    if not np.any(profile):
        return None
    ac = np.correlate(profile, profile, mode="full")[len(profile)-1:]
    hi = min(len(ac)//2, 160)
    return float(6 + np.argmax(ac[6:hi])) if hi > 8 else None


def periodic_peaks(gray):
    """Find strong mirrored FFT peaks, excluding real text-line harmonics."""
    spacing = text_line_spacing(gray)
    if max(gray.shape) > 700:
        scale = 700 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if spacing:
            spacing *= scale
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float32))))
    h, w = spectrum.shape
    cy, cx = h//2, w//2
    yy, xx = np.ogrid[:h, :w]
    dc = (yy-cy)**2 + (xx-cx)**2 < (.02*min(h,w))**2
    spectrum[dc] = 0
    median = float(np.median(spectrum[~dc]))
    sd = float(spectrum[~dc].std()) + 1e-9
    peaks = []
    for _ in range(18):
        if len(peaks) == 3:
            break
        r, c = np.unravel_index(np.argmax(spectrum), spectrum.shape)
        if (spectrum[r,c]-median)/sd < CFG["periodic_on"]:
            break
        dy, dx = r-cy, c-cx
        period = w/abs(dx) if abs(dx) >= abs(dy) and dx else h/abs(dy) if dy else float("inf")
        harmonic = spacing and abs(dx) <= .35*abs(dy) and any(
            abs(period-spacing/k) < .25*(spacing/k) for k in range(1,7))
        mr, mc = 2*cy-r, 2*cx-c
        mirrored = 0 <= mr < h and 0 <= mc < w and spectrum[mr,mc] >= .3*spectrum[r,c]
        spectrum[max(0,r-5):r+6, max(0,c-5):c+6] = 0
        if not harmonic and 1.5 <= period <= 60 and mirrored:
            peaks.append((dy,dx))
            spectrum[max(0,mr-5):mr+6, max(0,mc-5):mc+6] = 0
    return peaks


def notch(gray, peaks):
    """Gaussian notch rejection at both members of each symmetric peak."""
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    h, w = f.shape
    yy, xx = np.mgrid[0:h, 0:w]
    mask = np.ones((h,w), np.float32)
    for dy, dx in peaks:
        for sy, sx in ((dy,dx), (-dy,-dx)):
            d2 = (yy-(h//2+sy))**2 + (xx-(w//2+sx))**2
            mask *= 1 - np.exp(-d2/(2*3**2))
    return np.clip(np.real(np.fft.ifft2(np.fft.ifftshift(f*mask))), 0, 255).astype(np.uint8)


# 5. Sharpen and segment
def unsharp(gray):
    original = gray.astype(np.float32)
    blurred = cv2.GaussianBlur(gray, (0,0), 1.2).astype(np.float32)
    return np.clip(original + .6*(original-blurred), 0, 255).astype(np.uint8)


def binarize(gray, method="otsu"):
    if method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def process_page(image):
    """Main pipeline: measure the damage, then apply only the relevant filters."""
    steps = []
    impulse, sigma = noise_measurements(to_gray(image))
    if max(image.shape[:2]) > CFG["max_side"]:
        scale = CFG["max_side"] / max(image.shape[:2])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        steps.append("resize")
    quad = page_quad(image)
    if quad is not None:
        warped = warp_page(image, quad)
        if warped is not None and min(warped.shape[:2]) > 200:
            image = warped
            steps.append("perspective")
    mask = paper_mask(image)
    gray = to_gray(image)
    angle = skew_angle(gray)
    if abs(angle) > CFG["skew_on"]:
        gray = deskew(gray, angle)
        if mask is not None:
            mask = deskew(mask, angle, cv2.INTER_NEAREST)
        steps.append("deskew %.1f" % angle)
    # Frequency correction precedes spatial denoising.
    peaks = periodic_peaks(gray)
    if peaks:
        gray = notch(gray, peaks)
        steps.append("notch %d" % len(peaks))
        impulse, sigma = noise_measurements(gray)
    gray, noise_label = denoise(gray, impulse, sigma)
    if noise_label:
        steps.append(noise_label)
    if shadow_strength(gray) > CFG["shadow_on"]:
        gray = remove_shadow(gray, mask)
        steps.append("shadow")
    blurred = cv2.Laplacian(gray, cv2.CV_64F).var() < CFG["blur_on"]
    lo, hi = np.percentile(gray, (1,99))
    if 12 < hi-lo < CFG["contrast_range"]:
        gray = cv2.createCLAHE(clipLimit=CFG["clahe_clip"], tileGridSize=(8,8)).apply(gray)
        steps.append("gentle CLAHE")
    if blurred and not noise_label and not peaks:
        gray = unsharp(gray)
        steps.append("unsharp")
    return gray, steps
