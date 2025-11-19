import numpy as np
import cv2

def order_points(points):
    pts = np.array(points, dtype="float32")
    
    s = pts.sum(axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]

    return np.array([tl, tr, br, bl], dtype="float32")

def four_point_transform(image, points):
    rect = order_points(points)
    (tl, tr, br, bl) = rect

    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped

def resize_image(image, max_height=800):
    h, w = image.shape[:2]
    if h > max_height:
        ratio = max_height / float(h)
        dim = (int(w * ratio), max_height)
        resized = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)
        return resized, ratio
    return image, 1.0

def find_document_corners(image):
    ratio = image.shape[0] / 500.0
    small_image = cv2.resize(image, (int(image.shape[1] / ratio), 500))
    gray = cv2.cvtColor(small_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edged_1 = cv2.Canny(blurred, 75, 200)
    
    cnts_1, _ = cv2.findContours(edged_1.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts_1 = sorted(cnts_1, key=cv2.contourArea, reverse=True)[:5]
    
    for c in cnts_1:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2) * ratio

    edged_2 = cv2.Canny(blurred, 10, 100)
    
    cnts_2, _ = cv2.findContours(edged_2.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts_2 = sorted(cnts_2, key=cv2.contourArea, reverse=True)[:5]
    
    for c in cnts_2:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2) * ratio

    rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    dilated = cv2.dilate(thresh, rectKernel, iterations=4)
    edged_3 = cv2.Canny(dilated, 50, 150)
    
    cnts_3, _ = cv2.findContours(edged_3.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts_3 = sorted(cnts_3, key=cv2.contourArea, reverse=True)[:5]
    
    for c in cnts_3:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2) * ratio

    return None

def get_warped_image(image_path):
    original_image = cv2.imread(image_path)

    if original_image is None:
        print(f"Error: Unable to load image at {image_path}")
        return None
    
    points = find_document_corners(original_image)
    
    if points is None:
        return None
    
    warped = four_point_transform(original_image, points)
    return warped