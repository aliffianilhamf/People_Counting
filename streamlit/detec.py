import cv2
import numpy as np
import albumentations as A
from sklearn.preprocessing import MinMaxScaler
import cv2
from skimage.feature import hog, local_binary_pattern
from skimage import exposure
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
import streamlit as st




transform = A.Compose([
    A.Equalize(always_apply=False, p=1.0, mode='cv', by_channels=True, mask=None, mask_params=()),
    A.GaussianBlur(always_apply=False, p=1.0, blur_limit=(3, 5), sigma_limit=(0.0, 0)),
    A.Resize(always_apply=False, p=1, height=64, width=64, interpolation=0),
])

def preproc(image):
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    transformed = transform(image=image)['image']
    return transformed


def hog_features(image, orient = 9, pix_per_cell = 8, cell_per_block = 2):
    """
    Extract HOG features from an image.

    Args:
        image (numpy.ndarray): The input image to extract HOG features from.

    Returns:
        numpy.ndarray: Extracted HOG features as a 1D array.
    """
    # Convert the image to grayscale
    # gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Resize the image to the desired input size for HOG feature extraction
    #resized_image = resize_image(image, resize_width, resize_height)

    # Extract HOG features using the skimage hog function
    features = hog(image, orientations=orient, pixels_per_cell=(pix_per_cell, pix_per_cell),
                   cells_per_block=(cell_per_block, cell_per_block), block_norm='L2-Hys', transform_sqrt=True,
                   feature_vector=True)

    # Apply histogram equalization to improve feature visibility
    features = exposure.equalize_hist(features)
    return features


def lbp_features(img, radius=1):
    # Convert the image to grayscale
    # gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Check the dimensions of the grayscale image
    if len(img.shape) != 2:
        # raise ValueError("Converted grayscale image is not 2-dimensional")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Parameters for LBP
    n_points = 8 * radius
    lbp_image = local_binary_pattern(img, n_points, radius, method='uniform')

    # Calculate the histogram
    hist, _ = np.histogram(lbp_image.ravel(), bins=10, range=(0, 10))

    return hist


def normalize(feature:list)->list:
  scaler = MinMaxScaler()
  feature = np.array(feature).reshape(-1, 1)  # Pastikan feature adalah numpy array dan dua dimensi
  normalized_feature = scaler.fit_transform(feature)
  return normalized_feature.flatten()

def seq(img):
    if len(img.shape) == 3:  # Cek jika gambar berwarna
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # img = blur(img)
    # img = scretchHist(img)
    # img = equalizeHist(img)
    img = preproc(img)

    # Ekstraksi fitur HOG
    hog_feat = hog_features(img)
    # Ekstraksi fitur LBP
    lbp_feat = lbp_features(img)

    # Normalisasi fitur HOG
    normalized_hog_features = normalize(hog_feat)
    # Normalisasi fitur LBP
    normalized_lbp_features = normalize(lbp_feat)

    # Gabungkan fitur HOG dan LBP
    combined_features = np.concatenate((normalized_hog_features, normalized_lbp_features))
    
    #  # Pastikan panjang fitur konsisten
    # if len(combined_features) > target_length:
    #     combined_features = combined_features[:target_length]  # Potong jika terlalu panjang
    # elif len(combined_features) < target_length:
    #     padding = np.zeros(target_length - len(combined_features))
    #     combined_features = np.concatenate((combined_features, padding))  

    return combined_features.flatten()


def sliding_window2(image, stepSize, windowSize):
    """
    Generate sliding windows over an image.

    Args:
        image (numpy.ndarray): The input image to slide the windows over.
        stepSize (int): The step size for moving the sliding window.
        windowSize (tuple): A tuple representing the size of the sliding window in (width, height).

    Yields:
        tuple: A tuple containing the coordinates (x, y) of the top-left corner of the window
               and the cropped window as a NumPy array.
    """
    for y in range(0, image.shape[0] - windowSize[1], stepSize):
        for x in range(0, image.shape[1] - windowSize[0], stepSize):
            # Yield the window's top-left coordinates and the cropped window
            yield (x, y, image[y:y + windowSize[1], x:x + windowSize[0]])
            
            
            
def non_max_suppression2(boxes, overlap_threshold):
    """
    Apply non-maximum suppression to a list of bounding boxes.

    Args:
        boxes (numpy.ndarray): An array of bounding boxes in [x1, y1, x2, y2] format.
        overlap_threshold (float): The threshold for considering two boxes as overlapping.

    Returns:
        numpy.ndarray: An array of selected bounding boxes after non-maximum suppression.
    """
    if len(boxes) == 0:
        return []
    # Convert bounding box coordinates to float
    boxes = boxes.astype("float")
    # Initialize the list of selected bounding boxes
    selected_boxes = []
    # Get coordinates of bounding boxes
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    # Calculate area of each bounding box
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    # Sort the bounding box indexes based on y2 coordinate
    indexes = np.argsort(y2)
    while len(indexes) > 0:
        # Take the last bounding box in the index list and add it to selected_boxes
        last = len(indexes) - 1
        i = indexes[last]
        selected_boxes.append(i)
        # Calculate the intersection bounding box coordinates (maximum x1 and y1 among bounding boxes)
        xx1 = np.maximum(x1[i], x1[indexes[:last]])
        yy1 = np.maximum(y1[i], y1[indexes[:last]])
        xx2 = np.minimum(x2[i], x2[indexes[:last]])
        yy2 = np.minimum(y2[i], y2[indexes[:last]])
        # Calculate width and height of intersection
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        # Calculate intersection area and overlap ratio with respect to original bounding boxes' areas
        overlap = (w * h) / areas[indexes[:last]]
        # Remove indexes of elements that have overlap higher than the threshold
        indexes = np.delete(indexes, np.concatenate(([last], np.where(overlap > overlap_threshold)[0])))
    # Return the selected bounding boxes
    return boxes[selected_boxes].astype("int")




class ObjectDetectionTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, svm_with_hard_negatives, winSizes, stepSize, downscale, threshold):
        self.svm_with_hard_negatives = svm_with_hard_negatives
        self.winSizes = winSizes
        self.stepSize = stepSize
        self.downscale = downscale
        self.threshold = threshold

    def detect_objects(self, image, winSize):
        detections = []
        for scale in np.linspace(1.0, self.downscale, 5)[::-1]:
            # image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            resized_image = cv2.resize(image, (int(image.shape[1] / scale), int(image.shape[0] / scale)))

            for (x, y, window) in sliding_window2(resized_image, self.stepSize, winSize):
                if window.shape[0] != winSize[1] or window.shape[1] != winSize[0]:
                    continue

                features = seq(window)
                # if len(features) < 10414:
                #     continue
                confidence = self.svm_with_hard_negatives.decision_function([features])[0]

                if confidence >= self.threshold:
                    x_coord = int(x * scale)
                    y_coord = int(y * scale)
                    w = int(winSize[0] * scale)
                    h = int(winSize[1] * scale)
                    detections.append((x_coord, y_coord, x_coord + w, y_coord + h))
        return detections

    def transform(self, X, y=None):
        all_detections = []
        for winSize in self.winSizes:
            detections = self.detect_objects(X, winSize)
            all_detections.extend(detections)
        nms_detections = non_max_suppression2(np.array(all_detections), overlap_threshold=0.2)
        return nms_detections
    

def detect(model, img):
    winSizes = [(44, 44)]
    stepSize = 20
    downscale = 1.1
    threshold = 0.4

    object_detection_pipeline = Pipeline([
    ('object_detection', ObjectDetectionTransformer(model, winSizes, stepSize, downscale, threshold))
    ])
    img = cv2.resize(img, (1500,1125))

    # yStart = img.shape[0] // 4
    yStart = 0
    nms_detections = object_detection_pipeline.transform(img[yStart:])
    
    # nms_detections = object_detection_pipeline.transform(img)
    if len(nms_detections) > 0:
        result_image = img.copy()
        
        for i in range(len(img[yStart])):
            result_image[yStart, i] = [0, 255, 0]
        thresholdVar = 500
        noHomo = [(x1, y1+yStart, x2, y2+yStart) for (x1, y1, x2, y2) in nms_detections if np.var(img[y1+yStart:y2+yStart, x1:x2]) > thresholdVar]

        for (x1, y1, x2, y2) in noHomo:
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(result_image, f"Jumlah Terdeteksi : {len(noHomo)}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)
        return result_image, len(noHomo)
    else:
        # print("NO FACES DETECTED IN THE IMAGE")
        st.write("NO FACES DETECTED IN THE IMAGE")

    