import cv2 
import numpy as np
import os
from pathlib import Path

def Cir_Hough_Trans(img,dp=1.2,             
        minDist=110,        # Prevents multiple detections on the same coin
        param1=100,         # Higher Canny edge threshold ignores faint inner details
        param2=55,          # Higher accumulator threshold requires a strong, complete circle
        minRadius=25,       # Filters out everything smaller than the smallest coin (quarter)
        maxRadius=95):
    res = []
    coor = []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Blur to reduce noise and avoid false circle detections
    gray_blurred = cv2.medianBlur(gray, 5)

    # 3. Apply Hough Circle Transform
    circles = cv2.HoughCircles(
        gray_blurred, 
        cv2.HOUGH_GRADIENT, 
        dp=dp,             
        minDist=minDist,        # Prevents multiple detections on the same coin
        param1=param1,         # Higher Canny edge threshold ignores faint inner details
        param2=param2,          # Higher accumulator threshold requires a strong, complete circle
        minRadius=minRadius,       # Filters out everything smaller than the smallest coin (quarter)
        maxRadius=maxRadius        # Caps the size just above the largest coin (half dollar)
    )

    # 4. Convert (x, y, r) to bounding boxes and draw them
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i, (x, y, r) in enumerate(circles[0, :]):
            # Bounding box coordinates: (top-left) and (bottom-right)
            x1, y1 = max(0,int(x - r)), max(0,int(y - r))
            x2, y2 = max(0,int(x + r)), max(0,int(y + r))

            # Crop the image: [y_start:y_end, x_start:x_end]
            cropped_img = img[y1:y2, x1:x2]

            res.append(cropped_img)
            coor.append((x1, y1, x2, y2))
            # # Save or display the extracted part
            # cv2.imwrite(f"../dataset/RetrivedCoinImages/Coin_Run2_{i+1}.jpg", cropped_img)
            # cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return (res, coor)

def is_circle(
    img,
    edge_tolerance=3.5,
    min_edge_support=0.65,
    radius_variation=4
):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


    blurred = cv2.GaussianBlur(gray, (5, 5), 1.6)

    edges = cv2.Canny(blurred, 100, 200)

    height, width = gray.shape

    # Estimate circle geometry from the crop
    xc = (width - 1) / 2
    yc = (height - 1) / 2

    base_radius = min(width, height) / 2

    # Distance transform
    distance_map = cv2.distanceTransform(
        cv2.bitwise_not(edges),
        cv2.DIST_L2,
        3
    )

    best_score = 0
    best_radius = base_radius

    # Search nearby radii
    start_radius = max(1, int(base_radius - radius_variation))
    end_radius = int(base_radius + radius_variation)

    for radius in range(start_radius, end_radius + 1):

        supported = 0
        total = 0

        for angle in range(0, 360, 2):

            theta = np.deg2rad(angle)

            x = int(round(xc + radius * np.cos(theta)))
            y = int(round(yc + radius * np.sin(theta)))

            if not (0 <= x < width and 0 <= y < height):
                continue

            total += 1

            if distance_map[y, x] <= edge_tolerance:
                supported += 1

        if total == 0:
            continue

        score = supported / total

        if score > best_score:
            best_score = score
            best_radius = radius

    return (
        best_score >= min_edge_support,
        best_score,
        best_radius
    )

def unit_Test1():
    print("Running failing images")

    for i in range(1, 8):

        img = cv2.imread(
            f'../dataset/RetrivedCoinImages/Coin_Run2_{i}.jpg'
        )

        b, score, radius = is_circle(img)

        print(
            f"Coin_Run2_{i}.jpg | "
            f"Valid: {b} | "
            f"Score: {score:.3f} | "
            f"Radius: {radius}"
        )


    print("Running accepted images")

    t = 0

    for i in range(1, 38):

        img = cv2.imread(
            f'../dataset/RetrivedCoinImages/Coin{i}.jpg'
        )

        b, score, radius = is_circle(img)

        if b:
            t += 1

        print(
            f"Coin{i}.jpg | "
            f"Valid: {b} | "
            f"Score: {score:.3f} | "
            f"Radius: {radius}"
        )

    print("Accuracy:", t / 37)

def Img_py(l, root = "../dataset/unprocessed/penny/IMG_8672.jpg", k = -1):
    img = cv2.imread(root)
    root = Path(root)

    if img is None:
        print("Could not load image")
        return

    orig_h, orig_w = img.shape[:2]

    output_dir = f"../dataset/Labeled/{root.parent.name}"
    os.makedirs(output_dir, exist_ok=True)

    pyr = img.copy()
    seen = []
    k = k if k > 0 else 0

    # Original scale + 3 smaller levels
    for level in range(6):

        print(f"Processing pyramid level {level}")

        scaled_h, scaled_w = pyr.shape[:2]

        scale_x = orig_w / scaled_w
        scale_y = orig_h / scaled_h

        # Scale Hough parameters to match this pyramid level
        scale = scaled_w / orig_w

        min_radius = max(1, round(25 * scale))
        max_radius = max(min_radius, round(95 * scale))
        min_dist = max(1, round(110 * scale))

        samp, coor = Cir_Hough_Trans(
            pyr,
        )

        for j, ph in enumerate(samp):

            b, score, radius = is_circle(ph)

            if not b:
                continue

            x1, y1, x2, y2 = coor[j]

            # Convert coordinates to original image
            orig_box = (
                max(0, int(round(x1 * scale_x))),
                max(0, int(round(y1 * scale_y))),
                min(orig_w, int(round(x2 * scale_x))),
                min(orig_h, int(round(y2 * scale_y)))
            )

            # Ignore empty boxes
            if orig_box[2] <= orig_box[0] or orig_box[3] <= orig_box[1]:
                continue

            # Crop from original-resolution image
            cropped_img = img[
                orig_box[1]:orig_box[3],
                orig_box[0]:orig_box[2]
            ]

            if cropped_img.size == 0:
                continue

            # Save only if this detection is not a duplicate
            # (We'll improve duplicate handling below.)
            if orig_box not in seen:

                seen.append(orig_box)

                k += 1

                cv2.imwrite(
                    f"{output_dir}/Coin{k}.jpg",
                    cropped_img
                )
                cv2.rectangle(img, (orig_box[0],orig_box[1]), (orig_box[2],orig_box[3]), (0, 255, 0), 2)

                print(
                    f"Detected {k}: "
                    f"Score={score:.3f}, "
                    f"Box={orig_box}"
                )

        # Generate next smaller pyramid level
        if level < 5:
            pyr = cv2.pyrDown(pyr)

    cv2.imwrite(f"origin/{root.parent.name}/result{l}.jpg", img)

    print(f"\nTotal detections: {k}")

    return k
                
                
root = Path("../dataset/unprocessed")
l = 0
for subfolder in root.iterdir():
    if not subfolder.is_dir():
        continue
    k = -1
    for f in subfolder.iterdir():
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg"):
            k = Img_py(l, f, k)
            l += 1
    


     
# arr = Cir_Hough_Trans(img)

