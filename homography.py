import cv2
import numpy as np

# 1. Load video
video = cv2.VideoCapture("highway.mp4")

ret, frame = video.read()

if not ret:
    print("Error: Could not read video")
    video.release()
    exit()

# 2. Get original frame dimensions
original_height, original_width = frame.shape[:2]

print("Original Resolution:", original_width, "x", original_height)

# 3. Resize frame for point selection
display_width = 900
scale = display_width / original_width
display_height = int(original_height * scale)

display_frame = cv2.resize(
    frame,
    (display_width, display_height)
)

points = []

# 4. Mouse callback function
def select_points(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(points) >= 4:
            return

        # Convert displayed coordinates to original coordinates
        original_x = int(x / scale)
        original_y = int(y / scale)

        points.append([original_x, original_y])

        print(f"Point {len(points)}:", original_x, original_y)

        cv2.circle(
            display_frame,
            (x, y),
            6,
            (0, 0, 255),
            -1
        )

        cv2.imshow("Select Road Points", display_frame)


# 5. Select four road points
cv2.namedWindow("Select Road Points", cv2.WINDOW_NORMAL)
cv2.imshow("Select Road Points", display_frame)

cv2.setMouseCallback("Select Road Points", select_points)

print("\nSelect four points in this order:")
print("1. Near-left")
print("2. Near-right")
print("3. Far-right")
print("4. Far-left")
print("\nPress Q to quit.")

while len(points) < 4:

    cv2.imshow("Select Road Points", display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
video.release()

# 6. Validate selected points
if len(points) != 4:
    print("Error: Four points were not selected!")
    exit()

source_points = np.array(points, dtype=np.float32)

print("\nSource Points:")
print(source_points)

# 7. Define real-world dimensions
lane_width = 3.5
road_length = 20.0  # Assumed distance in metres

destination_points = np.array([
    [0, 0],
    [lane_width, 0],
    [lane_width, road_length],
    [0, road_length]
], dtype=np.float32)

# 8. Calculate homography matrix
H = cv2.getPerspectiveTransform(
    source_points,
    destination_points
)

print("\nHomography Matrix:")
print(H)

# 9. Define bird's-eye view dimensions
pixels_per_metre = 40

output_width = int(lane_width * pixels_per_metre)
output_height = int(road_length * pixels_per_metre)

# 10. Apply perspective transformation
warped = cv2.warpPerspective(
    frame,
    H,
    (output_width, output_height)
)

# 11. Display results
print("\nCalibration completed!")
print("Bird's-eye view size:", output_width, "x", output_height)

cv2.imshow("Original Road Frame", frame)
cv2.imshow("Bird's Eye View", warped)

cv2.waitKey(0)
cv2.destroyAllWindows()