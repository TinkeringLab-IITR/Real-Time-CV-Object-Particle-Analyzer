import sys
import cv2

path = sys.argv[1] if len(sys.argv) > 1 else "samples/test.jpg"

img = cv2.imread(path)          # reads the file into a NumPy array
if img is None:
    raise SystemExit(f"Could not read {path}")

print("shape:", img.shape)      # (rows, columns, channels)
print("dtype:", img.dtype)      # uint8 means whole numbers 0-255
print("pixel at row 0, col 0 (B, G, R):", img[0, 0])

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print("gray shape:", gray.shape)
print("darkest, brightest gray value:", gray.min(), gray.max())

cv2.imshow("original", img)
cv2.imshow("gray", gray)
cv2.waitKey(0)                  # wait until you press a key
cv2.destroyAllWindows()