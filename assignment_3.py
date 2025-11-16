import jetson.inference
import jetson.utils
import os

net = jetson.inference.detectNet("ssd-mobilenet-v2", threshold=0.5)

image_path = "/home/nvidia/Desktop/mytraining/001.jpg"
img = jetson.utils.loadImage(image_path)

detections = net.Detect(img)

selected_class_id = 20

filtered_detections = [d for d in detections if d.ClassID == selected_class_id]

for i, detection in enumerate(filtered_detections):
    class_name = net.GetClassDesc(detection.ClassID)
    center_x, center_y = detection.Center
    
    print("Detection {}:".format(i + 1))
    print("ClassID: {}, Class: {}".format(detection.ClassID, class_name))
    print("Confidence: {}".format(detection.Confidence))
    print("Left: {}, Top: {}, Right: {}, Bottom: {}".format(
        detection.Left, detection.Top, detection.Right, detection.Bottom))
    print("Width: {}, Height: {}, Area: {}".format(
        detection.Width, detection.Height, detection.Area))
    print("Center: ({}, {})".format(center_x, center_y))
    print("---")

file_dir = os.path.dirname(image_path)
file_name = os.path.basename(image_path)
name_part, ext_part = os.path.splitext(file_name)
output_path = os.path.join(file_dir, "{}_detected{}".format(name_part, ext_part))


jetson.utils.saveImage(output_path, img)

display = jetson.utils.videoOutput("display://0")
display.Render(img)
display.SetStatus("Object Detection - Press 'q' to quit")


