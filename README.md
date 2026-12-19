# Traffic Light Detection

Detects traffic lights in dashcam images and videos and shows their state (red, yellow, green)

## How it works
- Main model: `dronefreak/lisa-yolo11x` . It detects the light and its state (go / stop / warning)
- Backup detector: the pretrained `yolo11n.pt` finds lights the main model misses, and OpenCV decides their color
- App: Streamlit, with image and video upload.

## Run the app
```
pip install -r requirements.txt
streamlit run main.py
```
The models download automatically on first run.

## Notebook
https://colab.research.google.com/github/YoussifTheBest2/Final/blob/main/Copy_of_Final.ipynb

## Limitations
- The main model was trained on San Diego data, so other regions and cameras may do worse.
- Small or far-away lights are sometimes missed (if thats the case use the other model a/o change the confidence/conf  bar/variable )
 - Night, rain and glare were also tested but please note that no model can accurately detect smth if its not that visible (so use usable footage/imgs)
- Pedestrian signals and brake lights can cause false detections (though it is very rare)

# Final Note
Almost all the problems can be solved by altering the premade variables / sliders in the streamlit / jupiter file

Thank you for checking out and reviewing my project
