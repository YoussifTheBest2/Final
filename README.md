# Traffic Light Detection

Detects traffic lights in dashcam images and videos and shows their state (red, yellow, green)

## How it works
- Main model: `dronefreak/lisa-yolo11x` . It detects the light and its state (go / stop / warning)
- Backup detector: the pretrained `yolo11n.pt` finds lights the main model misses, and OpenCV decides their color
- App: Streamlit, with image and video upload.

## Run the app
```
pip install -r requirements.txt
streamlit run app.py
```
The models download automatically on first run.

## Notebook
https://colab.research.google.com/github/YoussifTheBest2/Final/blob/main/Final%20(Pretrained%20Version).ipynb
https://colab.research.google.com/drive/1Q2_UnhWXmeAtuI-XTcYX9VUOPPUpc05I?usp=sharing

## Limitations
- The main model was trained on San Diego data, so other regions and cameras may do worse.
- Small or far-away lights are sometimes missed (if thats the case use the other model a/o change the confidence/conf  bar/variable )
 - Night, rain and glare were also tested but please note that no model can accurately detect smth if its not that visible (so use usable footage/imgs)
- Pedestrian signals and brake lights can cause false detections (though it is very rare)

# Final Note
The pretrained version is the main one and its the file that i spent the most time working on but i also made the trained version to prove that i can build and use both.

Almost all the problems can be solved by altering the premade variables / sliders in the streamlit / jupiter file

Thank you for checking out and reviewing my project
