import mediapipe as mp
print("MediaPipe imported.")
try:
    print(mp.solutions)
except AttributeError:
    print("mp.solutions not found")
    print("Dir mp:", dir(mp))
