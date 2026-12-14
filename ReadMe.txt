Datasets: 

davinci-gym-lite-main - the robotic arm simulation downloaded data 
files downloaded from JIGSAW dataset 
kinematics
transciptions
video 
averaged gesture - created from kinematics 

____________________________________________________________________________
Gesture Recognition Code:

Models > jigsaws_r3d18_best.pth - the trained model used for gesture recognition  



_____________________________________________________________________________
Simulation Code: 

-> davinci-gym-lite-main folder - the robotic arm simulator downloaded from https://github.com/we66530/davinci-gym-lite/tree/main 
-> kinematics, transcriptions folders - downloaded from https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/?utm_source=chatgpt.com to create kinematics for each gesture 

-> AverageGestureBothArms.py - averaging each gesture from all kinematics to output the folder: averaged_gestures; this contains one excel file containing the averaged kinematics of each gesture 

-> SimulationBothArms.py - code using two robotic sim arms and build in gestures for testing 
(this will export gesture_start_poses.json that will help the robot reset if too many positions are rejected from the gesture recognizer) 

Connected Code: 
-> run_gesture_simulation.py (connection) 
-> gesture_recognixer.py
-> gesture_simulator.py