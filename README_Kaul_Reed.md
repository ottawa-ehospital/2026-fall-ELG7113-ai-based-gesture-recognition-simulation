# 2026-fall-ELG7113-ai-based-gesture-recognition-simulation

Rebecca Reed - 300225050

Maya Kaul - 300240191



**\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_**

**\*\*\* *to run the final overall system we build the following three python files are needed. Run run\_gesture+simulation.py only and ensure the file format is as follows \*\*\****



***\*\*\* add*** jigsaws\_r3d18\_best.pth **from the link in models to the file models -- it was too big for this \*\*\*** 



**Connected Code:**

\-> run\_gesture\_simulation.py (connection)



these two files will be pulled with it

\-> gesture\_recognixer.py

\-> gesture\_simulator.py





**ensure the files format is as follows:**

file > run\_gesture\_simulation.py, gesture\_recognixer.py, gesture\_simulator.py, gesture\_start\_poses.json, g1\_joint\_trajectory.json, Models, davinci-gym-lite-main, video, averaged\_gestures, prediction\_results





prediction\_results folder is empty and used to store results

models > jigsaws\_r3d18\_best.pth

averaged\_gestures > g1.csv through g11.csv

video > Suturing\_F003\_capture1.avi *(current one being run but change this in the code to pull any video)*

davinci-gym-lite-main > files provided from the GITHUB





**\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_**

**Datasets:**



davinci-gym-lite-main - the robotic arm simulation downloaded data

files downloaded from JIGSAW dataset

* kinematics
* transciptions
* video
* averaged gesture - created from kinematics



**\*\*\* *the following code is not provided but gives background on how the training model and gestures were averaged; the code below was modified into the three files above and is largely repeated \*\*\****

**\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_**

**Gesture Recognition Code:**



Models > jigsaws\_r3d18\_best.pth - the trained model used for gesture recognition



test\_jigsaws.py - initial testing

train\_jigsaws.py - model training

evaluate\_jigsaws.py - model evaluation

predicted\_continuous\_video.py - segmented gesture predictions





**\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_**

**Simulation Code:**



\-> davinci-gym-lite-main folder - the robotic arm simulator downloaded from https://github.com/we66530/davinci-gym-lite/tree/main

\-> kinematics, transcriptions folders - downloaded from https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws\_release/?utm\_source=chatgpt.com to create kinematics for each gesture



\-> AverageGestureBothArms.py - averaging each gesture from all kinematics to output the folder: averaged\_gestures; this contains one excel file containing the averaged kinematics of each gesture



\-> SimulationBothArms.py - code using two robotic sim arms and build in gestures for testing

(this will export gesture\_start\_poses.json that will help the robot reset if too many positions are rejected from the gesture recognizer)

