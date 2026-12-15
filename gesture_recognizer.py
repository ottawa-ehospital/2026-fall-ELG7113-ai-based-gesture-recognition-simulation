from contextlib import ExitStack
from pathlib import Path
from collections import deque
import csv

import cv2
import numpy as np
import torch
import torch.nn as nn
import time


from torchvision.models.video import (
    r3d_18,
    R3D_18_Weights
)


# ==================================================
# SETTINGS
# ==================================================

# Use held-out participant B
TRIAL_NAME = "Suturing_B001"

# Current trained model has 15 output neurons
NUM_CLASSES = 15

# R3D-18 receives 16 sampled frames
MODEL_FRAMES = 16

# Keep the most recent 90 frames
# 90 frames / 30 FPS ≈ 3 seconds
WINDOW_FRAMES = 90

# Make a new prediction every 15 frames
# 15 frames / 30 FPS ≈ every 0.5 seconds
STEP_FRAMES = 15

# Average the last few predictions
# so the displayed gesture does not flicker constantly
SMOOTHING_PREDICTIONS = 5


# Valid gestures observed in the JIGSAWS
# suturing data we loaded
VALID_GESTURES = {
    0,   # G1
    1,   # G2
    2,   # G3
    3,   # G4
    4,   # G5
    5,   # G6
    7,   # G8
    8,   # G9
    9,   # G10
    10   # G11
}


# Set this to False if you want the raw
# 15-class model output with no filtering
FILTER_TO_SUTURING_GESTURES = True


# ==================================================
# PATHS
# ==================================================

# getting the folder this script is saved in
PROJECT_DIR = Path(__file__).resolve().parent

ROOT_DIR = PROJECT_DIR.parent

JIGSAWS_ROOT = ROOT_DIR / "video"

# path to the trained gesture model
MODEL_PATH = (
    ROOT_DIR
    / "ELG7113_Group04"
    / "models"
    / "jigsaws_r3d18_best.pth"
)

# where the prediction video and CSV will be saved
OUTPUT_DIR = (
    ROOT_DIR
    / "ELG7113_Group04"
    / "prediction_results"
)




# sending predictions one at a time so the controller can use them
def iter_predictions():
    """Yield each smoothed video prediction and pause until requested again."""
    # closing the video reader writer and CSV when this finishes or gets stopped
    with ExitStack() as resources:
        # creating the results folder if it is not there yet
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        # ==================================================
        # FIND VIDEO
        # ==================================================

        # this is the actual video being read while TRIAL_NAME is used for the output names
        VIDEO_PATH = PROJECT_DIR / "video" / "Suturing_F003_capture1.avi"

        if not VIDEO_PATH.is_file():
            raise FileNotFoundError(f"Video file missing: {VIDEO_PATH}")


        OUTPUT_VIDEO = (
            OUTPUT_DIR
            / f"{TRIAL_NAME}_continuous_prediction.mp4"
        )


        OUTPUT_CSV = (
            OUTPUT_DIR
            / f"{TRIAL_NAME}_continuous_predictions.csv"
        )


        # ==================================================
        # PREPROCESSING
        # ==================================================

        weights = R3D_18_Weights.DEFAULT

        # using the resize crop and normalization from the pretrained model settings
        preprocess = weights.transforms()


        # ==================================================
        # DEVICE
        # ==================================================

        # using the GPU if one is available otherwise running on the CPU
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )


        print()
        print("========================================")
        print("CONTINUOUS JIGSAWS GESTURE PREDICTION")
        print("========================================")

        print("\nUsing device:", device)


        if device.type == "cuda":

            print(
                "GPU:",
                torch.cuda.get_device_name(0)
            )


        # ==================================================
        # LOAD MODEL
        # ==================================================

        model = r3d_18(
            weights=weights
        )


        # changing the last layer to match the 15 classes in the trained model
        model.fc = nn.Linear(
            model.fc.in_features,
            NUM_CLASSES
        )


        # loading the weights saved during training
        state_dict = torch.load(
            MODEL_PATH,
            map_location=device
        )


        model.load_state_dict(
            state_dict
        )


        model = model.to(
            device
        )


        # putting the model in evaluation mode for predictions
        model.eval()


        print("\nModel loaded:")
        print(MODEL_PATH)


        # ==================================================
        # OPEN VIDEO
        # ==================================================

        video = cv2.VideoCapture(
            str(VIDEO_PATH)
        )


        # making sure the input video is released when the stream closes
        resources.callback(video.release)

        if not video.isOpened():

            raise RuntimeError(
                f"Could not open video:\n{VIDEO_PATH}"
            )


        # reading the video frame rate and dimensions for timing and the output video
        fps = video.get(
            cv2.CAP_PROP_FPS
        )


        width = int(
            video.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )


        height = int(
            video.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )


        total_frames = int(
            video.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )


        print("\nVideo:")
        print(VIDEO_PATH)

        print("\nFPS:", fps)
        print("Frames:", total_frames)

        print(
            f"Window: {WINDOW_FRAMES} frames "
            f"(~{WINDOW_FRAMES / fps:.2f} seconds)"
        )

        print(
            f"Prediction interval: {STEP_FRAMES} frames "
            f"(~{STEP_FRAMES / fps:.2f} seconds)"
        )


        # ==================================================
        # VIDEO WRITER
        # ==================================================

        fourcc = cv2.VideoWriter_fourcc(
            *"mp4v"
        )


        # saving the annotated video with the same dimensions and frame rate as the input
        writer = cv2.VideoWriter(
            str(OUTPUT_VIDEO),
            fourcc,
            fps,
            (
                width,
                height
            )
        )


        resources.callback(writer.release)

        if not writer.isOpened():

            raise RuntimeError(
                "Could not create output video."
            )


        # ==================================================
        # FRAME BUFFER
        # ==================================================

        # keeping a rolling window and dropping the oldest frame when it fills up
        frame_buffer = deque(
            maxlen=WINDOW_FRAMES
        )


        # Stores recent probability vectors
        # for smoothing
        prediction_history = deque(
            maxlen=SMOOTHING_PREDICTIONS
        )


        # keeping the latest label and confidence on screen between predictions
        current_prediction = None

        current_confidence = None


        # ==================================================
        # CSV RESULTS
        # ==================================================

        csv_file = open(
            OUTPUT_CSV,
            "w",
            newline=""
        )


        resources.callback(csv_file.close)

        csv_writer = csv.writer(
            csv_file
        )


        # writing the column names for the prediction results
        csv_writer.writerow(
            [
                "frame",
                "time_seconds",
                "predicted_gesture",
                "confidence_percent"
            ]
        )


        # ==================================================
        # PREDICTION FUNCTION
        # ==================================================

        def predict_window(frames):

            # ----------------------------------------------
            # SAMPLE 16 FRAMES ACROSS CURRENT WINDOW
            # ----------------------------------------------

            # choosing 16 evenly spaced frames from the current window
            indices = np.linspace(
                0,
                len(frames) - 1,
                MODEL_FRAMES,
                dtype=int
            )


            sampled_frames = []


            for index in indices:

                frame = frames[index]

                # OpenCV BGR -> RGB
                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                sampled_frames.append(
                    frame
                )


            # putting the sampled frames together into one video clip
            sampled_frames = np.stack(
                sampled_frames
            )


            clip = torch.from_numpy(
                sampled_frames
            )


            # [T, H, W, C]
            # ->
            # [T, C, H, W]

            clip = clip.permute(
                0,
                3,
                1,
                2
            )


            # preparing the clip in the format expected by the model
            clip = preprocess(
                clip
            )


            # Add batch dimension
            #
            # [C,T,H,W]
            # ->
            # [1,C,T,H,W]

            batch = clip.unsqueeze(
                0
            )


            batch = batch.to(
                device
            )


            # ----------------------------------------------
            # MODEL
            # ----------------------------------------------

            # running prediction without storing gradients since we are not training here
            with torch.no_grad():

                output = model(
                    batch
                )


                # Optional masking of classes that
                # do not occur in suturing

                # blocking the other classes before converting the scores into probabilities
                if FILTER_TO_SUTURING_GESTURES:

                    for class_index in range(
                        NUM_CLASSES
                    ):

                        if (
                            class_index
                            not in VALID_GESTURES
                        ):

                            output[
                                0,
                                class_index
                            ] = float("-inf")


                # turning the model scores into probabilities for each gesture
                probabilities = torch.softmax(
                    output,
                    dim=1
                )


            # moving the probabilities back to the CPU as a numpy array
            probabilities = (
                probabilities
                .squeeze(0)
                .cpu()
                .numpy()
            )


            return probabilities


        # ==================================================
        # RUN THROUGH VIDEO
        # ==================================================

        print()
        print("========================================")
        print("PROCESSING VIDEO")
        print("========================================")
        print()


        frame_number = 0

        prediction_count = 0

        # starting the clock used to pace the video frames
        video_start = time.monotonic()
        
        while True:

            success, frame = video.read()


            if not success:
                break


            frame_number += 1
            # working out when this frame should be read based on the video frame rate
            due = video_start + (frame_number - 1) / fps
            remaining = due - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)


            # only sending something to the controller when a new prediction is made
            prediction = None

            # Keep current frame
            frame_buffer.append(
                frame.copy()
            )


            # ==================================================
            # MAKE PREDICTION
            # ==================================================

            # waiting for a full window then predicting every STEP_FRAMES frames
            if (
                len(frame_buffer)
                == WINDOW_FRAMES
                and
                (
                    frame_number
                    - WINDOW_FRAMES
                )
                % STEP_FRAMES
                == 0
            ):

                probabilities = predict_window(
                    list(frame_buffer)
                )


                prediction_history.append(
                    probabilities
                )


                # ----------------------------------------------
                # SMOOTH RECENT PREDICTIONS
                # ----------------------------------------------

                # averaging the recent probability vectors to reduce sudden label changes
                average_probabilities = np.mean(
                    np.stack(
                        prediction_history
                    ),
                    axis=0
                )


                # choosing the gesture with the highest averaged probability
                predicted_index = int(
                    np.argmax(
                        average_probabilities
                    )
                )


                # changing the zero based class index into a gesture name like G1
                current_prediction = (
                    f"G{predicted_index + 1}"
                )


                # converting the chosen gestures averaged probability into a percentage
                current_confidence = (
                    float(
                        average_probabilities[
                            predicted_index
                        ]
                    )
                    * 100
                )


                prediction_count += 1
                # packing the label frame time and confidence for the controller
                prediction = (current_prediction, frame_number, frame_number / fps, current_confidence)


                time_seconds = (
                    frame_number
                    / fps
                )


                # saving this prediction and its confidence to the CSV
                csv_writer.writerow(
                    [
                        frame_number,
                        f"{time_seconds:.3f}",
                        current_prediction,
                        f"{current_confidence:.2f}"
                    ]
                )


                print(
                    f"Frame {frame_number:5d} | "
                    f"Time {time_seconds:7.2f}s | "
                    f"Prediction: "
                    f"{current_prediction} | "
                    f"Confidence: "
                    f"{current_confidence:5.1f}%"
                )


            # ==================================================
            # DRAW OVERLAY
            # ==================================================

            # showing a buffering message until the first window is ready
            if current_prediction is None:

                cv2.putText(
                    frame,
                    "Buffering video...",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )


                cv2.putText(
                    frame,
                    f"Need {WINDOW_FRAMES} frames",
                    (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            else:

                cv2.putText(
                    frame,
                    f"Predicted Gesture: "
                    f"{current_prediction}",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )


                cv2.putText(
                    frame,
                    f"Confidence: "
                    f"{current_confidence:.1f}%",
                    (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )


                cv2.putText(
                    frame,
                    "Continuous prediction - no transcription",
                    (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )


            # ==================================================
            # PROGRESS
            # ==================================================

            # printing progress every 300 frames
            if frame_number % 300 == 0:

                print(
                    f"Processed "
                    f"{frame_number}/{total_frames} "
                    f"video frames"
                )


            # saving every frame including the ones between predictions
            writer.write(
                frame
            )
            # passing the new prediction out to the controller
            if prediction is not None:
                yield prediction

        print(f"Saved {prediction_count} predictions to {OUTPUT_CSV}")
        print(f"Annotated video: {OUTPUT_VIDEO}")


# running through the prediction stream when this script is opened directly
if __name__ == "__main__":
    for _ in iter_predictions():
        pass
