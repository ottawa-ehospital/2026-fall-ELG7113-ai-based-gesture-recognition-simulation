from contextlib import closing
from queue import Queue
from threading import Event, Thread 

MIN_CONFIDENCE_PERCENT = 50.0 # what percent confidence is sent to the robotic simulation 

# checking the predictions and only sending labels that pass the confidence cutoff
def gesture_requests(predictions, minimum_confidence=MIN_CONFIDENCE_PERCENT):
    """Yield a new label as soon as its smoothed confidence meets the cutoff."""
    if not 0 <= minimum_confidence <= 100:# making sure the confidence cutoff is a valid percentage
        raise ValueError("The confidence threshold must be between 0 and 100.")

    # keeping track of the last gesture sent to avoid repeating the same command
    last_sent = None
    for label, frame, seconds, confidence in predictions:
        
        # skipping predictions below the cutoff or with the same label as the last command
        if not confidence >= minimum_confidence or label == last_sent:
            continue

        # showing which gesture is being sent and where it came from in the video
        print(
            f"[Controller] START {label} from video frame {frame} "
            f"({seconds:.2f} s, confidence {confidence:.1f}%).",
            flush=True,
        )
        last_sent = label
        yield label # passing the gesture label to the simulator

# reporting how much of the gesture was played and how many frames were rejected

def report_result(label, processed, total, rejected):
    if processed < total:
        status = "INTERRUPTED"
    elif rejected:
        status = "FINISHED WITH SKIPPED FRAMES"
    else:
        status = "COMPLETE"
    print(
        f"[Controller] {status} {label}: {processed - rejected}/{total} "
        f"paired frames played, {rejected} rejected.",
        flush=True,
    )

# running recognition in a separate thread so predictions can be collected while the simulator runs
def live_predictions(prediction_source):
    # storing predictions until the controller is ready to read them
    pending = Queue()
    # used to tell recognition to stop when the prediction stream is closed
    stop = Event()
    # unique marker to show that recognition has finished
    finished = object()

    def recognize():
        try:
            # opening the prediction source and closing it when recognition finishes
            with closing(prediction_source()) as predictions:
                for prediction in predictions:
                    if stop.is_set():
                        break
                    # adding each prediction to the queue in the order it was received
                    pending.put(prediction)
        except Exception as exc:
            # passing any recognition error back to the main thread
            pending.put(exc)
        finally:
            # marking the end of the predictions even if an error occurred
            pending.put(finished)

    # starting recognition in the background
    Thread(target=recognize, daemon=True).start()

    try:
        while True:
            # waiting for the next prediction, error, or finished marker
            item = pending.get()
            if item is finished:
                break
            if isinstance(item, Exception):
                raise item
            # passing the next prediction to the confidence check
            yield item
    finally:
        # asking the recognition thread to stop when this stream is closed
        stop.set()
# connecting the recognizer, confidence check, and robotic simulator
def main():
    from gesture_recognizer import iter_predictions
    from gesture_simulator import run

    # collecting predictions and making sure the streams are closed when finished
    with closing(live_predictions(iter_predictions)) as predictions:
        with closing(gesture_requests(predictions)) as requests:
            # running the requested gestures and reporting the playback results
            run(requests, report_result)


# starting the program when this file is run directly
if __name__ == "__main__":
    main()
