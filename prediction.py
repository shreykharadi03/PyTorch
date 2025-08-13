from ultralytics import YOLO
from ultralytics.engine.results import Results
#import gradio as gr


# Load Trained model
model = YOLO(r'C:\Users\shrey\Desktop\Pytorch\runs\detect\train\weights\best.pt')

#Evaluate the trained model
metrics = model.val()
metrics.box.map
metrics.box.map50
metrics.box.map75
metrics.box.maps

source = r'C:\Users\shrey\Desktop\Pytorch\KP.jpg'

if __name__ == "__main__":

    detected_persons = []
    persons = []

    # Fetching name of detected person
    result: Results = model.predict(source)[0]
    # result = result.cpu()
    # print(f'Result = {result}')
    for r in result:

        boxes = r.boxes
        confs = boxes.data[:, 4]
        print(f'confidence = {confs}')
        # probability = r[0].probs
        # print(f'probability = {probability}')

    if confs >= 0.8:
    
        for box in result.boxes:
            class_id = int(box.cls.item())  # `box.cls` is a 0-dim tensor (single value)
            class_name = result.names[class_id]
            detected_persons.append(class_name)


    # #Create a list of detected Person with their indices
        for names in enumerate(detected_persons, start = 1):
            if names[1] not in persons:
                persons.append(names[1])


        print(persons)

    else:
        print('Unknown Person')