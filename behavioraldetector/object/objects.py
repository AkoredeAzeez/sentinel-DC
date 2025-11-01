'''
This module defines lists of objects relevant to security monitoring, including
COCO class names, a list of prohibited objects for a specific environment, and
mappings between them.
'''

# A list of all class names from the COCO dataset
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]

# A comprehensive list of objects prohibited in the data center environment.
# Items are in singular form.
PROHIBITED_OBJECTS = [
    'usb flash drive', 'external hard drive', 'sd card', 'personal laptop', 'mobile phone',
    'tablet', 'smartwatch', 'camera', 'paper document', 'pen and writing pad', 'bottled water',
    'coffee cup or any open liquid', 'food item', 'cigarette or lighter', 'match or open flame',
    'screwdriver', 'plier', 'wire cutter', 'wrench', 'knife or sharp tool', 'bluetooth device',
    'wi-fi router or mi-fi', 'rf jamming device', 'unauthorized access card',
    'fake uniform or badge', 'extension cord or unauthorized cable', 'hidden microphone',
    'recording device', 'power bank', 'portable fan or heater', 'bag'
]

# A subset of prohibited objects that are not directly detectable by a YOLO model
# trained on the COCO dataset, as they do not have a corresponding class.
UNDETECTABLE_PROHIBITED_OBJECTS = [
    'usb flash drive', 'external hard drive', 'sd card', 'tablet', 'smartwatch', 'camera',
    'paper document', 'pen and writing pad', 'cigarette or lighter', 'match or open flame',
    'screwdriver', 'plier', 'wire cutter', 'wrench', 'bluetooth device',
    'wi-fi router or mi-fi', 'rf jamming device', 'unauthorized access card',
    'fake uniform or badge', 'extension cord or unauthorized cable', 'hidden microphone',
    'recording device', 'power bank', 'portable fan or heater'
]

# Mapping from COCO class index to the corresponding prohibited object.
_COCO_TO_PROHIBITED_MAP = {
    24: 'bag',  # backpack
    26: 'bag',  # handbag
    28: 'bag',  # suitcase
    39: 'bottled water',
    41: 'cup', # Note: Prohibited list specifies 'coffee cup or any open liquid'
    43: 'knife',
    46: 'food item',  # banana
    47: 'food item',  # apple
    48: 'food item',  # sandwich
    49: 'food item',  # orange
    50: 'food item',  # broccoli
    51: 'food item',  # carrot
    52: 'food item',  # hot dog
    53: 'food item',  # pizza
    54: 'food item',  # donut
    55: 'food item',  # cake
    63: 'laptop',
    67: 'mobile phone'
}

def map_coco_to_prohibited(coco_index: int) -> str | None:
    """
    Maps a COCO class index to its corresponding prohibited object.

    Args:
        coco_index: The integer index of the COCO class.

    Returns:
        The name of the prohibited object in singular form if a mapping exists,
        otherwise None.
    """
    return _COCO_TO_PROHIBITED_MAP.get(coco_index)
