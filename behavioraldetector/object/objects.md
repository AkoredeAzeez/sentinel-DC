## Overlaps Between COCO Classes and Prohibited Objects

The objects that appear in both the COCO dataset's class list and the data center's prohibited list are:

- **Knives** (COCO class 43: `knife`, Prohibited object 20)
- **Mobile phones** (COCO class 67: `cell phone`, Prohibited object 5)
- **Laptops** (COCO class 63: `laptop`, Prohibited object 4)
- **Bags** (COCO classes 24: `backpack`, 26: `handbag`, 28: `suitcase`, Prohibited object 31)
  - _Note: The COCO classes specify types of bags, while the prohibited list uses the general term "Bags"._

---

## Objects Not Detected by a Pretrained YOLO Model (Based on COCO Classes)

A pretrained YOLO model using the provided COCO classes will **not** be able to directly detect the following prohibited objects, as they are **not** present in the `names` list of the `coco.yaml` file:

- USB flash drives
- External hard drives
- SD cards
- Personal laptops
- Tablets
- Smartwatches
- Cameras (DSLRs, spy pens, body cams)
  - _Note: While **cell phones** (which have cameras) are a COCO class, general or specific "Cameras" are not._
- Paper documents
- Pens and writing pads
  - _Note: **Pens** and **writing pads** are not in the COCO class list, but a **book** is (class 73)._
- Bottled water
  - _Note: A general **bottle** is a COCO class (39), but **bottled water** is a specific prohibited item._
- Coffee cups or any open liquids
  - _Note: A **cup** is a COCO class (41), but **coffee cups** or **open liquids** are specific prohibited items._
- Food items
  - _Note: Specific food items like **banana**, **apple**, **sandwich**, **orange**, **broccoli**, **carrot**, **hot dog**, **pizza**, **donut**, and **cake** are in the COCO class list (46-55), but the general term **Food items** is not a COCO class._
- Cigarettes or lighters
- Matches or open flames
- Screwdrivers
- Pliers
- Wire cutters
- Wrenches
- Bluetooth devices
- Wi-Fi routers or Mi-Fi
- RF jamming devices
- Unauthorized access cards
- Fake uniforms or badges
- Extension cords or unauthorized cables
- Hidden microphones
- Recording devices
  - _Note: While some recording devices like cell phones or laptops are covered, the general category is not a COCO class._
- Power banks
- Portable fans or heaters
